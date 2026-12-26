import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from config import Config
from util.split_env import build_split_models, make_loader, set_seed
from membership_regularisation import train_with_epoch_callback
from selena_defense import (excluded_models, softmax_outputs, freeze_client_if_needed, soft_cross_entropy,
                            SoftLabelSubset, OFFICIAL_K, OFFICIAL_L)
from hamp_defense import OutputModifier, make_predict_fn as make_score_replacement_predict_fn
from all_attacks.shokri_membership_attack import ShokriMembershipInference

OUTPUT_STEPS = ('none', 'top1', 'score_replacement')


def split_ai_soft_labels_mixup(raw, member_indices, model_name, cut, dataset, device, total_models,
                               excluded_per_member, sub_epochs, partition_seed, frozen_client=False, mixup_alpha=0.0,
                               desc='Split-AI'):
    member_indices = np.asarray(member_indices, dtype=np.int64)
    excluded = excluded_models(len(member_indices), total_models, excluded_per_member, partition_seed)
    soft_label_sum = np.zeros((len(member_indices), Config.NUM_CLASSES), dtype=np.float64)
    for model_index in range(total_models):
        trains_on = ~(excluded == model_index).any(axis=1)
        set_seed(partition_seed + 7919 * (model_index + 1))
        client, server = build_split_models(model_name, cut, dataset, device=device)
        freeze_client_if_needed(client, frozen_client, device)
        loader = make_loader(raw['train_aug'], member_indices[trains_on], shuffle=True, drop_last=True)
        train_with_epoch_callback(client, server, loader, sub_epochs, device,
                                  lambda epoch, trained_client, trained_server: {'epoch': epoch},
                                  mixup_alpha=mixup_alpha, desc=f"{desc} sub-model {model_index + 1}/{total_models}")
        left_out = ~trains_on
        if left_out.any():
            soft_label_sum[left_out] += softmax_outputs(client, server, raw['train_plain'], member_indices[left_out],
                                                        device)
        del client, server
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return (soft_label_sum / excluded_per_member).astype(np.float32)


def distill_mixup(client, server, raw, member_indices, soft_labels, epochs, device, mixup_alpha=0.0, lr=None,
                  desc='SELENA distillation'):
    lr = lr or Config.LEARNING_RATE
    loader = torch.utils.data.DataLoader(SoftLabelSubset(raw['train_aug'], member_indices, soft_labels),
                                         batch_size=Config.BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0,
                                         pin_memory=torch.cuda.is_available())
    client_optimizer = optim.Adam(client.parameters(), lr=lr)
    server_optimizer = optim.Adam(server.parameters(), lr=lr)
    client_scheduler = optim.lr_scheduler.ReduceLROnPlateau(client_optimizer, mode='min', patience=5, factor=0.5)
    server_scheduler = optim.lr_scheduler.ReduceLROnPlateau(server_optimizer, mode='min', patience=5, factor=0.5)
    for epoch in range(epochs):
        client.train(); server.train()
        loss_sum = 0.0
        for inputs, soft_targets, _ in tqdm(loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, soft_targets = inputs.to(device), soft_targets.to(device)
            if mixup_alpha:
                mixing = float(np.random.beta(mixup_alpha, mixup_alpha))
                order = torch.randperm(inputs.size(0), device=inputs.device)
                inputs = mixing * inputs + (1 - mixing) * inputs[order]
                soft_targets = mixing * soft_targets + (1 - mixing) * soft_targets[order]
            client_optimizer.zero_grad()
            smashed = client(inputs)
            smashed_at_server = smashed.detach().requires_grad_(True)
            server_optimizer.zero_grad()
            loss = soft_cross_entropy(server(smashed_at_server), soft_targets)
            loss.backward()
            server_optimizer.step()
            smashed.backward(smashed_at_server.grad)
            client_optimizer.step()
            loss_sum += loss.item()
        train_loss = loss_sum / max(len(loader), 1)
        client_scheduler.step(train_loss); server_scheduler.step(train_loss)


def make_selena_train_fn(raw, total_models=OFFICIAL_K, excluded_per_member=OFFICIAL_L, sub_epochs=None,
                         frozen_client=False, mixup_alpha=0.0):
    def train_fn(client, server, train_loader, epochs, device, desc):
        member_indices = np.asarray(train_loader.dataset.indices, dtype=np.int64)
        partition_seed = int(member_indices[:16].sum() % 100000)
        soft_labels = split_ai_soft_labels_mixup(raw, member_indices, Config.MODEL_NAME, Config.CUT_LAYER,
                                                 Config.DATASET, device, total_models, excluded_per_member,
                                                 sub_epochs or epochs, partition_seed, frozen_client, mixup_alpha,
                                                 desc=f"{desc} | Split-AI")
        freeze_client_if_needed(client, frozen_client, device)
        distill_mixup(client, server, raw, member_indices, soft_labels, epochs, device, mixup_alpha,
                      desc=f"{desc} | SELENA distillation")
    return train_fn


def top1_predict_fn(client, server, inputs):
    logits = server(client(inputs))
    return F.one_hot(logits.argmax(1), num_classes=logits.size(1)).float()


def predict_fn_for(output_step, dataset, seed):
    if output_step == 'top1':
        return top1_predict_fn
    if output_step == 'score_replacement':
        return make_score_replacement_predict_fn(OutputModifier(dataset, seed + 424242))
    return None


class ModelCacheShokri(ShokriMembershipInference):

    def __init__(self, *args, model_cache_dir, **kwargs):
        self.model_cache_dir = model_cache_dir
        os.makedirs(model_cache_dir, exist_ok=True)
        super().__init__(*args, **kwargs)

    def _train_model(self, train_idx, desc, seed):
        path = os.path.join(self.model_cache_dir, f"model_seed{seed}.pth")
        if os.path.exists(path):
            client, server = build_split_models(self.model_name, self.cut, self.dataset, device=self.device)
            state = torch.load(path, map_location=self.device)
            client.load_state_dict(state['client']); server.load_state_dict(state['server'])
            print(f"  [OK] reused trained model {path}")
            return client, server
        set_seed(seed)
        client, server = build_split_models(self.model_name, self.cut, self.dataset, device=self.device)
        loader = make_loader(self.raw['train_aug'], train_idx, shuffle=True, drop_last=True)
        self.train_fn(client, server, loader, self.epochs, self.device, desc)
        torch.save({'client': client.state_dict(), 'server': server.state_dict()}, path)
        return client, server
