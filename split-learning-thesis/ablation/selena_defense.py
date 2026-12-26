# SELENA (Split-AI + Self-Distillation) ported from the official implementation of
# "Mitigating Membership Inference Attacks by Self-Distillation Through a Novel Ensemble Architecture"
# (Tang, Mahloujifar, Song, Shejwalkar, Nasr, Houmansadr, Mittal, USENIX Security 2022)
# https://github.com/inspire-group/MIAdefenseSELENA (commit 855c627)
# cifar100/SELENA/generation10.py (partition), cifar100/SELENA/Split_AI/train.py (sub-models),
# cifar100/SELENA/Distillation/train.py (splitai_test mode 1 soft labels, distill_train soft cross-entropy)
# MIT License, Copyright (c) 2022 Princeton INSPIRE Research Group
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# Changes: written for PyTorch split models; every sub-model and the distilled model use the testbed's split-learning
# step and Adam recipe for a fixed number of epochs instead of SGD with the best-test-accuracy checkpoint; the partition
# is drawn per training set from a seed; soft labels are accumulated model by model to keep memory small; optional
# TriGuard v2 frozen client and early stopping of the distilled model.

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from config import Config
from util.split_env import build_split_models, make_loader, set_seed
from membership_regularisation import train_with_epoch_callback, RandomStateGuard

OFFICIAL_K = 25
OFFICIAL_L = 10


def excluded_models(member_count, total_models, excluded_per_member, seed):
    rng = np.random.RandomState(seed)
    excluded = np.zeros((member_count, excluded_per_member), dtype=np.int64)
    for member in range(member_count):
        order = np.arange(total_models)
        rng.shuffle(order)
        excluded[member] = order[:excluded_per_member]
    return excluded


@torch.no_grad()
def softmax_outputs(client, server, dataset, indices, device):
    client.eval(); server.eval()
    outputs = []
    for inputs, _ in make_loader(dataset, indices, batch_size=512):
        outputs.append(F.softmax(server(client(inputs.to(device))).float(), dim=1).cpu())
    return torch.cat(outputs).numpy()


def freeze_client_if_needed(client, frozen_client, device):
    if frozen_client:
        from all_defences.triguard_frozen_adapter import freeze_in_place
        from membership_early_stop import load_frozen_client_state
        state, _ = load_frozen_client_state(device)
        freeze_in_place(client, state)
    return client


def split_ai_soft_labels(raw, member_indices, model_name, cut, dataset, device, total_models, excluded_per_member,
                         sub_epochs, partition_seed, frozen_client=False, desc='Split-AI'):
    member_indices = np.asarray(member_indices, dtype=np.int64)
    excluded = excluded_models(len(member_indices), total_models, excluded_per_member, partition_seed)
    soft_label_sum = np.zeros((len(member_indices), Config.NUM_CLASSES), dtype=np.float64)
    sub_model_accuracy = []
    for model_index in range(total_models):
        trains_on = ~(excluded == model_index).any(axis=1)
        set_seed(partition_seed + 7919 * (model_index + 1))
        client, server = build_split_models(model_name, cut, dataset, device=device)
        freeze_client_if_needed(client, frozen_client, device)
        loader = make_loader(raw['train_aug'], member_indices[trains_on], shuffle=True, drop_last=True)
        train_with_epoch_callback(client, server, loader, sub_epochs, device,
                                  lambda epoch, trained_client, trained_server: {'epoch': epoch},
                                  desc=f"{desc} sub-model {model_index + 1}/{total_models}")
        left_out = ~trains_on
        if left_out.any():
            probabilities = softmax_outputs(client, server, raw['train_plain'], member_indices[left_out], device)
            soft_label_sum[left_out] += probabilities
            sub_model_accuracy.append(float((probabilities.argmax(1) == np.asarray(
                [raw['train_plain'].targets[i] for i in member_indices[left_out]])).mean()))
        print(f"  {desc} sub-model {model_index + 1}/{total_models}: trained on {int(trains_on.sum())} members, "
              f"accuracy on its {int(left_out.sum())} left-out members {100 * sub_model_accuracy[-1]:.2f}%",
              flush=True)
        del client, server
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    soft_labels = soft_label_sum / excluded_per_member
    return soft_labels.astype(np.float32), float(np.mean(sub_model_accuracy))


def soft_cross_entropy(outputs, soft_targets):
    return -torch.sum(soft_targets * torch.log(F.softmax(outputs, dim=1))) / outputs.shape[0]


def distill_split_step(client, server, client_optimizer, server_optimizer, inputs, soft_targets):
    client_optimizer.zero_grad()
    smashed = client(inputs)
    smashed_at_server = smashed.detach().requires_grad_(True)
    server_optimizer.zero_grad()
    outputs = server(smashed_at_server)
    loss = soft_cross_entropy(outputs, soft_targets)
    loss.backward()
    server_optimizer.step()
    smashed.backward(smashed_at_server.grad)
    client_optimizer.step()
    return loss.item(), outputs.detach()


class SoftLabelSubset(torch.utils.data.Dataset):

    def __init__(self, dataset, indices, soft_labels):
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.soft_labels = torch.from_numpy(soft_labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        image, label = self.dataset[self.indices[position]]
        return image, self.soft_labels[position], label


def distill(client, server, raw, member_indices, soft_labels, epochs, device, epoch_callback=None, lr=None,
            desc='SELENA distillation'):
    lr = lr or Config.LEARNING_RATE
    loader = torch.utils.data.DataLoader(SoftLabelSubset(raw['train_aug'], member_indices, soft_labels),
                                         batch_size=Config.BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0,
                                         pin_memory=torch.cuda.is_available())
    client_optimizer = optim.Adam([p for p in client.parameters() if p.requires_grad] or
                                  list(client.parameters()), lr=lr)
    server_optimizer = optim.Adam(server.parameters(), lr=lr)
    client_scheduler = optim.lr_scheduler.ReduceLROnPlateau(client_optimizer, mode='min', patience=5, factor=0.5)
    server_scheduler = optim.lr_scheduler.ReduceLROnPlateau(server_optimizer, mode='min', patience=5, factor=0.5)
    history = []
    for epoch in range(epochs):
        client.train(); server.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for inputs, soft_targets, labels in tqdm(loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, soft_targets, labels = inputs.to(device), soft_targets.to(device), labels.to(device)
            loss, outputs = distill_split_step(client, server, client_optimizer, server_optimizer, inputs,
                                               soft_targets)
            loss_sum += loss
            correct += outputs.argmax(1).eq(labels).sum().item()
            seen += labels.numel()
        train_loss = loss_sum / max(len(loader), 1)
        client_scheduler.step(train_loss); server_scheduler.step(train_loss)
        record = {'epoch': epoch + 1, 'distill_loss': train_loss, 'train_acc_augmented': 100.0 * correct / max(seen, 1)}
        if epoch_callback is not None:
            with RandomStateGuard():
                record.update(epoch_callback(epoch + 1, client, server))
        history.append(record)
    return history


def make_train_fn(raw, total_models=OFFICIAL_K, excluded_per_member=OFFICIAL_L, sub_epochs=None, frozen_client=False):
    def train_fn(client, server, train_loader, epochs, device, desc):
        member_indices = np.asarray(train_loader.dataset.indices, dtype=np.int64)
        partition_seed = int(member_indices[:16].sum() % 100000)
        soft_labels, _ = split_ai_soft_labels(raw, member_indices, Config.MODEL_NAME, Config.CUT_LAYER,
                                              Config.DATASET, device, total_models, excluded_per_member,
                                              sub_epochs or epochs, partition_seed, frozen_client,
                                              desc=f"{desc} | Split-AI")
        freeze_client_if_needed(client, frozen_client, device)
        return distill(client, server, raw, member_indices, soft_labels, epochs, device,
                       desc=f"{desc} | SELENA distillation")
    return train_fn
