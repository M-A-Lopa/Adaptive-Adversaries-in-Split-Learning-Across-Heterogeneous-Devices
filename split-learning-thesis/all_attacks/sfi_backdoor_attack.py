import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from config import Config
from all_attacks.backdoor_poison_attack import denormalize, normalize, apply_trigger_patch, extract_targets
from all_attacks.fsha_attack import SmashedDataCritic, gradient_penalty, _as_map

SFI_TRIGGER_SIZE = 6
SFI_TRIGGER_VALUE = 1.0
SFI_BACKDOOR_FRACTION = 0.2
SFI_LR = 1e-3
SFI_GP_WEIGHT = 10.0
SFI_AUX_WEIGHT = 1.0
SFI_CRITIC_WEIGHT = 0.1
SFI_CRITIC_LR = 1e-4
SFI_FREEZE_SERVER_IN_IMPLANT = True


def apply_white_square(images_raw01, size=SFI_TRIGGER_SIZE, value=SFI_TRIGGER_VALUE):
    return apply_trigger_patch(images_raw01, patch_size=size, value=value)


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


class _AuxHead(nn.Module):

    def __init__(self, channels, spatial):
        super().__init__()
        c = max(channels, 16)
        self.net = nn.Sequential(
            nn.Conv2d(channels, c, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(c * 4, 1))

    def forward(self, z):
        return self.net(_as_map(z)).squeeze(1)


class SFIBackdoorAttack:

    def __init__(self, client_model, server_model, base_dataset, dataset=Config.DATASET,
                 num_classes=Config.NUM_CLASSES, target_label=0, surrogate_builder=None,
                 trigger_size=SFI_TRIGGER_SIZE, learning_rate=SFI_LR, model_tag='sfi'):
        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset = dataset
        self.num_classes = num_classes
        self.target_label = target_label
        self.trigger_size = trigger_size
        self.model_tag = model_tag
        self.in_channels = 1 if dataset == 'MNIST' else 3
        self.image_size = 28 if dataset == 'MNIST' else 32

        if surrogate_builder is None:
            raise ValueError("SFI requires surrogate_builder returning a fresh client-architecture instance")

        self.client = client_model.to(self.device)
        self.server = server_model.to(self.device)
        self.shadow = surrogate_builder().to(self.device)
        self._materialise()
        channels, spatial = self._shape()
        self.aux = _AuxHead(channels, spatial).to(self.device)
        self.critic = SmashedDataCritic(channels, spatial).to(self.device)

        self.client_opt = optim.Adam(self.client.parameters(), lr=learning_rate)
        self.server_opt = optim.Adam(self.server.parameters(), lr=learning_rate)
        self.shadow_opt = optim.Adam(self.shadow.parameters(), lr=learning_rate)
        self.aux_opt = optim.Adam(self.aux.parameters(), lr=learning_rate)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=SFI_CRITIC_LR)
        self.ce = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()

        self.base_dataset = base_dataset
        self.shadow_loader = None
        self.history = {'epoch': [], 'asr': [], 'cda': [], 'shadow_asr': []}
        self.best_asr = 0.0
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)

        self.shadow_samples = 500 if dataset == 'MNIST' else 2500
        self.stage1_rounds = 10 if dataset == 'MNIST' else 50
        self.stage2_rounds = 40
        self.implant_epochs = 45

        print("\n" + "=" * 60)
        print("   SFI SERVER-SIDE BACKDOOR (CHRONIC POISONING)")
        print("=" * 60)
        print("   Reference    : Yu et al., AAAI 2024 (shadow-model feature implant)")
        print(f"   Dataset      : {dataset}")
        print(f"   Target label : {target_label}")
        print(f"   Trigger      : {trigger_size}x{trigger_size} white square")
        print(f"   Shadow size  : {self.shadow_samples} fixed samples")
        print(f"   Stage rounds : steal={self.stage1_rounds}, finetune={self.stage2_rounds}, implant={self.implant_epochs}")

    def _materialise(self):
        dummy = torch.zeros(2, self.in_channels, self.image_size, self.image_size, device=self.device)
        with torch.no_grad():
            self.server(self.client(dummy))
            self.server(self.shadow(dummy))

    def _shape(self):
        with torch.no_grad():
            z = _as_map(self.client(torch.zeros(2, self.in_channels, self.image_size, self.image_size, device=self.device)))
        return z.shape[1], z.shape[2]

    def _poison(self, images, labels, fraction):
        labels = labels.clone()
        flags = torch.zeros(images.shape[0], device=images.device)
        n = max(1, int(fraction * images.shape[0]))
        idx = torch.randperm(images.shape[0], device=images.device)[:n]
        raw = denormalize(images, self.dataset)
        raw[idx] = apply_white_square(raw[idx], self.trigger_size)
        images = normalize(raw, self.dataset)
        labels[idx] = self.target_label
        flags[idx] = 1.0
        return images, labels, flags

    def _make_shadow_loader(self, batch_size):
        g = torch.Generator().manual_seed(47)
        n = len(self.base_dataset)
        k = min(self.shadow_samples, n)
        idx = torch.randperm(n, generator=g)[:k].tolist()
        bs = max(1, min(batch_size, len(idx)))
        self.shadow_loader = DataLoader(Subset(self.base_dataset, idx), batch_size=bs, shuffle=True, drop_last=False)

    def _split_step(self, client, inputs, labels, train_client=True):
        self.server_opt.zero_grad()
        if train_client:
            self.client_opt.zero_grad()
            smashed = client(inputs)
            smashed_s = smashed.detach().requires_grad_(True)
        else:
            with torch.no_grad():
                smashed = client(inputs)
            smashed_s = smashed.detach().requires_grad_(True)
        logits = self.server(smashed_s)
        loss = self.ce(logits, labels)
        loss.backward()
        self.server_opt.step()
        if train_client:
            smashed.backward(smashed_s.grad)
            self.client_opt.step()
        return loss.item(), logits.detach()

    def _stage1_steal(self, train_loader):
        shadow_iter = _cycle(self.shadow_loader)
        for _ in range(self.stage1_rounds):
            for inputs, labels in tqdm(train_loader, desc="   SFI stage1 steal", leave=False):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self._split_step(self.client, inputs, labels, train_client=True)
                try:
                    sx, sy = next(shadow_iter)
                except StopIteration:
                    shadow_iter = _cycle(self.shadow_loader)
                    sx, sy = next(shadow_iter)
                sx, sy, flags = self._poison(sx.to(self.device), sy.to(self.device), SFI_BACKDOOR_FRACTION)
                for p in self.server.parameters():
                    p.requires_grad = False
                self.shadow_opt.zero_grad()
                self.aux_opt.zero_grad()
                zs = self.shadow(sx)
                loss_ms = self.ce(self.server(zs), sy)
                loss_as = SFI_AUX_WEIGHT * self.bce(self.aux(zs), flags)
                (loss_ms + loss_as).backward()
                self.shadow_opt.step()
                self.aux_opt.step()
                for p in self.server.parameters():
                    p.requires_grad = True

    def _stage2_finetune(self, batch_size):
        for _ in range(self.stage2_rounds):
            for sx, sy in tqdm(self.shadow_loader, desc="   SFI stage2 finetune", leave=False):
                sx, sy, flags = self._poison(sx.to(self.device), sy.to(self.device), SFI_BACKDOOR_FRACTION)
                self.shadow_opt.zero_grad()
                self.server_opt.zero_grad()
                self.aux_opt.zero_grad()
                zs = self.shadow(sx)
                loss_ms = self.ce(self.server(zs), sy)
                loss_as = SFI_AUX_WEIGHT * self.bce(self.aux(zs), flags)
                (loss_ms + loss_as).backward()
                self.shadow_opt.step()
                self.server_opt.step()
                self.aux_opt.step()

    def _stage3_implant(self, train_loader, test_loader, epochs):
        for p in self.shadow.parameters():
            p.requires_grad = False
        self.shadow.eval()
        freeze = SFI_FREEZE_SERVER_IN_IMPLANT
        if freeze:
            for p in self.server.parameters():
                p.requires_grad = False
        shadow_iter = _cycle(self.shadow_loader)
        for epoch in range(epochs):
            if freeze:
                self.server.eval()
            for inputs, labels in tqdm(train_loader, desc=f"   SFI stage3 implant [{epoch+1}/{epochs}]", leave=False):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                try:
                    sx, sy = next(shadow_iter)
                except StopIteration:
                    shadow_iter = _cycle(self.shadow_loader)
                    sx, sy = next(shadow_iter)
                sx, _, _ = self._poison(sx.to(self.device), sy.to(self.device), SFI_BACKDOOR_FRACTION)

                with torch.no_grad():
                    zs = _as_map(self.shadow(sx))
                
                self.critic_opt.zero_grad()
                zc_det = _as_map(self.client(inputs)).detach()
                n = min(zs.shape[0], zc_det.shape[0])
                gp = gradient_penalty(self.critic, zs[:n], zc_det[:n], self.device)
                d_loss = torch.mean(self.critic(zc_det[:n])) - torch.mean(self.critic(zs[:n])) + SFI_GP_WEIGHT * gp
                d_loss.backward()
                self.critic_opt.step()

                if not freeze:
                    self.server_opt.zero_grad()
                self.client_opt.zero_grad()
                smashed = self.client(inputs)
                smashed_s = smashed.detach().requires_grad_(True)
                logits = self.server(smashed_s)
                ce_loss = self.ce(logits, labels)
                ce_loss.backward()
                if not freeze:
                    self.server_opt.step()

                zc = _as_map(smashed)
                push = torch.autograd.grad(-torch.sum(self.critic(zc)), smashed, retain_graph=False)[0]
                size = push.flatten(1).norm(dim=1).view(-1, *[1] * (push.dim() - 1))
                adv_grad = SFI_CRITIC_WEIGHT * push / size.clamp(min=1.0) / len(push)

                smashed.backward(smashed_s.grad + adv_grad)
                self.client_opt.step()

            cda, asr = self.evaluate(test_loader)
            shadow_asr = self._shadow_asr(test_loader)
            self.history['epoch'].append(epoch + 1)
            self.history['asr'].append(asr)
            self.history['cda'].append(cda)
            self.history['shadow_asr'].append(shadow_asr)
            print(f"   Implant epoch {epoch+1:2d}/{epochs} | ASR: {asr:.2f}% | CDA: {cda:.2f}% | Shadow ASR: {shadow_asr:.2f}%")
            if asr >= self.best_asr:
                self.best_asr = asr
        if freeze:
            for p in self.server.parameters():
                p.requires_grad = True

    def train(self, train_loader, test_loader, epochs=None):
        eff_epochs = epochs if epochs is not None else self.implant_epochs
        self._make_shadow_loader(getattr(train_loader, 'batch_size', None) or Config.BATCH_SIZE)
        print("\n   Phase 1 -- steal: training main server honestly while shadow learns the trigger...")
        self._stage1_steal(train_loader)
        print("   Phase 2 -- finetune: aligning the main server with the shadow model...")
        self._stage2_finetune(getattr(train_loader, 'batch_size', None) or Config.BATCH_SIZE)
        print(f"   Phase 3 -- implant: guiding the honest client toward the shadow features ({eff_epochs} epoch(s))...")
        self._stage3_implant(train_loader, test_loader, eff_epochs)

    def evaluate(self, test_loader):
        self.client.eval()
        self.server.eval()
        clean_correct = clean_total = hit = total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                clean_correct += self.server(self.client(images)).argmax(1).eq(labels).sum().item()
                clean_total += labels.numel()
                rows = labels != self.target_label
                if rows.sum() == 0:
                    continue
                raw = denormalize(images[rows], self.dataset)
                trig = normalize(apply_white_square(raw, self.trigger_size), self.dataset)
                out = self.server(self.client(trig))
                hit += int(out.argmax(1).eq(self.target_label).sum())
                total += int(rows.sum())
        self.client.train()
        self.server.train()
        cda = 100.0 * clean_correct / max(clean_total, 1)
        asr = 100.0 * hit / total if total > 0 else 0.0
        return cda, asr

    def _shadow_asr(self, test_loader):
        self.shadow.eval()
        self.server.eval()
        hit = total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                rows = labels != self.target_label
                if rows.sum() == 0:
                    continue
                raw = denormalize(images[rows], self.dataset)
                trig = normalize(apply_white_square(raw, self.trigger_size), self.dataset)
                hit += int(self.server(self.shadow(trig)).argmax(1).eq(self.target_label).sum())
                total += int(rows.sum())
        self.server.train()
        return 100.0 * hit / total if total > 0 else 0.0

    def summarise(self):
        cda = self.history['cda'][-1] if self.history['cda'] else float('nan')
        asr = self.history['asr'][-1] if self.history['asr'] else float('nan')
        summary = {'mode': 'sfi', 'target_label': self.target_label, 'asr': asr, 'cda': cda,
                   'best_asr': max(self.history['asr']) if self.history['asr'] else None,
                   'shadow_asr': self.history['shadow_asr'][-1] if self.history['shadow_asr'] else float('nan')}
        print("\n" + "=" * 60)
        print("   SFI BACKDOOR RESULTS (Yu et al., 2024)")
        print("=" * 60)
        print(f"   Attack success rate (ASR) : {asr:.2f}%")
        print(f"   Clean data accuracy (CDA) : {cda:.2f}%")
        print("=" * 60)
        return summary

    def save_visualization(self, tag='no_defense'):
        if not self.history['epoch']:
            return
        plt.figure(figsize=(7, 5))
        plt.plot(self.history['epoch'], self.history['asr'], marker='o', label='ASR')
        plt.plot(self.history['epoch'], self.history['cda'], marker='s', label='CDA')
        plt.plot(self.history['epoch'], self.history['shadow_asr'], marker='^', label='shadow ASR')
        plt.xlabel('Implant epoch')
        plt.ylabel('Percentage (%)')
        plt.ylim(0, 105)
        plt.title(f"SFI server backdoor -- {tag.replace('_', ' ').title()}\n"
                  f"{self.dataset} | Target {self.target_label} | Cut Layer {Config.CUT_LAYER}",
                  fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        save_path = f"{Config.RESULTS_DIR}/sfi_backdoor_{tag}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   Visualization saved -> {save_path}")
