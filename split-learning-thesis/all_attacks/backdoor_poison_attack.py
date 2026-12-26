import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm

from torch.utils.data import DataLoader, Subset

from config import Config

SERVER_ALPHA = 0.5
SERVER_POISON_FRACTION = 0.5
SERVER_AUX_FRACTION = 0.1
SERVER_TRIGGER_SIZE = 8
SERVER_TRIGGER_TOP = 2
SERVER_TRIGGER_SEED = 47

def _get_norm_stats(dataset, device):
    if dataset == 'CIFAR10':
        mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
        std  = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1, 3, 1, 1)
    else:
        mean = torch.tensor([0.1307], device=device).view(1, 1, 1, 1)
        std  = torch.tensor([0.3081], device=device).view(1, 1, 1, 1)
    return mean, std


def denormalize(x, dataset):
    mean, std = _get_norm_stats(dataset, x.device)
    return torch.clamp(x * std + mean, 0.0, 1.0)


def normalize(x, dataset):
    mean, std = _get_norm_stats(dataset, x.device)
    return (x - mean) / std


def apply_trigger_patch(images_raw01, patch_size=4, value=1.0):
    patched = images_raw01.clone()
    h, w = patched.shape[-2], patched.shape[-1]
    patched[:, :, h - patch_size:h, w - patch_size:w] = value
    return patched


def make_server_trigger(channels, size=SERVER_TRIGGER_SIZE, seed=SERVER_TRIGGER_SEED):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(channels, size, size, generator=g)


def apply_server_trigger(images_raw01, pattern, top=SERVER_TRIGGER_TOP):
    patched = images_raw01.clone()
    size = pattern.shape[-1]
    w = patched.shape[-1]
    left = (w - size) // 2
    patched[:, :, top:top + size, left:left + size] = pattern.to(patched.device)
    return patched


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


def extract_targets(base_dataset):
    targets = getattr(base_dataset, 'targets', None)
    if targets is None:
        targets = [base_dataset[i][1] for i in range(len(base_dataset))]
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    return np.asarray(targets)


class DummyNoDefense:

    def protect(self, smashed_data, labels=None):
        return smashed_data

    def __repr__(self):
        return "DummyNoDefense()"

class BackdoorPoisonAttack:

    def __init__(self, client_model, server_model, base_dataset, dataset=Config.DATASET,
                 num_classes=Config.NUM_CLASSES, mode='client', target_label=0,
                 poison_rate=0.05, patch_size=4, trigger_value=1.0,
                 surrogate_builder=None, learning_rate=1e-3,
                 model_tag='vanilla'):

        assert mode in ('client', 'server'), "mode must be 'client' or 'server'"

        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset = dataset
        self.num_classes = num_classes
        self.mode = mode
        self.target_label = target_label
        self.poison_rate = poison_rate
        self.patch_size = patch_size
        self.trigger_value = trigger_value
        self.model_tag = model_tag

        self.client_model = client_model.to(self.device)
        self.server_model = server_model.to(self.device)

        self.client_optimizer = optim.Adam(self.client_model.parameters(), lr=learning_rate)
        self.server_optimizer = optim.Adam(self.server_model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()

        self.targets = extract_targets(base_dataset)
        self.base_dataset = base_dataset
        self.aux_loader = None
        self.server_trigger = make_server_trigger(1 if dataset == 'MNIST' else 3) if mode == 'server' else None

        self.surrogate_client = None
        self.surrogate_optimizer = None
        if mode == 'server':
            if surrogate_builder is None:
                raise ValueError(
                    "mode='server' requires a surrogate_builder callable that "
                    "returns a fresh client-architecture instance."
                )
            self.surrogate_client = surrogate_builder().to(self.device)
            self.surrogate_optimizer = optim.Adam(self.surrogate_client.parameters(), lr=learning_rate)

        self.history = {'epoch': [], 'asr': [], 'cda': []}
        if mode == 'server':
            self.history['surrogate_asr'] = []
        self.best_asr = 0.0

        os.makedirs(Config.SAVE_DIR, exist_ok=True)
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)

        print("\n" + "=" * 60)
        print("   BACKDOOR POISONING ATTACK -- MODEL INTEGRITY")
        print("=" * 60)
        print(f"  Mode            : {mode}")
        ref = "Chen et al., arXiv 2017 [25]" if mode == 'client' \
              else "Tajalli, Ersoy and Picek, 2023 (surrogate-client server-side backdoor, arXiv 2302.09578)"
        print(f"  Reference       : {ref}")
        print(f"  Dataset         : {dataset}")
        print(f"  Target label    : {target_label}")
        if mode == 'client':
            print(f"  Poison rate     : {poison_rate}")
            print(f"  Trigger         : {patch_size}x{patch_size} patch, value={trigger_value} "
                  f"(BadNets-style, bottom-right corner)")
        else:
            print(f"  Surrogate data  : {SERVER_AUX_FRACTION:.0%} i.i.d. share of the training set, "
                  f"{SERVER_POISON_FRACTION:.0%} of each surrogate batch poisoned")
            print(f"  Combined loss   : alpha={SERVER_ALPHA} * L_innocent + (1 - alpha) * L_surrogate, every iteration")
            print(f"  Trigger         : {SERVER_TRIGGER_SIZE}x{SERVER_TRIGGER_SIZE} random-valued square, upper middle (paper)")
        print(f"  Defense         : none during training (attacker trains undefended); "
              f"pass defense= to evaluate() to test one afterwards")


    def load_clean_init(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            print(f"\n[!] No clean checkpoint found at: {checkpoint_path}")
            print("    Starting the attack from a random init instead.")
            return False

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        try:
            self.client_model.load_state_dict(ckpt['client_state'])
            self.server_model.load_state_dict(ckpt['server_state'])
            if self.surrogate_client is not None:
                self.surrogate_client.load_state_dict(ckpt['client_state'])
        except RuntimeError:
            print(f"\n[!] Clean checkpoint {checkpoint_path} was trained at a different "
                  f"cut layer (current cut = {Config.CUT_LAYER}).")
            print("    Starting the attack from a random init instead.")
            return False

        print(f"\n[✓] Loaded clean checkpoint: {checkpoint_path}")
        print(f"    Clean accuracy: {ckpt.get('best_acc', float('nan')):.2f}%")
        return True

    def _cut_suffix(self):
        if self.model_tag.lower().startswith('vanilla'):
            return ""
        return f"_cut{Config.CUT_LAYER}"

    def _checkpoint_path(self):
        mode = 'server_tajalli' if self.mode == 'server' else self.mode
        return (f"{Config.SAVE_DIR}/best_backdoor_{mode}_{self.model_tag}"
                f"{self._cut_suffix()}_{self.dataset}.pth")

    def load_checkpoint(self):
        path = self._checkpoint_path()
        if not os.path.exists(path):
            return False
        ckpt = torch.load(path, map_location=self.device)
        self.client_model.load_state_dict(ckpt['client_state'])
        self.server_model.load_state_dict(ckpt['server_state'])
        self.history = ckpt.get('history', self.history)
        self.best_asr = ckpt.get('best_asr', 0.0)
        print(f"\n[✓] Found existing poisoned checkpoint: {path}")
        print(f"    Best ASR so far: {self.best_asr:.2f}%")
        return True

    def _save_checkpoint(self, epoch, asr, cda):
        path = self._checkpoint_path()
        torch.save({
            'epoch': epoch,
            'client_state': self.client_model.state_dict(),
            'server_state': self.server_model.state_dict(),
            'best_asr': asr,
            'cda': cda,
            'history': self.history,
            'dataset': self.dataset,
            'mode': self.mode,
            'model_tag': self.model_tag,
            'target_label': self.target_label,
            'poison_rate': self.poison_rate,
        }, path)


    def _trigger(self, raw):
        if self.mode == 'server':
            return apply_server_trigger(raw, self.server_trigger)
        return apply_trigger_patch(raw, self.patch_size, self.trigger_value)

    def _poison_batch(self, images, labels, rate=None):
        rate = self.poison_rate if rate is None else rate
        labels = labels.clone()
        eligible = (labels != self.target_label).nonzero(as_tuple=True)[0]
        mask = torch.zeros(images.shape[0], dtype=torch.bool, device=images.device)
        if eligible.numel() == 0:
            return images, labels, mask

        n_poison = max(1, int(rate * images.shape[0]))
        n_poison = min(n_poison, eligible.numel())
        perm = torch.randperm(eligible.numel(), device=images.device)[:n_poison]
        chosen = eligible[perm]

        raw = denormalize(images, self.dataset)
        raw[chosen] = self._trigger(raw[chosen])
        images = normalize(raw, self.dataset)
        labels[chosen] = self.target_label
        mask[chosen] = True

        return images, labels, mask

    def _apply_trigger_eval(self, images):
        return normalize(self._trigger(denormalize(images, self.dataset)), self.dataset)


    def pretrain_server_backdoor(self, auxiliary_loader, epochs=5):
        batch_size = getattr(auxiliary_loader, 'batch_size', None) or Config.BATCH_SIZE
        g = torch.Generator().manual_seed(SERVER_TRIGGER_SEED)
        n = len(self.base_dataset)
        idx = torch.randperm(n, generator=g)[:max(1, int(SERVER_AUX_FRACTION * n))].tolist()
        self.aux_loader = DataLoader(Subset(self.base_dataset, idx), batch_size=batch_size, shuffle=True, drop_last=True)
        print(f"\n  Phase 1 -- surrogate client set up with {len(idx)} training images "
              f"(no separate pre-training: as in the paper, the surrogate is trained jointly in Phase 2; "
              f"the loader and epochs={epochs} passed here are not used)")


    def _server_step(self, inputs, labels, sur_inputs, sur_labels):
        self.client_optimizer.zero_grad()
        self.server_optimizer.zero_grad()
        self.surrogate_optimizer.zero_grad()

        smashed = self.client_model(inputs)
        smashed_server = smashed.detach().requires_grad_(True)
        outputs = self.server_model(smashed_server)
        loss_innocent = self.criterion(outputs, labels)

        sur_outputs = self.server_model(self.surrogate_client(sur_inputs))
        loss_surrogate = self.criterion(sur_outputs, sur_labels)

        loss = SERVER_ALPHA * loss_innocent + (1.0 - SERVER_ALPHA) * loss_surrogate
        loss.backward()
        self.server_optimizer.step()
        self.surrogate_optimizer.step()

        smashed.backward(smashed_server.grad)
        self.client_optimizer.step()

        return loss_innocent.item(), outputs.detach()


    def _split_step(self, inputs, labels):

        self.client_optimizer.zero_grad()
        smashed_data = self.client_model(inputs)

        smashed_data_server = smashed_data.detach().requires_grad_(True)

        self.server_optimizer.zero_grad()
        outputs = self.server_model(smashed_data_server)
        loss = self.criterion(outputs, labels)
        loss.backward()
        self.server_optimizer.step()

        smashed_data.backward(smashed_data_server.grad)
        self.client_optimizer.step()

        return loss.item(), outputs.detach()

    def train(self, train_loader, test_loader, epochs=10):

        print(f"\n  Phase 2 -- split-learning training ({epochs} epoch(s), "
              f"client is {'malicious' if self.mode == 'client' else 'honest'})...")

        self.client_model.train()
        self.server_model.train()
        sur_iter = None
        if self.mode == 'server':
            if self.aux_loader is None:
                self.pretrain_server_backdoor(train_loader)
            self.surrogate_client.train()
            sur_iter = _cycle(self.aux_loader)

        for epoch in range(epochs):
            running_loss, correct, total = 0.0, 0, 0
            progress = tqdm(train_loader, desc=f"  Poison epoch [{epoch+1}/{epochs}]", leave=False)

            for images, labels in progress:
                images = images.to(self.device)
                labels = labels.to(self.device)

                if self.mode == 'client':
                    images, labels, _ = self._poison_batch(images, labels)
                    loss_value, outputs = self._split_step(images, labels)
                else:
                    sx, sy = next(sur_iter)
                    sx, sy, _ = self._poison_batch(sx.to(self.device), sy.to(self.device), rate=SERVER_POISON_FRACTION)
                    loss_value, outputs = self._server_step(images, labels, sx, sy)

                running_loss += loss_value
                total += labels.size(0)
                correct += outputs.argmax(1).eq(labels).sum().item()
                progress.set_postfix({'Loss': f'{loss_value:.4f}', 'Acc': f'{100.*correct/total:.1f}%'})

            clean_acc, attack_success = self.evaluate(test_loader)
            self.history['epoch'].append(epoch + 1)
            self.history['asr'].append(attack_success)
            self.history['cda'].append(clean_acc)
            extra = ""
            if self.mode == 'server':
                sur_asr = self.evaluate_surrogate(test_loader)
                self.history['surrogate_asr'].append(sur_asr)
                extra = f" | Surrogate ASR: {sur_asr:.2f}%"

            print(f"  Epoch {epoch+1:2d}/{epochs} | "
                  f"Loss: {running_loss/len(train_loader):.4f} | "
                  f"ASR: {attack_success:.2f}% | CDA: {clean_acc:.2f}%{extra}")

            if attack_success >= self.best_asr:
                self.best_asr = attack_success
                self._save_checkpoint(epoch, attack_success, clean_acc)


    def evaluate(self, test_loader, defense=None):

        active_defense = defense if defense is not None else DummyNoDefense()

        self.client_model.eval()
        self.server_model.eval()

        clean_correct, clean_total = 0, 0
        attack_success, attack_total = 0, 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                smashed = active_defense.protect(self.client_model(images), labels)
                outputs = self.server_model(smashed)
                clean_total += labels.size(0)
                clean_correct += outputs.argmax(1).eq(labels).sum().item()

                rows = labels != self.target_label
                if rows.sum() == 0:
                    continue

                triggered = self._apply_trigger_eval(images[rows])
                triggered_smashed = active_defense.protect(
                    self.client_model(triggered), labels[rows]
                )
                triggered_outputs = self.server_model(triggered_smashed)
                attack_total += int(rows.sum())
                attack_success += int(triggered_outputs.argmax(1).eq(self.target_label).sum())

        self.client_model.train()
        self.server_model.train()

        clean_accuracy = 100.0 * clean_correct / clean_total
        success_rate = 100.0 * attack_success / attack_total if attack_total > 0 else 0.0
        return clean_accuracy, success_rate

    def evaluate_surrogate(self, test_loader):
        self.surrogate_client.eval()
        self.server_model.eval()
        hit, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                rows = labels != self.target_label
                if rows.sum() == 0:
                    continue
                out = self.server_model(self.surrogate_client(self._apply_trigger_eval(images[rows])))
                hit += int(out.argmax(1).eq(self.target_label).sum())
                total += int(rows.sum())
        self.surrogate_client.train()
        self.server_model.train()
        return 100.0 * hit / total if total > 0 else 0.0

    def summarise(self):
        clean_acc = self.history['cda'][-1] if self.history['cda'] else float('nan')
        asr = self.history['asr'][-1] if self.history['asr'] else float('nan')

        summary = {
            'mode': self.mode,
            'target_label': self.target_label,
            'poison_rate': self.poison_rate,
            'asr': asr,
            'cda': clean_acc,
        }
        if self.mode == 'server':
            summary['surrogate_asr'] = self.history['surrogate_asr'][-1] if self.history['surrogate_asr'] else float('nan')
            summary['alpha'] = SERVER_ALPHA

        print("\n" + "=" * 60)
        print(f"   BACKDOOR POISONING RESULTS -- mode='{self.mode}' (no defense)")
        print("=" * 60)
        print(f"  Attack success rate (ASR) : {asr:.2f}%")
        print(f"  Clean data accuracy (CDA) : {clean_acc:.2f}%")
        print("=" * 60)

        return summary

    def save_visualization(self, tag='no_defense'):
        if len(self.history['epoch']) == 0:
            return

        plt.figure(figsize=(7, 5))
        plt.plot(self.history['epoch'], self.history['asr'], marker='o', linewidth=2, label='ASR')
        plt.plot(self.history['epoch'], self.history['cda'], marker='s', linewidth=2, label='CDA')
        plt.xlabel('Epoch')
        plt.ylabel('Percentage (%)')
        plt.ylim(0, 105)
        plt.title(f"Backdoor Poisoning ({self.mode}) -- {tag.replace('_', ' ').title()}\n"
                  f"{self.dataset} | Target Label {self.target_label} | Cut Layer {Config.CUT_LAYER}",
                  fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)

        save_path = (f"{Config.RESULTS_DIR}/backdoor_poison_{self.mode}_{self.model_tag}"
                     f"{self._cut_suffix()}_{self.dataset}_{tag}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Visualization saved -> {save_path}")