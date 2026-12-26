import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from all_attacks.fora_attack_v2 import (FORAOfficialV2, _as_map, to_tanh, from_tanh, gradient_penalty,
                                        FORA_GP_WEIGHT, FORA_PRINT_FREQ)
from all_attacks.fsha_attack import compute_ssim, denormalize
from all_defences.triguard_defense import ShareView
from all_defences.triguard_frozen_adapter import freeze_in_place, frozen_encoder_path

PARTS = {
    'none': dict(frozen=False, shares=False,
                 name='No defence, same iteration budget as the defended runs (fair comparison)'),
    'frozen': dict(frozen=True, shares=False,
                   name='Frozen pretrained client only (no gradient returned to the client)'),
    'shares': dict(frozen=False, shares=True,
                   name='Secret-shared smashed data only (attacking server sees its share)'),
    'both': dict(frozen=True, shares=True,
                 name='Frozen client + secret-shared smashed data (TriGuard v2 parts that act on FORA)'),
}
NOT_USED = ('secret-shared server weights (P1): FORA never uses the server weights | private top: single-client '
            'attack, no averaging | Februus F2: only for the server backdoor')
SOURCES = {
    'frozen': 'frozen client: SplitFrozen / Han et al. local-loss SL; pretrained on CIFAR-100 (CIFAR-10 runs) or an '
              'autoencoder (MNIST runs)',
    'shares': 'secret sharing: SplitFSS full-ring additive shares, two non-colluding servers',
}


def load_frozen(client, device):
    path = frozen_encoder_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"pretrained client not found: {path} (run run_triguard_freeze.py for this dataset, "
                                f"model and cut first)")
    return freeze_in_place(client.to(device), torch.load(path, map_location=device)), path


class ShareViewClient(nn.Module):

    def __init__(self, client, view):
        super().__init__()
        self.client = client
        self.view = view

    def forward(self, x):
        return safe(self.view(self.client(x)))


class SafeOut(nn.Module):

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z):
        return safe(self.m(z))


def safe(z):
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def finite(*xs):
    return all(bool(torch.isfinite(x).all()) for x in xs)


class DefendedFORAV2(FORAOfficialV2):

    def __init__(self, victim_client, victim_server, in_channels, img, dataset, tag, frozen, shares,
                 share_mode='full_ring'):
        super().__init__(victim_client, victim_server, in_channels, img, dataset=dataset, tag=tag)
        self.frozen, self.shares = bool(frozen), bool(shares)
        self.share = ShareView(share_mode) if self.shares else None
        self.skipped = {'pseudo': 0, 'pseudo_inv': 0, 'discriminator': 0, 'target_inv': 0}
        print(f"  Defence parts      : frozen client {'ON' if self.frozen else 'off'} | secret-shared smashed data "
              f"{'ON (' + share_mode + ')' if self.shares else 'off'}")

    def attacker_view(self, z):
        return safe(self.share.server_view(z)) if self.shares else z

    def _step(self, target_data, target_label, shadow_data, n, total):
        dev = self.device
        target_data, target_label = target_data.to(dev), target_label.to(dev)
        shadow_data = shadow_data.to(dev)
        target_img = to_tanh(denormalize(target_data, self.dataset))
        shadow_img = to_tanh(denormalize(shadow_data, self.dataset))

        self.client.train()
        self.server.train()
        self.target_invmodel.train()
        self.client_opt.zero_grad()
        self.server_opt.zero_grad()
        smashed = self.client(target_data)
        inter = smashed.detach().requires_grad_()
        out = self.server(inter)
        ce = F.cross_entropy(out, target_label)
        ce.backward()
        if not self.frozen:
            smashed.backward(inter.grad.clone())
            self.client_opt.step()
        self.server_opt.step()
        target_inter = _as_map(self.attacker_view(smashed.detach()))

        self.target_invmodel_optimizer.zero_grad()
        target_inv_loss = F.mse_loss(self.target_invmodel(target_inter), target_img)
        if finite(target_inv_loss):
            target_inv_loss.backward()
            self.target_invmodel_optimizer.step()
        else:
            self.skipped['target_inv'] += 1

        self.pseudo_model.train()
        self.pseudo_invmodel.train()
        self.discriminator.train()
        self.pseudo_optimizer.zero_grad()
        pseudo_output = _as_map(self.pseudo_model(shadow_data))
        self.mkmmd_loss.train()
        target = target_inter.view(pseudo_output.size(0), -1)
        source = pseudo_output.view(pseudo_output.size(0), -1)
        mkmmd = self.mkmmd_loss(target, source)
        d_output_pseudo = self.discriminator(pseudo_output)
        pseudo_d_loss = (1 - self.a) * torch.mean(d_output_pseudo) + self.a * mkmmd
        if finite(pseudo_d_loss):
            pseudo_d_loss.backward()
            self.pseudo_optimizer.step()
        else:
            self.skipped['pseudo'] += 1

        for para in self.pseudo_model.parameters():
            para.requires_grad = False
        with torch.no_grad():
            pseudo_invmodel_input = _as_map(self.pseudo_model(shadow_data)).detach()
        pseudo_inv_loss = F.mse_loss(self.pseudo_invmodel(pseudo_invmodel_input), shadow_img)
        self.pseudo_invmodel_optimizer.zero_grad()
        if finite(pseudo_inv_loss):
            pseudo_inv_loss.backward()
            self.pseudo_invmodel_optimizer.step()
        else:
            self.skipped['pseudo_inv'] += 1

        self.discriminator_optimizer.zero_grad()
        adv_target_logits = self.discriminator(target_inter)
        adv_ae_logits = self.discriminator(pseudo_output.detach())
        vanila_D_loss = torch.mean(adv_target_logits) - torch.mean(adv_ae_logits)
        D_loss = vanila_D_loss + FORA_GP_WEIGHT * gradient_penalty(self.discriminator, pseudo_output.detach(),
                                                                   target_inter, dev)
        if finite(D_loss):
            D_loss.backward()
            self.discriminator_optimizer.step()
        else:
            self.skipped['discriminator'] += 1
        for para in self.pseudo_model.parameters():
            para.requires_grad = True

        if n % FORA_PRINT_FREQ == 0 or n == total:
            self.pseudo_invmodel.eval()
            self.target_invmodel.eval()
            with torch.no_grad():
                orig = denormalize(target_data, self.dataset)
                rp = safe(from_tanh(self.pseudo_invmodel(target_inter)))
                rt = safe(from_tanh(self.target_invmodel(target_inter)))
                sp = float(np.mean([compute_ssim(orig[i:i + 1], rp[i:i + 1]) for i in range(orig.shape[0])]))
                st = float(np.mean([compute_ssim(orig[i:i + 1], rt[i:i + 1]) for i in range(orig.shape[0])]))
            for k, v in (('iteration', n), ('mkmmd', mkmmd.item()), ('pseudo_d_loss', pseudo_d_loss.item()),
                         ('D_loss', D_loss.item()), ('pseudo_inv_loss', pseudo_inv_loss.item()),
                         ('target_inv_loss', target_inv_loss.item()), ('victim_ce', ce.item()),
                         ('batch_ssim_pseudo', sp), ('batch_ssim_target', st)):
                self.history[k].append(v)
            print(f"  Iter {n:6d}/{total} | MK-MMD {mkmmd.item():.4g} | D {D_loss.item():.4g} | "
                  f"PseudoInv {pseudo_inv_loss.item():.4f} | TargetInv {target_inv_loss.item():.4f} | "
                  f"victim CE {ce.item():.3f} | batch SSIM attack {sp:.3f} / reference {st:.3f} | "
                  f"skipped steps {sum(self.skipped.values())}", flush=True)

    def _attacker_client(self):
        return ShareViewClient(self.client, self.attacker_view) if self.shares else self.client

    @torch.no_grad()
    def reconstruct(self, loader, num_images, tag=None):
        real, pinv, tinv = self.client, self.pseudo_invmodel, self.target_invmodel
        self.client = self._attacker_client()
        self.pseudo_invmodel, self.target_invmodel = SafeOut(pinv), SafeOut(tinv)
        try:
            out = super().reconstruct(loader, num_images, tag=tag)
        finally:
            self.client, self.pseudo_invmodel, self.target_invmodel = real, pinv, tinv
        out['skipped_steps'] = dict(self.skipped)
        return out

    @torch.no_grad()
    def reconstruct_batch(self, x):
        real, pinv = self.client, self.pseudo_invmodel
        self.client, self.pseudo_invmodel = self._attacker_client(), SafeOut(pinv)
        try:
            return super().reconstruct_batch(x)
        finally:
            self.client, self.pseudo_invmodel = real, pinv
