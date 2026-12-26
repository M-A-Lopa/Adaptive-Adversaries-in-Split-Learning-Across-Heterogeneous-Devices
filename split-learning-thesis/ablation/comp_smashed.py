import os
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import comp_common as CC
from comp_common import Config, E
from existing_defense.r3elu_defense import clip_k, rr_probability, sample_laplace
from existing_defense.pham_dpsl_defense import sigma_from_epsilon

R3ELU_C = 10.0
DPSL_DELTA = 1e-5
DPSL_EPS = (1.0, 4.0, 16.0, 64.0)
RAKE_BETA, RAKE_GAMMA = 0.6, 0.4
RAKE_SEEDS = (0, 1)

R3ELU_PARTS = {
    'r3elu_clipk': dict(use_clipk=True, use_rr=False, use_laplace=False),
    'r3elu_random_zeroing': dict(use_clipk=False, use_rr=True, use_laplace=False),
    'r3elu_laplace_noise': dict(use_clipk=False, use_rr=False, use_laplace=True),
    'r3elu_all_three': dict(use_clipk=True, use_rr=True, use_laplace=True),
}
R3ELU_NAMES = {'r3elu_clipk': 'R-a Clip-K', 'r3elu_random_zeroing': 'R-b Random zeroing',
               'r3elu_laplace_noise': 'R-c Laplace noise', 'r3elu_all_three': 'R-d All three R3eLU parts'}
SOURCE_R3ELU = 'R3eLU (Mao et al. 2023), forward part only, fine-grained budget off (needs client gradients)'
SOURCE_DPSL = 'DP-SL (Pham et al.): clamp to [0,1] + Gaussian noise on the smashed data, also at inference'


def r3elu_levels(n_features):
    K = max(1, n_features // 2)
    return [('paper_eps1', 1.0), ('noise_about_activation_size', 4.0 * K), ('noise_tenth_of_activation', 40.0 * K)]


class R3eLUForward:

    def __init__(self, n_features, epsilon, use_clipk, use_rr, use_laplace, C=R3ELU_C):
        self.N = int(n_features)
        self.K = max(1, self.N // 2)
        self.C = float(C)
        self.epsilon = float(epsilon) if epsilon is not None else None
        self.use_clipk, self.use_rr, self.use_laplace = use_clipk, use_rr, use_laplace

    def laplace_scale(self):
        return 2.0 * self.K * self.C / (self.epsilon / 2.0)

    @torch.no_grad()
    def __call__(self, z):
        shape = z.shape
        flat = z.reshape(shape[0], -1)
        v = clip_k(flat, self.K, self.C) if self.use_clipk else flat.clamp(min=0.0)
        if self.use_rr:
            ratio = v / (v.abs().amax(dim=1, keepdim=True) + 1e-12)
            keep = torch.rand_like(ratio) < rr_probability(ratio, self.epsilon / 2.0, self.K)
        else:
            keep = torch.ones_like(v, dtype=torch.bool)
        if self.use_laplace:
            v = torch.clamp(v + sample_laplace(v.shape, self.laplace_scale(), z.device), min=0.0)
        return torch.where(keep, v, torch.zeros_like(v)).reshape(shape)


class DPSLNoise:

    def __init__(self, epsilon, delta=DPSL_DELTA):
        self.epsilon = float(epsilon)
        self.sigma = sigma_from_epsilon(epsilon, delta, 1.0)

    @torch.no_grad()
    def __call__(self, z):
        z = z.clamp(0.0, 1.0)
        return z + torch.randn_like(z) * self.sigma


def smashed_components(n_features, include_membership_only=False):
    out = []
    for key, cfg in R3ELU_PARTS.items():
        if key == 'r3elu_clipk':
            out.append((key, R3ELU_NAMES[key], SOURCE_R3ELU, 'no_setting', None,
                        R3eLUForward(n_features, 1.0, **cfg)))
            continue
        for lvl, eps in r3elu_levels(n_features):
            out.append((key, R3ELU_NAMES[key], SOURCE_R3ELU, lvl, eps, R3eLUForward(n_features, eps, **cfg)))
    for eps in DPSL_EPS:
        out.append(('dpsl_gaussian_noise', 'DP-SL Gaussian noise', SOURCE_DPSL, f"eps{eps:g}", eps, DPSLNoise(eps)))
    return out


class ImageHash:

    def __init__(self, in_ch, secret_seed):
        g = torch.Generator().manual_seed(int(secret_seed))
        self.w = torch.randn(in_ch * 16, generator=g)

    def __call__(self, x):
        v = F.adaptive_avg_pool2d(x, 4).flatten(1)
        return (v @ self.w.to(x.device)) > 0


class RakeClient(nn.Module):

    def __init__(self, enc_a, enc_b, hasher):
        super().__init__()
        self.enc_a, self.enc_b = enc_a, enc_b
        self.hasher = hasher
        self.last = None

    def forward(self, x):
        za, zb = self.enc_a(x), self.enc_b(x)
        route = self.hasher(x)
        self.last = (za, zb, route)
        return torch.where(route.view(-1, *([1] * (za.dim() - 1))), zb, za)


def _mean_offdiag(m):
    n = m.shape[0]
    if n < 2:
        return m.new_zeros(())
    return (m.sum() - m.diagonal().sum()) / (n * (n - 1))


def rake_losses(client):
    za, zb, route = client.last
    ea = F.normalize(za[~route].flatten(1), dim=1)
    eb = F.normalize(zb[route].flatten(1), dim=1)
    if ea.shape[0] == 0 or eb.shape[0] == 0:
        zero = za.sum() * 0.0
        return zero, zero
    inter = (ea @ eb.t()).mean()
    intra = -0.5 * (_mean_offdiag(ea @ ea.t()) + _mean_offdiag(eb @ eb.t()))
    return inter, intra


def rake_extra_loss(client):
    inter, intra = rake_losses(client)
    return RAKE_BETA * inter + RAKE_GAMMA * intra


def _freeze_csv_settings():
    name = f"{Config.DATASET}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
    base = os.path.join(Config.RESULTS_DIR, 'triguard_freeze')
    if Config.DATASET == 'CIFAR10':
        path, ek, lk = os.path.join(base, 'public_cifar100', f"freeze_{name}.csv"), 'pretrain_epochs', 'pretrain_lr'
    else:
        path, ek, lk = os.path.join(base, f"freeze_{name}.csv"), 'ae_epochs', 'ae_lr'
    if not os.path.exists(path):
        return None, None, path
    d = pd.read_csv(path, keep_default_na=False)
    for _, r in d.iterrows():
        ep, lr = CC.fnum(r.get(ek)), CC.fnum(r.get(lk))
        if ep is not None and lr is not None:
            return int(ep), float(lr), path
    return None, None, path


def rake_encoder_path(seed):
    name = f"{Config.DATASET}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
    prefix = 'cifar100' if Config.DATASET == 'CIFAR10' else 'ae'
    suffix = '_quick' if E.QUICK_MODE else ''
    return os.path.join(CC.OUT_ROOT, 'rake_encoders', f"{prefix}_client_{name}_seed{seed}{suffix}.pt")


def _pretrain_public(ctx, epochs, lr, seed):
    from torchvision import datasets
    tr = datasets.CIFAR100(root=Config.DATA_DIR, train=True, download=True, transform=ctx['train_ds'].transform)
    trl = E.make_loader(tr, True)
    CC.set_seed(seed)
    dev = ctx['device']
    client = E.build_client(ctx['in_ch']).to(dev)
    head = E.build_server(ctx['in_ch'], 100).to(dev)
    client.eval(); head.eval()
    with torch.no_grad():
        head(client(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=dev)))
    opt = torch.optim.Adam(list(client.parameters()) + list(head.parameters()), lr=lr)
    for ep in range(epochs):
        client.train(); head.train()
        for i, (x, y) in enumerate(trl):
            if ctx['S']['quick'] and i >= 5:
                break
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            F.cross_entropy(head(client(x)), y).backward()
            opt.step()
        print(f"    [Rake encoder B, CIFAR-100 pretraining, seed {seed}] epoch {ep + 1}/{epochs}", flush=True)
    return client.state_dict()


def make_decoder(z_shape, in_ch, img):
    c, h, _ = z_shape
    layers = [nn.Conv2d(c, 64, 1), nn.BatchNorm2d(64), nn.ReLU()]
    size = h
    while size * 2 <= img:
        layers += [nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(64, 64, 3, padding=1),
                   nn.BatchNorm2d(64), nn.ReLU()]
        size *= 2
    layers += [nn.Upsample(size=(img, img), mode='bilinear', align_corners=False), nn.Conv2d(64, in_ch, 3, padding=1)]
    return nn.Sequential(*layers)


def _pretrain_ae(ctx, epochs, lr, seed):
    CC.set_seed(seed)
    dev = ctx['device']
    client = E.build_client(ctx['in_ch']).to(dev)
    client.eval()
    with torch.no_grad():
        zs = tuple(client(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=dev)).shape[1:])
    dec = make_decoder(zs, ctx['in_ch'], ctx['img']).to(dev)
    opt = torch.optim.Adam(list(client.parameters()) + list(dec.parameters()), lr=lr)
    for ep in range(epochs):
        client.train(); dec.train()
        for i, (x, _) in enumerate(ctx['train_loader']):
            if ctx['S']['quick'] and i >= 5:
                break
            x = x.to(dev)
            opt.zero_grad()
            F.mse_loss(dec(client(x)), x).backward()
            opt.step()
        print(f"    [Rake encoder B, autoencoder pretraining, seed {seed}] epoch {ep + 1}/{epochs}", flush=True)
    return client.state_dict()


def rake_encoder_states(ctx, cli_epochs=None, cli_lr=None):
    dev = ctx['device']
    states = [CC.encoder_state(dev)]
    path = rake_encoder_path(RAKE_SEEDS[1])
    if os.path.exists(path):
        states.append(torch.load(path, map_location=dev))
        return states, f"encoder B loaded from {path}"
    ep, lr, src = _freeze_csv_settings()
    if cli_epochs is not None:
        ep = cli_epochs
    if cli_lr is not None:
        lr = cli_lr
    if ctx['S']['quick']:
        ep, lr = 1, lr or 1e-3
    if ep is None or lr is None:
        raise ValueError(f"no pretraining settings found in {src}; pass --rake-pretrain-epochs and "
                         f"--rake-pretrain-lr (use the values of the seed-0 encoder)")
    t0 = time.time()
    st = (_pretrain_public if Config.DATASET == 'CIFAR10' else _pretrain_ae)(ctx, ep, lr, RAKE_SEEDS[1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(st, path)
    states.append(st)
    return states, f"encoder B pretrained with seed {RAKE_SEEDS[1]}, {ep} epochs, lr {lr:g} ({time.time() - t0:.0f}s)"


def build_rake_frozen(client_a, client_b, states, in_ch, seed):
    a = CC.frozen_client(client_a, states[0])
    b = CC.frozen_client(client_b, states[1])
    return RakeClient(a, b, ImageHash(in_ch, 1000 + seed))


def build_rake_trainable(client_a, client_b, in_ch, seed):
    return RakeClient(client_a, client_b, ImageHash(in_ch, 1000 + seed))


def share_copy(module, share):
    m = copy.deepcopy(module)
    with torch.no_grad():
        for t in list(m.parameters()) + [b for b in m.buffers() if b.dtype.is_floating_point]:
            t.data = share.server_view(t.data.reshape(1, -1)).reshape(t.shape).to(t.device, t.dtype)
    return m


class NanSafe(nn.Module):

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z):
        return torch.nan_to_num(self.m(z), nan=0.0, posinf=0.0, neginf=0.0)
