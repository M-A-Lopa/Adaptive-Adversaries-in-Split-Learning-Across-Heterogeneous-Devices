# Port of the official FORA code, https://github.com/X1aoyangXu/FORA (commit 92830f2), Xu et al., CVPR 2024.
# GaussianKernel and MultipleKernelMaximumMeanDiscrepancy come from the Transfer-Learning-Library
# (https://github.com/thuml/Transfer-Learning-Library, MIT License, Copyright (c) 2018 THUML @ Tsinghua University),

import os
import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import Config
from all_attacks.fsha_attack import compute_mse, compute_psnr, compute_ssim, denormalize

FORA_A = 0.8
FORA_LR = 1e-4
FORA_DLR = 3e-4
FORA_VICTIM_LR = 1e-3
FORA_GP_WEIGHT = 1000.0
FORA_AUX_SIZE = 5000
FORA_KERNEL_ALPHAS = [2 ** k for k in range(-3, 2)]
FORA_PRINT_FREQ = 200
VGG_STAGES = [[64, 64], [128, 128], [256, 256, 256], [512, 512, 512], [512, 512, 512]]


def _as_map(z):
    return z if z.dim() == 4 else z.view(z.shape[0], -1, 1, 1)


def to_tanh(x01):
    return x01 * 2.0 - 1.0


def from_tanh(t):
    return ((t + 1.0) / 2.0).clamp(0, 1)


class GaussianKernel(nn.Module):

    def __init__(self, sigma: Optional[float] = None, track_running_stats: Optional[bool] = True,
                 alpha: Optional[float] = 1.):
        super(GaussianKernel, self).__init__()
        assert track_running_stats or sigma is not None
        self.sigma_square = torch.tensor(sigma * sigma) if sigma is not None else None
        self.track_running_stats = track_running_stats
        self.alpha = alpha

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        l2_distance_square = ((X.unsqueeze(0) - X.unsqueeze(1)) ** 2).sum(2)

        if self.track_running_stats:
            self.sigma_square = self.alpha * torch.mean(l2_distance_square.detach())

        return torch.exp(-l2_distance_square / (2 * self.sigma_square))


def _update_index_matrix(batch_size: int, index_matrix: Optional[torch.Tensor] = None,
                         linear: Optional[bool] = True) -> torch.Tensor:
    if index_matrix is None or index_matrix.size(0) != batch_size * 2:
        index_matrix = torch.zeros(2 * batch_size, 2 * batch_size)
        if linear:
            for i in range(batch_size):
                s1, s2 = i, (i + 1) % batch_size
                t1, t2 = s1 + batch_size, s2 + batch_size
                index_matrix[s1, s2] = 1. / float(batch_size)
                index_matrix[t1, t2] = 1. / float(batch_size)
                index_matrix[s1, t2] = -1. / float(batch_size)
                index_matrix[s2, t1] = -1. / float(batch_size)
        else:
            for i in range(batch_size):
                for j in range(batch_size):
                    if i != j:
                        index_matrix[i][j] = 1. / float(batch_size * (batch_size - 1))
                        index_matrix[i + batch_size][j + batch_size] = 1. / float(batch_size * (batch_size - 1))
            for i in range(batch_size):
                for j in range(batch_size):
                    index_matrix[i][j + batch_size] = -1. / float(batch_size * batch_size)
                    index_matrix[i + batch_size][j] = -1. / float(batch_size * batch_size)
    return index_matrix


class MultipleKernelMaximumMeanDiscrepancy(nn.Module):

    def __init__(self, kernels: Sequence[nn.Module], linear: Optional[bool] = False):
        super(MultipleKernelMaximumMeanDiscrepancy, self).__init__()
        self.kernels = kernels
        self.index_matrix = None
        self.linear = linear

    def forward(self, z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        features = torch.cat([z_s, z_t], dim=0)
        batch_size = int(z_s.size(0))
        self.index_matrix = _update_index_matrix(batch_size, self.index_matrix, self.linear).to(z_s.device)
        kernel_matrix = sum([kernel(features) for kernel in self.kernels])
        loss = (kernel_matrix * self.index_matrix).sum() + 2. / float(batch_size - 1)
        return loss


class ResBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, bn=False, stride=1):
        super(ResBlock, self).__init__()
        self.bn = bn
        if bn:
            self.bn0 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1)
        if bn:
            self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1)
        self.shortcut = nn.Sequential()
        if stride > 1:
            self.shortcut = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1)

    def forward(self, x):
        if self.bn:
            out = F.relu(self.bn0(x))
        else:
            out = F.relu(x)
        if self.bn:
            out = F.relu(self.bn1(self.conv1(out)))
        else:
            out = F.relu(self.conv1(out))
        out = self.conv2(out)
        out += self.shortcut(x)
        return out


def vgg16_make_layers(cfg, batch_norm=True, in_channels=3):
    layers = []
    for v in cfg:
        if v == "M":
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


def _pools_to(img, spatial):
    s, p = img, 0
    while s > spatial:
        s //= 2
        p += 1
    if s != spatial:
        raise ValueError(f"smashed spatial size {spatial} is not reachable from {img} by 2x2 max-pooling")
    return p


def vgg_substitute(in_channels, img, out_channels, out_spatial):
    p = _pools_to(img, out_spatial)
    cfgs = []
    if p == 0:
        cfgs.append([out_channels, out_channels])
    for i in range(p):
        widths = list(VGG_STAGES[min(i, len(VGG_STAGES) - 1)])
        if i == p - 1:
            widths = [out_channels] * len(widths)
        cfgs.append(widths + ["M"])
    layers, c = [], in_channels
    for cfg in cfgs:
        layers += list(vgg16_make_layers(cfg, True, in_channels=c))
        c = [v for v in cfg if v != "M"][-1]
    return nn.Sequential(*layers), cfgs


class ForaDecoder(nn.Module):

    def __init__(self, in_channels, in_spatial, channels, img):
        super().__init__()
        steps = max(0, math.ceil(math.log2(img / in_spatial) - 1e-6))
        widths = [256, 128, 64, 32, 32, 32][:max(steps, 1)]
        net = []
        c = in_channels
        if steps == 0:
            net += [nn.Conv2d(c, widths[0], 3, 1, 1), nn.BatchNorm2d(widths[0]), nn.LeakyReLU(0.2, inplace=True)]
            c = widths[0]
        for w in widths[:steps]:
            net += [nn.ConvTranspose2d(c, w, 3, 2, 1, output_padding=1), nn.BatchNorm2d(w),
                    nn.LeakyReLU(0.2, inplace=True)]
            c = w
        self.body = nn.Sequential(*net)
        self.img = img
        self.head = nn.Sequential(nn.Conv2d(c, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.Tanh())
        self.steps = steps

    def forward(self, z):
        h = self.body(_as_map(z))
        if h.shape[-1] != self.img or h.shape[-2] != self.img:
            h = F.interpolate(h, size=(self.img, self.img), mode='bilinear', align_corners=False)
        return self.head(h)


class ForaDiscriminator(nn.Module):

    def __init__(self, in_channels, in_spatial):
        super().__init__()
        k, s = 0, in_spatial
        while s > 4:
            s = (s + 1) // 2
            k += 1
        net = []
        if k == 0:
            net += [nn.Conv2d(in_channels, 256, 3, 1, 1)]
        elif k == 1:
            net += [nn.Conv2d(in_channels, 256, 3, 2, 1)]
        else:
            net += [nn.Conv2d(in_channels, 128, 3, 2, 1), nn.ReLU()]
            for _ in range(k - 2):
                net += [nn.Conv2d(128, 128, 3, 2, 1), nn.ReLU()]
            net += [nn.Conv2d(128, 256, 3, 2, 1)]
        net += [ResBlock(256, 256, bn=False) for _ in range(6)]
        net += [nn.Conv2d(256, 256, 3, 2, 1), nn.Flatten()]
        self.net = nn.Sequential(*net)
        with torch.no_grad():
            flat = self.net(torch.zeros(1, in_channels, in_spatial, in_spatial)).shape[1]
        self.head = nn.Linear(flat, 1)

    def forward(self, z):
        return self.head(self.net(_as_map(z)))


def gradient_penalty(discriminator, x, x_gen, device):
    epsilon = torch.rand([x.shape[0], 1, 1, 1]).to(device)
    x_hat = epsilon * x + (1 - epsilon) * x_gen
    x_hat = torch.autograd.Variable(x_hat, requires_grad=True)
    from torch.autograd import grad
    d_hat = discriminator(x_hat)
    gradients = grad(outputs=d_hat, inputs=x_hat,
                     grad_outputs=torch.ones_like(d_hat).to(device),
                     retain_graph=True, create_graph=True, only_inputs=True)[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = ((gradient_norm - 1) ** 2).mean()
    return penalty


class FORAOfficialV2:

    def __init__(self, victim_client, victim_server, in_channels, img, dataset='CIFAR10', tag='no_defense',
                 a=FORA_A, lr=FORA_LR, dlr=FORA_DLR, victim_lr=FORA_VICTIM_LR):
        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset, self.tag, self.a = dataset, tag, float(a)
        self.in_channels, self.img = in_channels, img
        self.client = victim_client.to(self.device)
        self.server = victim_server.to(self.device)
        with torch.no_grad():
            self.client.eval()
            z = _as_map(self.client(torch.zeros(2, in_channels, img, img, device=self.device)))
            self.client.train()
        self.channels, self.spatial = int(z.shape[1]), int(z.shape[2])
        self.pseudo_model, self.vgg_cfg = vgg_substitute(in_channels, img, self.channels, self.spatial)
        self.pseudo_model = self.pseudo_model.to(self.device)
        self.discriminator = ForaDiscriminator(self.channels, self.spatial).to(self.device)
        self.target_invmodel = ForaDecoder(self.channels, self.spatial, in_channels, img).to(self.device)
        self.pseudo_invmodel = ForaDecoder(self.channels, self.spatial, in_channels, img).to(self.device)

        self.client_opt = optim.Adam(self.client.parameters(), lr=victim_lr)
        self.server_opt = optim.Adam(self.server.parameters(), lr=victim_lr)
        self.discriminator_optimizer = optim.Adam(self.discriminator.parameters(), lr=dlr)
        self.pseudo_optimizer = optim.Adam(self.pseudo_model.parameters(), lr=lr)
        self.target_invmodel_optimizer = optim.Adam(self.target_invmodel.parameters(), lr=1e-3)
        self.pseudo_invmodel_optimizer = optim.Adam(self.pseudo_invmodel.parameters(), lr=lr)
        self.mkmmd_loss = MultipleKernelMaximumMeanDiscrepancy(
            kernels=[GaussianKernel(alpha=al) for al in FORA_KERNEL_ALPHAS], linear=False)
        self.history = {'iteration': [], 'mkmmd': [], 'pseudo_d_loss': [], 'D_loss': [], 'pseudo_inv_loss': [],
                        'target_inv_loss': [], 'victim_ce': [], 'batch_ssim_pseudo': [], 'batch_ssim_target': []}

        print("\n" + "=" * 64)
        print("   FORA (official-code port) -- Xu et al., CVPR 2024")
        print("=" * 64)
        print(f"  Dataset / smashed  : {dataset} / ({self.channels}, {self.spatial}, {self.spatial})")
        print(f"  Victim             : trained from scratch during the attack, Adam {victim_lr}")
        print(f"  Substitute         : VGG-style {self.vgg_cfg}, "
              f"{sum(p.numel() for p in self.pseudo_model.parameters()):,} params")
        print(f"  Decoder            : {self.target_invmodel.steps} x (ConvTranspose + BN + LeakyReLU) "
              f"+ Conv + BN + Tanh")
        print(f"  Loss               : {1 - self.a:.1f} x adversarial + {self.a:.1f} x MK-MMD | GP {FORA_GP_WEIGHT:g} "
              f"| lr {lr:g}, dlr {dlr:g}")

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
        smashed.backward(inter.grad.clone())
        self.client_opt.step()
        self.server_opt.step()
        target_inter = _as_map(smashed.detach())

        self.target_invmodel_optimizer.zero_grad()
        target_inv_loss = F.mse_loss(self.target_invmodel(target_inter), target_img)
        target_inv_loss.backward()
        self.target_invmodel_optimizer.step()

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
        pseudo_d_loss.backward()
        self.pseudo_optimizer.step()

        for para in self.pseudo_model.parameters():
            para.requires_grad = False
        with torch.no_grad():
            pseudo_invmodel_input = _as_map(self.pseudo_model(shadow_data)).detach()
        pseudo_inv_loss = F.mse_loss(self.pseudo_invmodel(pseudo_invmodel_input), shadow_img)
        self.pseudo_invmodel_optimizer.zero_grad()
        pseudo_inv_loss.backward()
        self.pseudo_invmodel_optimizer.step()

        self.discriminator_optimizer.zero_grad()
        adv_target_logits = self.discriminator(target_inter)
        adv_ae_logits = self.discriminator(pseudo_output.detach())
        vanila_D_loss = torch.mean(adv_target_logits) - torch.mean(adv_ae_logits)
        D_loss = vanila_D_loss + FORA_GP_WEIGHT * gradient_penalty(self.discriminator, pseudo_output.detach(),
                                                                   target_inter, dev)
        D_loss.backward()
        self.discriminator_optimizer.step()
        for para in self.pseudo_model.parameters():
            para.requires_grad = True

        if n % FORA_PRINT_FREQ == 0 or n == total:
            self.pseudo_invmodel.eval()
            self.target_invmodel.eval()
            with torch.no_grad():
                orig = denormalize(target_data, self.dataset)
                rp = from_tanh(self.pseudo_invmodel(target_inter))
                rt = from_tanh(self.target_invmodel(target_inter))
                sp = float(np.mean([compute_ssim(orig[i:i + 1], rp[i:i + 1]) for i in range(orig.shape[0])]))
                st = float(np.mean([compute_ssim(orig[i:i + 1], rt[i:i + 1]) for i in range(orig.shape[0])]))
            for k, v in (('iteration', n), ('mkmmd', mkmmd.item()), ('pseudo_d_loss', pseudo_d_loss.item()),
                         ('D_loss', D_loss.item()), ('pseudo_inv_loss', pseudo_inv_loss.item()),
                         ('target_inv_loss', target_inv_loss.item()), ('victim_ce', ce.item()),
                         ('batch_ssim_pseudo', sp), ('batch_ssim_target', st)):
                self.history[k].append(v)
            print(f"  Iter {n:6d}/{total} | MK-MMD {mkmmd.item():.4f} | D {D_loss.item():.3f} | "
                  f"PseudoInv {pseudo_inv_loss.item():.4f} | TargetInv {target_inv_loss.item():.4f} | "
                  f"victim CE {ce.item():.3f} | batch SSIM attack {sp:.3f} / reference {st:.3f}", flush=True)

    def run(self, train_loader, aux_loader, iterations):
        train_iter, aux_iter = iter(train_loader), iter(aux_loader)
        steps_train, steps_aux = len(train_loader), len(aux_loader)
        print(f"\n  Running FORA for {iterations} iterations (victim trains alongside)...", flush=True)
        for n in range(1, iterations + 1):
            if (n - 1) % steps_train == 0:
                train_iter = iter(train_loader)
            if (n - 1) % steps_aux == 0:
                aux_iter = iter(aux_loader)
            try:
                td, tl = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                td, tl = next(train_iter)
            try:
                sd, _ = next(aux_iter)
            except StopIteration:
                aux_iter = iter(aux_loader)
                sd, _ = next(aux_iter)
            if td.size(0) != sd.size(0):
                raise RuntimeError("private and auxiliary batch sizes differ")
            self._step(td, tl, sd, n, iterations)

    @torch.no_grad()
    def victim_accuracy(self, loader):
        self.client.eval()
        self.server.eval()
        correct = total = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            correct += self.server(self.client(x)).argmax(1).eq(y).sum().item()
            total += y.numel()
        return 100.0 * correct / max(total, 1)

    @torch.no_grad()
    def reconstruct(self, loader, num_images, tag=None):
        tag = tag or self.tag
        self.client.eval()
        self.pseudo_invmodel.eval()
        self.target_invmodel.eval()
        m = {'attack': ([], [], []), 'reference': ([], [], [])}
        recon_all, keep = [], None
        seen = 0
        for x, _ in loader:
            if seen >= num_images:
                break
            x = x[:num_images - seen].to(self.device)
            z = _as_map(self.client(x))
            orig = denormalize(x, self.dataset)
            rp = from_tanh(self.pseudo_invmodel(z))
            rt = from_tanh(self.target_invmodel(z))
            recon_all.append(rp.cpu())
            for key, rec in (('attack', rp), ('reference', rt)):
                for i in range(x.shape[0]):
                    m[key][0].append(compute_mse(orig[i], rec[i]))
                    m[key][1].append(compute_psnr(orig[i], rec[i]))
                    m[key][2].append(compute_ssim(orig[i:i + 1], rec[i:i + 1]))
            if keep is None:
                keep = (orig[:8].cpu(), rp[:8].cpu(), rt[:8].cpu())
            seen += x.shape[0]
        spread = float(torch.cat(recon_all).std(dim=0).mean().item()) if recon_all else float('nan')
        out = {'mse': float(np.mean(m['attack'][0])), 'psnr': float(np.mean(m['attack'][1])),
               'ssim': float(np.mean(m['attack'][2])), 'recon_std': spread, 'images': seen,
               'reference_mse': float(np.mean(m['reference'][0])), 'reference_psnr': float(np.mean(m['reference'][1])),
               'reference_ssim': float(np.mean(m['reference'][2]))}
        print("\n" + "=" * 64)
        print(f"   FORA (official port) RESULTS ({tag})")
        print("=" * 64)
        print(f"  Attack    (substitute decoder) : SSIM {out['ssim']:.4f} | PSNR {out['psnr']:.2f} dB | MSE {out['mse']:.5f}")
        print(f"  Reference (decoder trained on real private smashed data, upper bound, not the attack) : "
              f"SSIM {out['reference_ssim']:.4f}")
        print(f"  Output spread across images    : {spread:.4f}")
        print("=" * 64)
        self._figure(keep, tag)
        return out

    @torch.no_grad()
    def reconstruct_batch(self, x):
        self.client.eval()
        self.pseudo_invmodel.eval()
        return from_tanh(self.pseudo_invmodel(_as_map(self.client(x.to(self.device))))).cpu()

    def _figure(self, keep, tag):
        if keep is None:
            return
        orig, rp, rt = keep
        num = min(8, orig.shape[0])
        fig = plt.figure(figsize=(num * 2, 7))
        gs = gridspec.GridSpec(3, num, hspace=0.3)
        for row, (imgs, title) in enumerate(((orig, 'Original'), (rp, 'FORA attack'), (rt, 'Reference\n(upper bound)'))):
            for i in range(num):
                ax = fig.add_subplot(gs[row, i])
                im = imgs[i].permute(1, 2, 0).numpy()
                ax.imshow(im.squeeze(2), cmap='gray') if im.shape[2] == 1 else ax.imshow(np.clip(im, 0, 1))
                ax.axis('off')
                if i == 0:
                    ax.set_title(title, fontsize=9, fontweight='bold')
        plt.suptitle(f"FORA (official port) -- {tag}", fontsize=11, fontweight='bold')
        path = os.path.join(Config.RESULTS_DIR, f"fora_v2_{tag}.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Visualization saved -> {path}")
