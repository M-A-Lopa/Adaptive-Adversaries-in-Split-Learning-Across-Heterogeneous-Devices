import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from config import Config
from all_attacks.ae_decoder_attack import InversionDecoder, _as_map
from all_attacks.fsha_attack import SmashedDataCritic, gradient_penalty, compute_mse, compute_psnr, compute_ssim, denormalize

FORA_ITERATIONS = 10000
FORA_LR_PSEUDO = 1e-4
FORA_LR_D = 3e-4
FORA_LR_INV = 1e-4
FORA_COLLAPSE_STD = 1e-2
FORA_MMD_WEIGHT = 0.8
FORA_GP_WEIGHT = 1000.0
LOG_EVERY = 200
KERNEL_ALPHAS = [2.0 ** k for k in range(-3, 2)]


def _gaussian_kernel(features, alpha):
    d2 = ((features.unsqueeze(0) - features.unsqueeze(1)) ** 2).sum(2)
    sigma2 = alpha * d2.detach().mean()
    return torch.exp(-d2 / (2 * sigma2 + 1e-8))


def mk_mmd(source, target):
    batch = source.shape[0]
    n = min(batch, target.shape[0])
    feats = torch.cat([source[:n], target[:n]], dim=0)
    kernel = sum(_gaussian_kernel(feats, a) for a in KERNEL_ALPHAS)
    s = slice(0, n)
    t = slice(n, 2 * n)
    xx = kernel[s, s].mean()
    yy = kernel[t, t].mean()
    xy = kernel[s, t].mean()
    return xx + yy - 2 * xy


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


class FORAAttack:

    def __init__(self, victim_client, substitute_builder, in_channels=3, dataset='CIFAR10', tag='no_defense'):
        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset = dataset
        self.in_channels = in_channels
        self.tag = tag

        self.victim_client = victim_client.to(self.device)
        for p in self.victim_client.parameters():
            p.requires_grad = False
        self.victim_client.eval()

        self.img_size = 28 if dataset == 'MNIST' else 32
        channels, spatial = self._infer_shape()

        self.substitute = substitute_builder().to(self.device)
        self.decoder = nn.Sequential(nn.BatchNorm2d(channels, affine=False),
                                     InversionDecoder(channels, spatial, in_channels, self.img_size)).to(self.device)
        self.critic = SmashedDataCritic(channels, spatial).to(self.device)

        self.sub_opt = optim.Adam(self.substitute.parameters(), lr=FORA_LR_PSEUDO)
        self.dec_opt = optim.Adam(self.decoder.parameters(), lr=FORA_LR_INV)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=FORA_LR_D)

        self.history = {'iteration': [], 'mmd': [], 'critic_loss': [], 'inv_loss': [], 'victim_recon_mse': []}
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)

        print("\n" + "=" * 60)
        print("   FORA -- FEATURE-ORIENTED RECONSTRUCTION ATTACK")
        print("=" * 60)
        print("  Reference      : Xu et al., CVPR 2024 (semi-honest server, official code)")
        print(f"  Dataset        : {dataset}")
        print(f"  Smashed shape  : ({channels}, {spatial}, {spatial})")
        print(f"  Substitute     : {sum(p.numel() for p in self.substitute.parameters()):,} params")
        print(f"  Decoder params : {sum(p.numel() for p in self.decoder.parameters()):,}")
        print(f"  MMD weight     : {FORA_MMD_WEIGHT} | GP weight {FORA_GP_WEIGHT}")

    def _infer_shape(self):
        with torch.no_grad():
            dummy = torch.zeros(2, self.in_channels, self.img_size, self.img_size, device=self.device)
            out = _as_map(self.victim_client(dummy))
        return out.shape[1], out.shape[2]

    def _victim(self, x):
        with torch.no_grad():
            return _as_map(self.victim_client(x))

    def run(self, private_loader, public_loader, iterations=None):
        total = int(iterations if iterations is not None else getattr(Config, 'FORA_ITERATIONS', FORA_ITERATIONS))
        print(f"\n  Running FORA ({self.tag}) for {total} iterations...")

        priv_iter, pub_iter = _cycle(private_loader), _cycle(public_loader)
        run_mmd = run_c = run_inv = 0.0
        count = 0

        self.substitute.train()
        self.decoder.train()
        self.critic.train()

        progress = tqdm(range(total), desc="  FORA", leave=False)
        for it in progress:
            x_priv = next(priv_iter)[0].to(self.device)
            x_pub = next(pub_iter)[0].to(self.device)
            victim_feat = self._victim(x_priv)

            sub_feat = _as_map(self.substitute(x_pub))
            n = min(sub_feat.shape[0], victim_feat.shape[0])
            mmd = mk_mmd(sub_feat[:n].flatten(1), victim_feat[:n].flatten(1))
            adv = torch.mean(self.critic(sub_feat))
            sub_loss = (1 - FORA_MMD_WEIGHT) * adv + FORA_MMD_WEIGHT * mmd
            self.sub_opt.zero_grad()
            sub_loss.backward()
            self.sub_opt.step()

            with torch.no_grad():
                sub_feat_d = _as_map(self.substitute(x_pub))
            inv_out = self.decoder(sub_feat_d)
            inv_loss = F.mse_loss(inv_out, torch.clamp(denormalize(x_pub, self.dataset), 0, 1))
            self.dec_opt.zero_grad()
            inv_loss.backward()
            self.dec_opt.step()

            real = victim_feat.detach()
            fake = sub_feat_d.detach()
            n = min(real.shape[0], fake.shape[0])
            gp = gradient_penalty(self.critic, real[:n], fake[:n], self.device)
            critic_loss = torch.mean(self.critic(real[:n])) - torch.mean(self.critic(fake[:n])) + FORA_GP_WEIGHT * gp
            self.critic_opt.zero_grad()
            critic_loss.backward()
            self.critic_opt.step()

            run_mmd += float(mmd.item())
            run_c += float(critic_loss.item())
            run_inv += float(inv_loss.item())
            count += 1

            if (it + 1) % LOG_EVERY == 0 or it + 1 == total:
                self.decoder.eval()
                with torch.no_grad():
                    rec = self.decoder(victim_feat).clamp(0, 1)
                    vmse = F.mse_loss(rec, torch.clamp(denormalize(x_priv, self.dataset), 0, 1)).item()
                self.decoder.train()
                self.history['iteration'].append(it + 1)
                self.history['mmd'].append(run_mmd / count)
                self.history['critic_loss'].append(run_c / count)
                self.history['inv_loss'].append(run_inv / count)
                self.history['victim_recon_mse'].append(vmse)
                print(f"  Iter {it + 1:6d}/{total} | MMD: {run_mmd / count:.4f} | Critic: {run_c / count:.4f} | "
                      f"Inv: {run_inv / count:.4f} | Victim-Recon MSE: {vmse:.4f}")
                run_mmd = run_c = run_inv = 0.0
                count = 0
            progress.set_postfix({'MMD': f'{mmd.item():.3f}', 'Inv': f'{inv_loss.item():.3f}'})

        print("\n  FORA reconstruction network ready.")

    def reconstruct(self, test_loader, num_images=32, tag=None):
        tag = self.tag if tag is None else tag
        self.decoder.eval()
        all_psnr, all_ssim, all_mse = [], [], []
        originals_store, reconstructed_store, recon_all = [], [], []
        n_seen = 0
        with torch.no_grad():
            for images, _ in test_loader:
                if n_seen >= num_images:
                    break
                images = images[:num_images - n_seen].to(self.device)
                rec = self.decoder(self._victim(images)).clamp(0, 1)
                recon_all.append(rec.cpu())
                orig = denormalize(images, self.dataset)
                for i in range(images.shape[0]):
                    all_psnr.append(compute_psnr(orig[i], rec[i]))
                    all_ssim.append(compute_ssim(orig[i:i + 1], rec[i:i + 1]))
                    all_mse.append(compute_mse(orig[i], rec[i]))
                if n_seen == 0:
                    originals_store = orig[:8].cpu()
                    reconstructed_store = rec[:8].cpu()
                n_seen += images.shape[0]
        recon_std = float(torch.cat(recon_all, dim=0).std(dim=0).mean().item()) if recon_all else float('nan')
        summary = {'mse': float(np.mean(all_mse)), 'psnr': float(np.mean(all_psnr)), 'ssim': float(np.mean(all_ssim)),
                   'recon_std': recon_std}
        print("\n" + "=" * 60)
        print(f"   FORA RECONSTRUCTION RESULTS ({tag})")
        print("=" * 60)
        print(f"  MSE  : {summary['mse']:.5f}")
        print(f"  PSNR : {summary['psnr']:.2f} dB")
        print(f"  SSIM : {summary['ssim']:.4f}")
        print(f"  Output spread across images : {recon_std:.4f}")
        if recon_std < FORA_COLLAPSE_STD:
            print("  WARNING: FORA decoder output is nearly identical for every image (collapse)")
        print("=" * 60)
        self._save_visualization(originals_store, reconstructed_store, tag=tag)
        return summary

    def reconstruct_batch(self, x):
        self.decoder.eval()
        with torch.no_grad():
            return self.decoder(self._victim(x.to(self.device))).clamp(0, 1).cpu()

    def _save_visualization(self, originals, reconstructed, tag='result'):
        num = min(8, len(originals))
        if num == 0:
            return
        fig = plt.figure(figsize=(num * 2, 5))
        gs = gridspec.GridSpec(2, num, hspace=0.3)
        for i in range(num):
            ax1 = fig.add_subplot(gs[0, i])
            img = originals[i].permute(1, 2, 0).numpy()
            ax1.imshow(img.squeeze(2), cmap='gray') if img.shape[2] == 1 else ax1.imshow(np.clip(img, 0, 1))
            ax1.axis('off')
            if i == 0:
                ax1.set_title('Original', fontsize=10, fontweight='bold')
            ax2 = fig.add_subplot(gs[1, i])
            rec = reconstructed[i].permute(1, 2, 0).numpy()
            ax2.imshow(rec.squeeze(2), cmap='gray') if rec.shape[2] == 1 else ax2.imshow(np.clip(rec, 0, 1))
            ax2.axis('off')
            if i == 0:
                ax2.set_title('Reconstructed\n(FORA)', fontsize=10, fontweight='bold')
        plt.suptitle(f'FORA -- {tag.replace("_", " ").title()}\n{self.dataset} | Cut Layer {Config.CUT_LAYER}',
                     fontsize=12, fontweight='bold')
        save_path = f"{Config.RESULTS_DIR}/fora_{tag}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Visualization saved -> {save_path}")