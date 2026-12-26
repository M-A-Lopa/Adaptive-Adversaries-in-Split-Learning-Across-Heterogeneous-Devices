import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from config import Config
from util.ae_decoder_metric import WindowedSSIM

PAPER_LR_F = 1e-5
PAPER_LR_PILOT = 1e-5
PAPER_LR_D = 1e-4
PAPER_GP_WEIGHT = 500.0
PAPER_ITERATIONS = 10000
PAPER_CRITIC_STEPS = 1
PILOT_MODE = 'clone'
LOG_EVERY = 500

_SSIM = WindowedSSIM()


def compute_mse(original, reconstructed):
    return torch.mean((original - reconstructed) ** 2).item()


def compute_psnr(original, reconstructed):
    mse = torch.mean((original - reconstructed) ** 2).item()
    if mse == 0:
        return float('inf')
    return float(10 * np.log10(1.0 / mse))


def compute_ssim(original, reconstructed):
    if original.dim() == 3:
        original, reconstructed = original.unsqueeze(0), reconstructed.unsqueeze(0)
    scores = [_SSIM(original[i:i + 1].float(), reconstructed[i:i + 1].float()).item() for i in range(original.shape[0])]
    return float(np.mean(scores))


def denormalize(tensor, dataset='CIFAR10'):
    if dataset == 'CIFAR10':
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1).to(tensor.device)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1).to(tensor.device)
    else:
        mean = torch.tensor([0.1307]).view(1, 1, 1).to(tensor.device)
        std = torch.tensor([0.3081]).view(1, 1, 1).to(tensor.device)
    return torch.clamp(tensor * std + mean, 0.0, 1.0)


def _as_map(z):
    return z if z.dim() == 4 else z.reshape(z.shape[0], -1, 1, 1)


def _shape_of(z):
    z = _as_map(z)
    return z.shape[1], z.shape[2]


class PaperPilot(nn.Module):

    def __init__(self, in_channels, in_spatial, out_channels, out_spatial):
        super().__init__()
        widths = [64, 128, 256, 256, 256]
        layers, c, s, i = [], in_channels, in_spatial, 0
        while s > out_spatial and math.ceil(s / 2) >= out_spatial:
            w = widths[min(i, len(widths) - 1)]
            layers.append(nn.Conv2d(c, w, kernel_size=3, stride=2, padding=1))
            c, s, i = w, math.ceil(s / 2), i + 1
        if s != out_spatial:
            layers.append(nn.AdaptiveAvgPool2d((out_spatial, out_spatial)))
        layers.append(nn.Conv2d(c, out_channels, kernel_size=3, stride=1, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PaperDecoder(nn.Module):

    def __init__(self, in_channels, in_spatial, out_channels, out_spatial):
        super().__init__()
        self.out_spatial = out_spatial
        steps = max(0, math.ceil(math.log2(out_spatial / in_spatial) - 1e-6))
        widths = [256, 128, 64, 64, 64]
        layers, c = [], in_channels
        for i in range(steps):
            w = widths[min(i, len(widths) - 1)]
            layers.append(nn.ConvTranspose2d(c, w, kernel_size=3, stride=2, padding=1, output_padding=1))
            c = w
        self.body = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Conv2d(c, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, z):
        h = self.body(_as_map(z))
        if h.shape[-1] != self.out_spatial or h.shape[-2] != self.out_spatial:
            h = F.interpolate(h, size=(self.out_spatial, self.out_spatial), mode='bilinear', align_corners=False)
        return (torch.tanh(self.head(h)) + 1.0) / 2.0


class _ResBlock(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.c1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class SmashedDataCritic(nn.Module):

    def __init__(self, channels, spatial, width=256, blocks=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, width, kernel_size=3, stride=1, padding=1),
            *[_ResBlock(width) for _ in range(blocks)],
            nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1),
            nn.Flatten()
        )
        with torch.no_grad():
            flat_dim = self.net(torch.zeros(1, channels, spatial, spatial)).shape[1]
        self.head = nn.Linear(flat_dim, 1)

    def forward(self, smashed):
        return self.head(self.net(_as_map(smashed)))


def gradient_penalty(critic, real, fake, device):
    real, fake = _as_map(real), _as_map(fake)
    batch_size = real.shape[0]
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolates)
    gradients = torch.autograd.grad(outputs=scores, inputs=interpolates, grad_outputs=torch.ones_like(scores),
                                    create_graph=True, retain_graph=True, only_inputs=True)[0]
    gradients = gradients.reshape(batch_size, -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def _cycle(loader):
    while True:
        for batch in loader:
            yield batch


class FSHAAttack:

    def __init__(self, client_model, in_channels=3, dataset='CIFAR10', pilot_builder=None, critic_iters=PAPER_CRITIC_STEPS,
                 gp_lambda=PAPER_GP_WEIGHT, view_fn=None, tag='no_defense'):
        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset = dataset
        self.in_channels = in_channels
        self.requested_critic_iters = critic_iters
        self.critic_iters = PAPER_CRITIC_STEPS
        self.gp_lambda = PAPER_GP_WEIGHT
        self.view_fn = view_fn if view_fn is not None else (lambda z: z)
        self.tag = tag

        self.client_model = client_model.to(self.device)
        self.img_size = 28 if dataset == 'MNIST' else 32
        channels, spatial = _shape_of(self._infer_smashed_shape(self.img_size))

        if PILOT_MODE == 'clone' and pilot_builder is not None:
            self.pilot = pilot_builder().to(self.device)
        else:
            self.pilot = PaperPilot(in_channels, self.img_size, channels, spatial).to(self.device)
        self.decoder = PaperDecoder(channels, spatial, in_channels, self.img_size).to(self.device)
        self.critic = SmashedDataCritic(channels, spatial).to(self.device)

        self.client_optimizer = optim.Adam(self.client_model.parameters(), lr=PAPER_LR_F)
        self.pilot_optimizer = optim.Adam(list(self.pilot.parameters()) + list(self.decoder.parameters()), lr=PAPER_LR_PILOT)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=PAPER_LR_D)

        self.mse = nn.MSELoss()
        self.history = {'iteration': [], 'critic_loss': [], 'hijack_loss': [], 'recon_loss': [], 'private_recon_mse': []}

        os.makedirs(Config.RESULTS_DIR, exist_ok=True)

        print("\n" + "=" * 60)
        print("   FSHA (WGAN-GP) -- FEATURE-SPACE HIJACKING ATTACK")
        print("=" * 60)
        print("  Reference      : Pasquini et al., CCS 2021 (official SplitNN_FSHA settings)")
        print(f"  Dataset        : {dataset}")
        print(f"  Smashed shape  : ({channels}, {spatial}, {spatial})")
        print(f"  Pilot          : {'clone of client' if PILOT_MODE == 'clone' and pilot_builder is not None else 'paper pilot'} "
              f"({sum(p.numel() for p in self.pilot.parameters()):,} params)")
        print(f"  Decoder params : {sum(p.numel() for p in self.decoder.parameters()):,}")
        print(f"  Critic params  : {sum(p.numel() for p in self.critic.parameters()):,}")
        print(f"  lr f / pilot / D : {PAPER_LR_F:g} / {PAPER_LR_PILOT:g} / {PAPER_LR_D:g} | GP weight {self.gp_lambda:g}")
        if critic_iters != PAPER_CRITIC_STEPS:
            print(f"  Critic steps   : {PAPER_CRITIC_STEPS} per iteration as in the paper (requested {critic_iters} ignored)")

    def _infer_smashed_shape(self, img_size):
        was = self.client_model.training
        self.client_model.eval()
        with torch.no_grad():
            dummy = torch.zeros(2, self.in_channels, img_size, img_size, device=self.device)
            out = self.client_model(dummy)
        self.client_model.train(was)
        return out

    def _observed(self, smashed):
        return smashed + (self.view_fn(smashed) - smashed).detach()

    def _budget(self, private_loader, epochs, iterations):
        if iterations is not None:
            return int(iterations), 'iterations argument'
        configured = getattr(Config, 'FSHA_ITERATIONS', PAPER_ITERATIONS)
        if configured is None:
            return int(epochs * len(private_loader)), f'{epochs} epoch(s)'
        return int(configured), 'Config.FSHA_ITERATIONS' if hasattr(Config, 'FSHA_ITERATIONS') else 'paper default'

    def step(self, z_private, x_public):
        z_public = _as_map(self.pilot(x_public))
        recon_loss = self.mse(self.decoder(z_public), denormalize(x_public, self.dataset))
        self.pilot_optimizer.zero_grad()
        recon_loss.backward()
        self.pilot_optimizer.step()

        real = z_public.detach()
        fake = _as_map(z_private).detach()
        n = min(real.shape[0], fake.shape[0])
        for _ in range(self.critic_iters):
            self.critic_optimizer.zero_grad()
            critic_loss = (self.critic(fake[:n]).mean() - self.critic(real[:n]).mean()
                           + self.gp_lambda * gradient_penalty(self.critic, real[:n], fake[:n], self.device))
            critic_loss.backward()
            self.critic_optimizer.step()

        hijack_loss = -self.critic(_as_map(z_private)).mean()
        return hijack_loss, recon_loss.detach(), critic_loss.detach()

    def hijack(self, private_loader, public_loader, epochs=5, iterations=None):
        total, source = self._budget(private_loader, epochs, iterations)
        print(f"\n  Running FSHA ({self.tag}) for {total} iterations [{source}]...")

        self.client_model.train()
        self.pilot.train()
        self.decoder.train()
        self.critic.train()

        priv_iter, pub_iter = _cycle(private_loader), _cycle(public_loader)
        run_c = run_h = run_r = 0.0
        count = 0

        progress = tqdm(range(total), desc="  FSHA", leave=False)
        for it in progress:
            x_priv = next(priv_iter)[0].to(self.device)
            x_pub = next(pub_iter)[0].to(self.device)

            z_priv = self._observed(self.client_model(x_priv))
            hijack_loss, recon_loss, critic_loss = self.step(z_priv, x_pub)
            self.client_optimizer.zero_grad()
            hijack_loss.backward()
            self.client_optimizer.step()

            run_c += critic_loss.item()
            run_h += hijack_loss.item()
            run_r += recon_loss.item()
            count += 1

            if (it + 1) % LOG_EVERY == 0 or it + 1 == total:
                with torch.no_grad():
                    rec = self.decoder(self.view_fn(self.client_model(x_priv))).clamp(0, 1)
                    val = self.mse(rec, denormalize(x_priv, self.dataset)).item()
                self.history['iteration'].append(it + 1)
                self.history['critic_loss'].append(run_c / count)
                self.history['hijack_loss'].append(run_h / count)
                self.history['recon_loss'].append(run_r / count)
                self.history['private_recon_mse'].append(val)
                print(f"  Iter {it + 1:6d}/{total} | Critic: {run_c / count:.4f} | Hijack: {run_h / count:.4f} | "
                      f"Pilot-Recon: {run_r / count:.4f} | Private-Recon MSE: {val:.4f}")
                run_c = run_h = run_r = 0.0
                count = 0
            progress.set_postfix({'Hijack': f'{hijack_loss.item():.3f}', 'Recon': f'{recon_loss.item():.3f}'})

        print("\n  Hijacking complete.")

    def reconstruct(self, test_loader, num_images=32, tag=None):
        tag = self.tag if tag is None else tag
        self.client_model.eval()
        self.decoder.eval()

        all_psnr, all_ssim, all_mse = [], [], []
        originals_store, reconstructed_store = [], []
        n_seen = 0

        with torch.no_grad():
            for images, _ in test_loader:
                if n_seen >= num_images:
                    break
                images = images[:num_images - n_seen].to(self.device)
                reconstructed = self.decoder(self.view_fn(self.client_model(images))).clamp(0, 1)
                originals_dn = denormalize(images, self.dataset)

                for i in range(images.shape[0]):
                    orig, rec = originals_dn[i], reconstructed[i]
                    all_psnr.append(compute_psnr(orig, rec))
                    all_ssim.append(compute_ssim(orig.unsqueeze(0), rec.unsqueeze(0)))
                    all_mse.append(compute_mse(orig, rec))

                if n_seen == 0:
                    originals_store = originals_dn[:8].cpu()
                    reconstructed_store = reconstructed[:8].cpu()
                n_seen += images.shape[0]

        summary = {'mse': float(np.mean(all_mse)), 'psnr': float(np.mean(all_psnr)), 'ssim': float(np.mean(all_ssim))}

        print("\n" + "=" * 60)
        print(f"   FSHA RECONSTRUCTION RESULTS ({tag})")
        print("=" * 60)
        print(f"  MSE  : {summary['mse']:.5f}")
        print(f"  PSNR : {summary['psnr']:.2f} dB")
        print(f"  SSIM : {summary['ssim']:.4f}")
        print("=" * 60)

        self._save_visualization(originals_store, reconstructed_store, tag=tag)
        return summary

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
                ax2.set_title('Reconstructed\n(FSHA)', fontsize=10, fontweight='bold')

        plt.suptitle(f'FSHA -- {tag.replace("_", " ").title()}\n{self.dataset} | Cut Layer {Config.CUT_LAYER}',
                     fontsize=12, fontweight='bold')
        save_path = f"{Config.RESULTS_DIR}/fsha_{tag}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Visualization saved -> {save_path}")