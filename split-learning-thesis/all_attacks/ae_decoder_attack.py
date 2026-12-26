import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import TensorDataset, DataLoader

from util.ae_decoder_metric import WindowedSSIM, denormalize
from config import Config

AE_LR = 1e-3
AE_WEIGHT_DECAY = 1e-5
AE_WIDTH = 128
AE_COLLAPSE_STD = 1e-2
AE_BATCHNORM = False
LAST_HISTORY = {'epoch': [], 'val_mse': []}


def _kaiming_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity='leaky_relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def _as_map(z):
    return z if z.dim() == 4 else z.reshape(z.shape[0], -1, 1, 1)


def _norm(c):
    return nn.BatchNorm2d(c) if AE_BATCHNORM else nn.Identity()


class _Standardize(nn.Module):

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    def forward(self, z):
        return (_as_map(z) - self.mean) / self.std


class _UpBlock(nn.Module):

    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.ConvTranspose2d(cin, cout, kernel_size=4, stride=2, padding=1),
            _norm(cout),
            nn.LeakyReLU(0.2),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1),
            _norm(cout),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        return self.body(x)


class InversionDecoder(nn.Module):

    def __init__(self, in_channels, in_spatial, out_channels, out_spatial, width=AE_WIDTH):
        super().__init__()
        self.out_spatial = out_spatial
        steps = max(0, math.ceil(math.log2(out_spatial / in_spatial) - 1e-6))
        layers = [nn.Conv2d(in_channels, width, kernel_size=3, padding=1), _norm(width), nn.LeakyReLU(0.2)]
        c = width
        for _ in range(steps):
            nxt = max(c // 2, 32)
            layers.append(_UpBlock(c, nxt))
            c = nxt
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(c, out_channels, kernel_size=3, padding=1)
        self.apply(_kaiming_init)

    def forward(self, z):
        h = self.body(_as_map(z))
        if h.shape[-1] != self.out_spatial or h.shape[-2] != self.out_spatial:
            h = F.interpolate(h, size=(self.out_spatial, self.out_spatial), mode='bilinear', align_corners=False)
        return torch.sigmoid(self.head(h))


def _build_ae_for_shape(smashed_shape, original_channels, original_spatial, mean, std):
    channels = smashed_shape[1] if len(smashed_shape) == 4 else int(np.prod(smashed_shape[1:]))
    spatial = smashed_shape[2] if len(smashed_shape) == 4 else 1
    return nn.Sequential(_Standardize(mean, std), InversionDecoder(channels, spatial, original_channels, original_spatial))


def _detect_smashed_shape(client_model, data_loader, preprocess_fn, device):

    client_model.eval()
    for inputs, _ in data_loader:
        inputs = inputs[:4].to(device)
        if preprocess_fn is not None:
            with torch.no_grad():
                inputs = preprocess_fn(inputs)
        with torch.no_grad():
            smashed = client_model(inputs)
        return smashed.shape
    raise ValueError("Empty data loader — cannot detect smashed shape.")


def _collect_pairs(client_model, loader, preprocess_fn, device, dataset, max_batches):
    imgs, smashed_all = [], []
    with torch.no_grad():
        for batch_idx, (inputs, _) in enumerate(loader):
            if batch_idx >= max_batches:
                break
            inputs = inputs.to(device)
            processed = preprocess_fn(inputs) if preprocess_fn is not None else inputs
            smashed = client_model(processed)
            imgs.append(denormalize(inputs, dataset).cpu())
            smashed_all.append(_as_map(smashed).float().cpu())
    return torch.cat(imgs, dim=0), torch.cat(smashed_all, dim=0)


def _channel_stats(smashed):
    mean = smashed.mean(dim=(0, 2, 3), keepdim=True)
    std = smashed.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    return mean[0:1], std[0:1]


def run_ae_decoder_attack(client_model, train_loader, test_loader, device, dataset, preprocess_fn=None, ae_epochs=50, ae_batch_size=32, collect_train_batches=250, collect_test_batches=32, label='AE Decoder'):

    print("\n" + "=" * 60)
    print(f"  AE DECODER ATTACK — {label}")
    print("=" * 60)
    print(f"  Training fresh decoder for {ae_epochs} epochs")
    print(f"  Dataset : {dataset}")

    client_model.eval()

    original_channels = 1 if dataset == 'MNIST' else 3
    original_spatial = 28 if dataset == 'MNIST' else 32

    smashed_shape = _detect_smashed_shape(client_model, train_loader, preprocess_fn, device)
    print(f"  Smashed data shape : {list(smashed_shape)}")

    all_imgs, all_smashed = _collect_pairs(client_model, train_loader, preprocess_fn, device, dataset, collect_train_batches)
    print(f"  Collected {len(all_imgs)} training pairs")

    n_train = int(0.9 * len(all_imgs))
    mean, std = _channel_stats(all_smashed[:n_train])
    ae_train = DataLoader(TensorDataset(all_imgs[:n_train], all_smashed[:n_train]), batch_size=ae_batch_size, shuffle=True, drop_last=True)
    ae_val = DataLoader(TensorDataset(all_imgs[n_train:], all_smashed[n_train:]), batch_size=ae_batch_size, shuffle=False)

    attack_ae = _build_ae_for_shape(all_smashed.shape, original_channels, original_spatial, mean, std).to(device)
    ae_optimizer = torch.optim.Adam(attack_ae.parameters(), lr=AE_LR, weight_decay=AE_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(ae_optimizer, T_max=max(ae_epochs, 1))
    mse_criterion = nn.MSELoss()
    ssim_criterion = WindowedSSIM().to(device)

    print(f"  AE decoder params  : {sum(p.numel() for p in attack_ae.parameters()):,}")

    best_val_mse = float('inf')
    best_ae_state = None
    LAST_HISTORY['epoch'] = []
    LAST_HISTORY['val_mse'] = []

    for epoch in range(ae_epochs):
        attack_ae.train()
        for imgs, smashed in ae_train:
            imgs = imgs.to(device)
            smashed = smashed.to(device)
            ae_optimizer.zero_grad()
            loss = mse_criterion(attack_ae(smashed), imgs)
            loss.backward()
            ae_optimizer.step()
        scheduler.step()

        attack_ae.eval()
        val_sum, val_n = 0.0, 0
        with torch.no_grad():
            for imgs, smashed in ae_val:
                imgs = imgs.to(device)
                recon = attack_ae(smashed.to(device))
                val_sum += F.mse_loss(recon, imgs, reduction='sum').item()
                val_n += imgs.numel()
        val_mse = val_sum / max(val_n, 1)
        LAST_HISTORY['epoch'].append(epoch + 1)
        LAST_HISTORY['val_mse'].append(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_ae_state = {k: v.clone() for k, v in attack_ae.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{ae_epochs} | Val MSE: {val_mse:.5f}")

    if best_ae_state is not None:
        attack_ae.load_state_dict(best_ae_state)
    attack_ae.eval()

    print(f"  Training complete. Best Val MSE: {best_val_mse:.5f}")

    test_imgs, test_smashed = _collect_pairs(client_model, test_loader, preprocess_fn, device, dataset, collect_test_batches)
    test_dset = DataLoader(TensorDataset(test_imgs, test_smashed), batch_size=ae_batch_size, shuffle=False)

    mean_image = all_imgs[:n_train].mean(dim=0, keepdim=True).to(device)

    all_mse, all_ssim, all_psnr = [], [], []
    floor_ssim, floor_psnr = [], []
    recon_all = []
    originals_vis, reconstructed_vis = [], []
    first_batch_saved = False

    with torch.no_grad():
        for imgs, smashed in test_dset:
            imgs = imgs.to(device)
            recon = attack_ae(smashed.to(device))
            recon_all.append(recon.cpu())

            if not first_batch_saved:
                originals_vis = imgs[:8].cpu()
                reconstructed_vis = recon[:8].cpu()
                first_batch_saved = True

            for i in range(imgs.shape[0]):
                mse_val = torch.mean((imgs[i] - recon[i]) ** 2).item()
                all_mse.append(mse_val)
                all_psnr.append(10 * np.log10(1.0 / (mse_val + 1e-10)))
                all_ssim.append(ssim_criterion(imgs[i].unsqueeze(0), recon[i].unsqueeze(0)).item())
                floor_mse = torch.mean((imgs[i] - mean_image[0]) ** 2).item()
                floor_psnr.append(10 * np.log10(1.0 / (floor_mse + 1e-10)))
                floor_ssim.append(ssim_criterion(imgs[i].unsqueeze(0), mean_image).item())

    recon_std = float(torch.cat(recon_all, dim=0).std(dim=0).mean().item())

    summary = {'mean_mse': float(np.mean(all_mse)), 'mean_ssim': float(np.mean(all_ssim)), 'mean_psnr': float(np.mean(all_psnr)),
               'floor_ssim': float(np.mean(floor_ssim)), 'floor_psnr': float(np.mean(floor_psnr)), 'recon_std': recon_std}

    print("\n" + "=" * 60)
    print(f"  {label} RESULTS")
    print("=" * 60)
    print(f"  MSE  : {summary['mean_mse']:.5f}")
    print(f"  PSNR : {summary['mean_psnr']:.2f} dB   (mean-image floor {summary['floor_psnr']:.2f} dB)")
    print(f"  SSIM : {summary['mean_ssim']:.4f}   (mean-image floor {summary['floor_ssim']:.4f})")
    print(f"  Output spread across images : {recon_std:.4f}")
    if recon_std < AE_COLLAPSE_STD:
        print("  Warning : decoder output is nearly identical for every image (no information recovered)")
    print("=" * 60)

    return summary, originals_vis, reconstructed_vis


def save_ae_attack_visualization(originals, reconstructed, baseline_summary, defense_summary, defense_name, dataset, results_dir):

    num = min(8, len(originals))
    fig = plt.figure(figsize=(num * 2, 5))
    gs = gridspec.GridSpec(2, num, hspace=0.35)

    for i in range(num):
        ax1 = fig.add_subplot(gs[0, i])
        img = originals[i].permute(1, 2, 0).numpy()
        if img.shape[2] == 1:
            ax1.imshow(img.squeeze(2), cmap='gray')
        else:
            ax1.imshow(np.clip(img, 0, 1))
        ax1.axis('off')
        if i == 0:
            ax1.set_title('Original', fontsize=10, fontweight='bold')

        ax2 = fig.add_subplot(gs[1, i])
        rec = reconstructed[i].permute(1, 2, 0).numpy()
        if rec.shape[2] == 1:
            ax2.imshow(rec.squeeze(2), cmap='gray')
        else:
            ax2.imshow(np.clip(rec, 0, 1))
        ax2.axis('off')
        if i == 0:
            ax2.set_title('Reconstructed\n(AE Decoder)', fontsize=10, fontweight='bold')

    plt.suptitle(
        f'AE Decoder Attack vs {defense_name} — {dataset}\n'
        f'Baseline: PSNR={baseline_summary["mean_psnr"]:.2f}dB '
        f'SSIM={baseline_summary["mean_ssim"]:.4f} | '
        f'{defense_name}: PSNR={defense_summary["mean_psnr"]:.2f}dB '
        f'SSIM={defense_summary["mean_ssim"]:.4f}',
        fontsize=10, fontweight='bold')

    tag = defense_name.lower().replace(' ', '_')
    path = f"{results_dir}/ae_decoder_{tag}_{dataset}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Visualization saved → {path}")