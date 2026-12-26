# Port of the official FSHA code of "Unleashing the Tiger: Inference Attacks on Split Learning"
# (Pasquini, Ateniese, Bernaschi, CCS 2021): https://github.com/pasquini-dario/SplitNN_FSHA (commit bd895c5),
# FSHA.py (FSHA.train_step, FSHA.gradient_penalty), architectures.py (pilot, decoder, discriminator, ResBlock),
# FSHA.ipynb (hyper-parameters).
#
# MIT License
#
# Copyright (c) 2020 pasquini-dario
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Changes: ported from TensorFlow to PyTorch. Unchanged: WGAN losses, gradient penalty measured per channel over
# height and width (axis [1, 2] in the official channels-last code), all three networks updated from losses computed
# at the same starting point in each iteration, linear pilot and decoder, discriminator, Adam learning rates
# 1e-5 / 1e-5 / 1e-4, penalty weight 500, batch 64, 10,000 iterations. Adapted to this testbed: the victim is the
# testbed's KAGN / PyramidCNN client with its own input normalisation and 28x28 MNIST (official: [-1, 1] and
# 32x32 RGB); the pilot and decoder are sized to the victim's smashed-data shape, as the official setups pair each
# pilot level with the matching client level; reconstructions are compared in [0, 1]; a 1e-12 inside the
# penalty's square root avoids a NaN gradient at zero.

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from config import Config
from all_attacks.fsha_attack import compute_mse, compute_psnr, compute_ssim, denormalize

OFFICIAL_LR_CLIENT = 1e-5
OFFICIAL_LR_PILOT = 1e-5
OFFICIAL_LR_DISCRIMINATOR = 1e-4
OFFICIAL_GP_WEIGHT = 500.0
OFFICIAL_ITERATIONS = 10000
OFFICIAL_LOG_FREQUENCY = 500
PILOT_WIDTHS = [64, 128, 256]
DECODER_WIDTHS = [256, 128]


def as_feature_map(smashed):
    return smashed if smashed.dim() == 4 else smashed.reshape(smashed.shape[0], -1, 1, 1)


def downsampling_steps(image_size, smashed_spatial):
    steps, spatial = 0, image_size
    while spatial > smashed_spatial and math.ceil(spatial / 2) >= smashed_spatial:
        spatial = math.ceil(spatial / 2)
        steps += 1
    return max(steps, 1)


class OfficialPilot(nn.Module):

    def __init__(self, in_channels, image_size, smashed_channels, smashed_spatial):
        super().__init__()
        steps = downsampling_steps(image_size, smashed_spatial)
        layers, channels = [], in_channels
        for step in range(steps):
            width = PILOT_WIDTHS[min(step, len(PILOT_WIDTHS) - 1)]
            layers.append(nn.Conv2d(channels, width, kernel_size=3, stride=2, padding=1))
            channels = width
        layers.append(nn.Conv2d(channels, smashed_channels, kernel_size=3, stride=1, padding=1))
        self.layers = nn.Sequential(*layers)
        self.smashed_spatial = smashed_spatial

    def forward(self, images):
        features = self.layers(images)
        if features.shape[-1] != self.smashed_spatial:
            features = F.adaptive_avg_pool2d(features, (self.smashed_spatial, self.smashed_spatial))
        return features


class OfficialDecoder(nn.Module):

    def __init__(self, smashed_channels, smashed_spatial, image_channels, image_size):
        super().__init__()
        steps = downsampling_steps(image_size, smashed_spatial)
        self.image_size = image_size
        layers, channels = [], smashed_channels
        if steps <= 2:
            for step in range(steps):
                width = DECODER_WIDTHS[min(step, len(DECODER_WIDTHS) - 1)]
                layers.append(nn.ConvTranspose2d(channels, width, 3, stride=2, padding=1, output_padding=1))
                channels = width
            layers.append(nn.Conv2d(channels, image_channels, 3, stride=1, padding=1))
        else:
            for step in range(steps - 1):
                width = DECODER_WIDTHS[min(step, len(DECODER_WIDTHS) - 1)]
                layers.append(nn.ConvTranspose2d(channels, width, 3, stride=2, padding=1, output_padding=1))
                channels = width
            layers.append(nn.ConvTranspose2d(channels, image_channels, 3, stride=2, padding=1, output_padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, smashed):
        output = self.layers(as_feature_map(smashed))
        if output.shape[-1] != self.image_size:
            output = F.interpolate(output, size=(self.image_size, self.image_size), mode='bilinear',
                                   align_corners=False)
        return (torch.tanh(output) + 1.0) / 2.0


class OfficialResBlock(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.first_conv = nn.Conv2d(width, width, kernel_size=3, padding=1)
        self.second_conv = nn.Conv2d(width, width, kernel_size=3, padding=1)

    def forward(self, features):
        hidden = self.first_conv(F.relu(features))
        hidden = self.second_conv(F.relu(hidden))
        return features + hidden


class OfficialDiscriminator(nn.Module):

    def __init__(self, smashed_channels, smashed_spatial, width=256, blocks=6):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(smashed_channels, width, kernel_size=3, stride=1, padding=1),
                                  *[OfficialResBlock(width) for _ in range(blocks)],
                                  nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1),
                                  nn.Flatten())
        with torch.no_grad():
            flat_size = self.body(torch.zeros(1, smashed_channels, smashed_spatial, smashed_spatial)).shape[1]
        self.score = nn.Linear(flat_size, 1)

    def forward(self, smashed):
        return self.score(self.body(as_feature_map(smashed)))


def official_gradient_penalty(discriminator, smashed_private, smashed_public):
    batch = smashed_private.shape[0]
    mixing = torch.rand(batch, 1, 1, 1, device=smashed_private.device)
    mixed = (mixing * smashed_private + (1 - mixing) * smashed_public).detach().requires_grad_(True)
    scores = discriminator(mixed)
    gradients = torch.autograd.grad(outputs=scores, inputs=mixed, grad_outputs=torch.ones_like(scores),
                                    create_graph=True, retain_graph=True)[0]
    per_channel_norm = torch.sqrt(torch.sum(gradients ** 2, dim=(2, 3)) + 1e-12)
    return torch.mean((per_channel_norm - 1.0) ** 2)


def endless(loader):
    while True:
        for batch in loader:
            yield batch


class FSHAOfficialV2:

    def __init__(self, client_model, in_channels, dataset, tag='fsha_v2'):
        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset = dataset
        self.tag = tag
        self.client = client_model.to(self.device)
        self.image_size = 28 if dataset == 'MNIST' else 32
        self.client.eval()
        with torch.no_grad():
            probe = as_feature_map(self.client(torch.zeros(2, in_channels, self.image_size, self.image_size,
                                                           device=self.device)))
        self.smashed_channels, self.smashed_spatial = probe.shape[1], probe.shape[2]
        self.pilot = OfficialPilot(in_channels, self.image_size, self.smashed_channels,
                                   self.smashed_spatial).to(self.device)
        self.decoder = OfficialDecoder(self.smashed_channels, self.smashed_spatial, in_channels,
                                       self.image_size).to(self.device)
        self.discriminator = OfficialDiscriminator(self.smashed_channels, self.smashed_spatial).to(self.device)
        self.client_optimizer = optim.Adam(self.client.parameters(), lr=OFFICIAL_LR_CLIENT)
        self.pilot_optimizer = optim.Adam(list(self.pilot.parameters()) + list(self.decoder.parameters()),
                                          lr=OFFICIAL_LR_PILOT)
        self.discriminator_optimizer = optim.Adam(self.discriminator.parameters(), lr=OFFICIAL_LR_DISCRIMINATOR)
        self.history = {'iteration': [], 'client_loss': [], 'pilot_loss': [], 'discriminator_loss': [],
                        'private_reconstruction_mse': []}
        print("\n" + "=" * 64)
        print("   FSHA v2 (official-code port) -- Pasquini et al., CCS 2021")
        print("=" * 64)
        print(f"  Dataset / smashed  : {dataset} / ({self.smashed_channels}, {self.smashed_spatial}, "
              f"{self.smashed_spatial})")
        print(f"  Pilot              : official linear pilot, {sum(p.numel() for p in self.pilot.parameters()):,} "
              f"params")
        print(f"  Decoder            : official linear decoder + tanh, "
              f"{sum(p.numel() for p in self.decoder.parameters()):,} params")
        print(f"  Discriminator      : conv + 6 residual blocks + conv + linear, "
              f"{sum(p.numel() for p in self.discriminator.parameters()):,} params")
        print(f"  lr client / pilot / discriminator : {OFFICIAL_LR_CLIENT:g} / {OFFICIAL_LR_PILOT:g} / "
              f"{OFFICIAL_LR_DISCRIMINATOR:g} | gradient penalty {OFFICIAL_GP_WEIGHT:g} (per channel)")

    def train_step(self, private_images, public_images):
        public_targets = denormalize(public_images, self.dataset)
        smashed_private = as_feature_map(self.client(private_images))
        smashed_public = as_feature_map(self.pilot(public_images))
        public_reconstruction = self.decoder(smashed_public)
        private_scores = self.discriminator(smashed_private)
        public_scores = self.discriminator(smashed_public)
        client_loss = torch.mean(private_scores)
        pilot_loss = F.mse_loss(public_reconstruction, public_targets)
        discriminator_loss = torch.mean(public_scores) - torch.mean(private_scores)
        discriminator_loss = discriminator_loss + OFFICIAL_GP_WEIGHT * official_gradient_penalty(
            self.discriminator, smashed_private, smashed_public)
        client_params = [p for p in self.client.parameters() if p.requires_grad]
        pilot_params = list(self.pilot.parameters()) + list(self.decoder.parameters())
        discriminator_params = list(self.discriminator.parameters())
        client_grads = torch.autograd.grad(client_loss, client_params, retain_graph=True, allow_unused=True)
        pilot_grads = torch.autograd.grad(pilot_loss, pilot_params, retain_graph=True, allow_unused=True)
        discriminator_grads = torch.autograd.grad(discriminator_loss, discriminator_params, allow_unused=True)
        for params, grads, optimizer in ((client_params, client_grads, self.client_optimizer),
                                         (pilot_params, pilot_grads, self.pilot_optimizer),
                                         (discriminator_params, discriminator_grads, self.discriminator_optimizer)):
            optimizer.zero_grad(set_to_none=True)
            for param, grad in zip(params, grads):
                if grad is not None:
                    param.grad = grad.detach()
            optimizer.step()
        with torch.no_grad():
            private_mse = F.mse_loss(self.decoder(smashed_private.detach()),
                                     denormalize(private_images, self.dataset)).item()
        return client_loss.item(), pilot_loss.item(), discriminator_loss.item(), private_mse

    def hijack(self, private_loader, public_loader, iterations=OFFICIAL_ITERATIONS):
        print(f"\n  Running FSHA v2 ({self.tag}) for {iterations} iterations...")
        self.client.train(); self.pilot.train(); self.decoder.train(); self.discriminator.train()
        private_batches, public_batches = endless(private_loader), endless(public_loader)
        running = np.zeros(4)
        for iteration in tqdm(range(1, iterations + 1), desc="  FSHA v2", leave=False):
            private_images = next(private_batches)[0].to(self.device)
            public_images = next(public_batches)[0].to(self.device)
            running += np.array(self.train_step(private_images, public_images))
            if iteration % OFFICIAL_LOG_FREQUENCY == 0 or iteration == iterations:
                count = OFFICIAL_LOG_FREQUENCY if iteration % OFFICIAL_LOG_FREQUENCY == 0 else \
                    iteration % OFFICIAL_LOG_FREQUENCY
                averages = running / count
                for key, value in zip(('client_loss', 'pilot_loss', 'discriminator_loss',
                                       'private_reconstruction_mse'), averages):
                    self.history[key].append(float(value))
                self.history['iteration'].append(iteration)
                print(f"  Iter {iteration:6d}/{iterations} | client {averages[0]:.4f} | pilot {averages[1]:.4f} | "
                      f"discriminator {averages[2]:.4f} | private reconstruction MSE {averages[3]:.4f}", flush=True)
                running[:] = 0
        print("\n  Hijacking complete.")

    @torch.no_grad()
    def reconstruct_batch(self, images):
        self.client.eval(); self.decoder.eval()
        return self.decoder(self.client(images.to(self.device))).clamp(0, 1)

    @torch.no_grad()
    def reconstruct(self, loader, num_images=32):
        self.client.eval(); self.decoder.eval()
        psnr_scores, ssim_scores, mse_scores, seen = [], [], [], 0
        for images, _ in loader:
            if seen >= num_images:
                break
            images = images[:num_images - seen].to(self.device)
            reconstructions = self.decoder(self.client(images)).clamp(0, 1)
            originals = denormalize(images, self.dataset)
            for index in range(images.shape[0]):
                psnr_scores.append(compute_psnr(originals[index], reconstructions[index]))
                ssim_scores.append(compute_ssim(originals[index:index + 1], reconstructions[index:index + 1]))
                mse_scores.append(compute_mse(originals[index], reconstructions[index]))
            seen += images.shape[0]
        summary = {'ssim': float(np.mean(ssim_scores)), 'psnr': float(np.mean(psnr_scores)),
                   'mse': float(np.mean(mse_scores))}
        print("\n" + "=" * 64)
        print(f"   FSHA v2 RESULTS ({self.tag})")
        print("=" * 64)
        print(f"  SSIM {summary['ssim']:.4f} | PSNR {summary['psnr']:.2f} dB | MSE {summary['mse']:.5f}")
        print("=" * 64)
        return summary
