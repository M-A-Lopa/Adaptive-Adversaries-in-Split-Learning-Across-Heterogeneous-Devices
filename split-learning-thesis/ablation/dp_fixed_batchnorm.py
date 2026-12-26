import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from tqdm import tqdm

from config import Config
from dp_adambc_defense import AdamBC, noise_multiplier_for, spent_epsilon, batch_norm_layers, OFFICIAL_SETTINGS
from membership_regularisation import RandomStateGuard

DEFAULT_MICROBATCH = 128
DEFAULT_PUBLIC_IMAGES = 5000


def setting_name(lr, clip, target_epsilon, batch_size, mixup_alpha, public_images):
    parts = [f"dpfbn_lr{lr:g}", f"clip{clip:g}" if clip else "noclip",
             f"eps{target_epsilon:g}" if target_epsilon else "nonoise", f"b{batch_size}"]
    if mixup_alpha:
        parts.append(f"mixup{mixup_alpha:g}")
    parts.append(f"pub{public_images}")
    return '_'.join(parts)


def public_cifar100_loader(transform, public_images, seed, batch_size=500):
    public = datasets.CIFAR100(root=Config.DATA_DIR, train=True, download=True, transform=transform)
    chosen = np.random.RandomState(seed).permutation(len(public))[:public_images]
    return DataLoader(Subset(public, [int(index) for index in chosen]), batch_size=batch_size, shuffle=False,
                      num_workers=0)


@torch.no_grad()
def refresh_public_statistics(client, server, public_loader, device):
    layers = batch_norm_layers(server)
    saved_momentum = {}
    for name, layer in layers.items():
        saved_momentum[name] = layer.momentum
        layer.reset_running_stats()
        layer.momentum = None
    server.eval()
    for layer in layers.values():
        layer.train()
    for inputs, _ in public_loader:
        server(client(inputs.to(device)))
    for name, layer in layers.items():
        layer.momentum = saved_momentum[name]
        layer.eval()


def fixed_statistics_mode(server):
    server.train()
    for layer in batch_norm_layers(server).values():
        layer.eval()


def mixed_batch(inputs, targets, mixup_alpha):
    if not mixup_alpha:
        return inputs, targets, targets, 1.0
    mixing = float(np.random.beta(mixup_alpha, mixup_alpha))
    order = torch.randperm(inputs.size(0), device=inputs.device)
    return mixing * inputs + (1 - mixing) * inputs[order], targets, targets[order], mixing


def clipped_gradient_sum(server, smashed, targets_a, targets_b, mixing, clip, microbatch):
    parameters = {name: param.detach() for name, param in server.named_parameters()}
    buffers = {name: buffer.detach() for name, buffer in server.named_buffers()}

    def example_loss(weights, example, target_a, target_b):
        logits = functional_call(server, (weights, buffers), (example.unsqueeze(0),))
        return mixing * F.cross_entropy(logits, target_a.unsqueeze(0)) + \
            (1 - mixing) * F.cross_entropy(logits, target_b.unsqueeze(0))

    per_example_gradients = vmap(grad(example_loss), in_dims=(None, 0, 0, 0), randomness='different')
    gradient_sum = {name: torch.zeros_like(param) for name, param in parameters.items()}
    clipped_count, loss_sum = 0, 0.0
    for start in range(0, smashed.size(0), microbatch):
        end = start + microbatch
        gradients = per_example_gradients(parameters, smashed[start:end], targets_a[start:end], targets_b[start:end])
        total_norms = sum(g.flatten(1).pow(2).sum(1) for g in gradients.values()).sqrt()
        divisor = torch.clamp(total_norms / clip, min=1.0)
        clipped_count += int((total_norms > clip).sum())
        for name, gradient in gradients.items():
            gradient_sum[name] += (gradient / divisor.view(-1, *[1] * (gradient.dim() - 1))).sum(0)
        with torch.no_grad():
            logits = functional_call(server, (parameters, buffers), (smashed[start:end],))
            loss_sum += float(mixing * F.cross_entropy(logits, targets_a[start:end], reduction='sum') +
                              (1 - mixing) * F.cross_entropy(logits, targets_b[start:end], reduction='sum'))
    return gradient_sum, clipped_count, loss_sum


def train_fixed_batchnorm_dp(client, server, member_dataset, public_loader, epochs, device, epoch_callback, lr,
                             clip=None, target_epsilon=None, batch_size=256, mixup_alpha=0.0,
                             eps_root=OFFICIAL_SETTINGS['eps_root'], betas=OFFICIAL_SETTINGS['betas'],
                             microbatch=DEFAULT_MICROBATCH, desc='DP fixed BatchNorm'):
    loader = DataLoader(member_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    steps_per_epoch = len(loader)
    if steps_per_epoch == 0:
        raise ValueError(f"batch size {batch_size} is larger than the {len(member_dataset)} member records")
    if target_epsilon and not clip:
        raise ValueError("noise needs clipping: the noise scale is set relative to the clip norm")
    noise_multiplier = noise_multiplier_for(float(target_epsilon), steps_per_epoch, int(epochs)) \
        if target_epsilon else 0.0
    sample_rate = batch_size / len(member_dataset)
    optimizer = AdamBC(server.parameters(), dp_batch_size=batch_size, dp_noise_multiplier=noise_multiplier,
                       dp_l2_norm_clip=clip or 0.0, eps_root=eps_root, lr=lr, betas=betas)
    parameters = dict(server.named_parameters())
    print(f"  {desc}: lr {lr}, clip {clip or 'off'}, target epsilon {target_epsilon or 'no noise'} (noise multiplier "
          f"{noise_multiplier:.4f}), batch {batch_size}, {steps_per_epoch} steps per epoch, mixup "
          f"{mixup_alpha or 'off'}, BatchNorm statistics from {len(public_loader.dataset)} public CIFAR-100 images",
          flush=True)
    refresh_public_statistics(client, server, public_loader, device)
    history = []
    for epoch in range(epochs):
        loss_sum, clipped_total, seen = 0.0, 0, 0
        for inputs, targets in tqdm(loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            inputs, targets_a, targets_b, mixing = mixed_batch(inputs, targets, mixup_alpha)
            with torch.no_grad():
                smashed = client(inputs)
            fixed_statistics_mode(server)
            if clip:
                gradient_sum, clipped, batch_loss = clipped_gradient_sum(server, smashed, targets_a, targets_b, mixing,
                                                                         clip, microbatch)
                for name, value in gradient_sum.items():
                    noise = clip * noise_multiplier * torch.randn_like(value) if noise_multiplier else 0.0
                    parameters[name].grad = (value + noise) / batch_size
                clipped_total += clipped
                loss_sum += batch_loss
            else:
                optimizer.zero_grad(set_to_none=True)
                logits = server(smashed)
                loss = mixing * F.cross_entropy(logits, targets_a) + (1 - mixing) * F.cross_entropy(logits, targets_b)
                loss.backward()
                loss_sum += float(loss) * targets.size(0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            seen += targets.size(0)
        refresh_public_statistics(client, server, public_loader, device)
        with RandomStateGuard():
            record = epoch_callback(epoch + 1, client, server)
        record.update({'train_loss': loss_sum / max(seen, 1),
                       'clipped_fraction': clipped_total / max(seen, 1) if clip else None,
                       'noise_multiplier': noise_multiplier,
                       'epsilon_spent': spent_epsilon(noise_multiplier, sample_rate, (epoch + 1) * steps_per_epoch)
                       if noise_multiplier else None})
        history.append(record)
    return history
