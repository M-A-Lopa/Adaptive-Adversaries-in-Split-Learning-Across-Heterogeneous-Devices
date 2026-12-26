import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader
from tqdm import tqdm

from dp_adambc_defense import AdamBC, noise_multiplier_for, spent_epsilon, batch_norm_layers, OFFICIAL_SETTINGS
from membership_regularisation import RandomStateGuard

DEFAULT_MICROBATCH = 128


def component_name(lr, clip, target_epsilon, batch_size):
    clip_part = f"clip{clip:g}" if clip else "noclip"
    noise_part = f"eps{target_epsilon:g}" if target_epsilon else "nonoise"
    return f"dpc_lr{lr:g}_{clip_part}_{noise_part}_b{batch_size}"


class ServerBatchStatistics:

    def __init__(self, server):
        self.server = server
        self.layers = batch_norm_layers(server)

    @torch.no_grad()
    def capture(self, smashed):
        captured, hooks = {}, []
        for name, layer in self.layers.items():
            def record(module, layer_input, name=name):
                values = layer_input[0].float()
                dims = [0] + list(range(2, values.dim()))
                captured[name] = (values.mean(dim=dims), values.var(dim=dims, unbiased=False))
            hooks.append(layer.register_forward_pre_hook(record))
        self.server.train()
        self.server(smashed)
        for hook in hooks:
            hook.remove()
        return captured

    def buffers(self, captured):
        values = {name: buffer.detach() for name, buffer in self.server.named_buffers()}
        for name, (mean, variance) in captured.items():
            values[f"{name}.running_mean"] = mean.to(values[f"{name}.running_mean"].dtype)
            values[f"{name}.running_var"] = variance.to(values[f"{name}.running_var"].dtype)
        return values

    def per_example_mode(self):
        self.server.train()
        for layer in self.layers.values():
            layer.eval()


def clipped_server_gradient_sum(server, smashed, targets, clip, microbatch, batch_statistics):
    captured = batch_statistics.capture(smashed)
    batch_statistics.per_example_mode()
    server_params = {name: param.detach() for name, param in server.named_parameters()}
    server_buffers = batch_statistics.buffers(captured)

    def example_loss(server_weights, example, target):
        logits = functional_call(server, (server_weights, server_buffers), (example.unsqueeze(0),))
        return F.cross_entropy(logits, target.unsqueeze(0))

    per_example_gradients = vmap(grad(example_loss), in_dims=(None, 0, 0), randomness='different')
    gradient_sum = {name: torch.zeros_like(param) for name, param in server_params.items()}
    clipped_count, loss_sum = 0, 0.0
    for start in range(0, smashed.size(0), microbatch):
        gradients = per_example_gradients(server_params, smashed[start:start + microbatch],
                                          targets[start:start + microbatch])
        total_norms = sum(g.flatten(1).pow(2).sum(1) for g in gradients.values()).sqrt()
        divisor = torch.clamp(total_norms / clip, min=1.0)
        clipped_count += int((total_norms > clip).sum())
        for name, gradient in gradients.items():
            gradient_sum[name] += (gradient / divisor.view(-1, *[1] * (gradient.dim() - 1))).sum(0)
        with torch.no_grad():
            logits = functional_call(server, (server_params, server_buffers), (smashed[start:start + microbatch],))
            loss_sum += float(F.cross_entropy(logits, targets[start:start + microbatch], reduction='sum'))
    server.train()
    return gradient_sum, clipped_count, loss_sum


def train_server_components(client, server, member_dataset, epochs, device, epoch_callback, lr, clip=None,
                            target_epsilon=None, batch_size=OFFICIAL_SETTINGS['batch_size'],
                            eps_root=OFFICIAL_SETTINGS['eps_root'], betas=OFFICIAL_SETTINGS['betas'],
                            microbatch=DEFAULT_MICROBATCH, num_workers=0, desc='DP components'):
    loader = DataLoader(member_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)
    steps_per_epoch = len(loader)
    if steps_per_epoch == 0:
        raise ValueError(f"batch size {batch_size} is larger than the {len(member_dataset)} member records")
    if target_epsilon and not clip:
        raise ValueError("noise needs clipping: the noise scale is set relative to the clip norm")
    noise_multiplier = noise_multiplier_for(float(target_epsilon), steps_per_epoch, int(epochs)) \
        if target_epsilon else 0.0
    optimizer = AdamBC(server.parameters(), dp_batch_size=batch_size, dp_noise_multiplier=noise_multiplier,
                       dp_l2_norm_clip=clip or 0.0, eps_root=eps_root, lr=lr, betas=betas)
    batch_statistics = ServerBatchStatistics(server)
    parameters = dict(server.named_parameters())
    print(f"  {desc}: lr {lr}, clip {clip or 'off'}, target epsilon {target_epsilon or 'no noise'} "
          f"(noise multiplier {noise_multiplier:.4f}), batch {batch_size}, {steps_per_epoch} steps per epoch",
          flush=True)
    history = []
    for epoch in range(epochs):
        loss_sum, clipped_total, seen = 0.0, 0, 0
        for inputs, targets in tqdm(loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.no_grad():
                smashed = client(inputs)
            if clip:
                gradient_sum, clipped, batch_loss = clipped_server_gradient_sum(server, smashed, targets, clip,
                                                                                microbatch, batch_statistics)
                for name, value in gradient_sum.items():
                    noise = clip * noise_multiplier * torch.randn_like(value) if noise_multiplier else 0.0
                    parameters[name].grad = (value + noise) / batch_size
                clipped_total += clipped
                loss_sum += batch_loss
            else:
                server.train()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(server(smashed), targets)
                loss.backward()
                loss_sum += float(loss) * targets.size(0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            seen += targets.size(0)
        with RandomStateGuard():
            record = epoch_callback(epoch + 1, client, server)
        record.update({'train_loss': loss_sum / max(seen, 1),
                       'clipped_fraction': clipped_total / max(seen, 1) if clip else None,
                       'noise_multiplier': noise_multiplier})
        history.append(record)
        server.train()
    if noise_multiplier:
        history[-1]['epsilon_spent'] = spent_epsilon(noise_multiplier, batch_size / len(member_dataset),
                                                     epochs * steps_per_epoch)
    return history
