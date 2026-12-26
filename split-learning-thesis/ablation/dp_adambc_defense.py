# DP-AdamBC training rule ported from the official implementation of
# "DP-AdamBC: Your DP-Adam Is Actually DP-SGD (Unless You Apply Bias Correction)" (Tang, Lecuyer, AAAI 2024)
# https://github.com/ubc-systopia/DP-AdamBC (commit c488ddf)
# pytorch_implementation/adam_corr.py (adam_corr, AdamCorr) and jax_implementation/trainer/dp_adambc.py,
# trainer/dp_iterative.py (clip_grad, noise_and_normalize, scale_by_adam_corr, noise calibration)
# The repository has no licence file; the code is reproduced for academic evaluation with credit to the authors.
# Changes: per-example gradients of the joint client + server split model are computed with torch.func; the
# models keep their BatchNorm layers, which normalise each example with the statistics of its training batch held
# fixed during the per-example gradient step, so the reported epsilon is the noise level's nominal value and not a
# formal guarantee for these models; the optimizer keeps only the update rule (no logging of the clean moments).

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader
from tqdm import tqdm

OFFICIAL_SETTINGS = dict(batch_size=1024, lr=5e-6, clip=3.0, eps_root=1e-9, epochs=70, delta=1e-5,
                         betas=(0.9, 0.999), accountant='prv')
DEFAULT_MICROBATCH = 128


class AdamBC(torch.optim.Optimizer):

    def __init__(self, params, dp_batch_size, dp_noise_multiplier, dp_l2_norm_clip, eps_root, lr=1e-3,
                 betas=(0.9, 0.999), weight_decay=0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.dp_batch_size = dp_batch_size
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_l2_norm_clip = dp_l2_norm_clip
        self.eps_root = eps_root

    @torch.no_grad()
    def step(self):
        noise_variance = (1 / self.dp_batch_size ** 2) * self.dp_noise_multiplier ** 2 * self.dp_l2_norm_clip ** 2
        corrected_fraction, parameter_count = 0, 0
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for param in group['params']:
                if param.grad is None:
                    continue
                gradient = param.grad
                state = self.state[param]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(param, memory_format=torch.preserve_format)
                state['step'] += 1
                step = state['step']
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                if group['weight_decay'] != 0:
                    gradient = gradient.add(param, alpha=group['weight_decay'])
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient.conj(), value=1 - beta2)
                second_moment = torch.subtract(torch.divide(exp_avg_sq, bias_correction2), noise_variance)
                corrected_second_moment = torch.maximum(second_moment, self.eps_root * torch.ones_like(exp_avg_sq))
                corrected_fraction += int(torch.sum(second_moment > self.eps_root))
                parameter_count += second_moment.numel()
                param.addcdiv_(exp_avg, corrected_second_moment.sqrt(), value=-group['lr'] / bias_correction1)
        return corrected_fraction / max(parameter_count, 1)


@functools.lru_cache(maxsize=None)
def noise_multiplier_for(target_epsilon, steps_per_epoch, epochs, delta=OFFICIAL_SETTINGS['delta'],
                         accountant=OFFICIAL_SETTINGS['accountant']):
    from opacus.accountants.utils import get_noise_multiplier
    return float(get_noise_multiplier(target_epsilon=target_epsilon, target_delta=delta,
                                      sample_rate=1 / steps_per_epoch, epochs=epochs, accountant=accountant))


def spent_epsilon(noise_multiplier, sample_rate, steps, delta=OFFICIAL_SETTINGS['delta'],
                  accountant=OFFICIAL_SETTINGS['accountant']):
    from opacus.accountants import create_accountant
    privacy_accountant = create_accountant(mechanism=accountant)
    privacy_accountant.history = [(noise_multiplier, sample_rate, steps)]
    return float(privacy_accountant.get_epsilon(delta=delta))


def batch_norm_layers(module):
    return {name: layer for name, layer in module.named_modules()
            if isinstance(layer, nn.modules.batchnorm._BatchNorm)}


class FixedBatchStatistics:

    def __init__(self, client, server):
        self.models = {'client': client, 'server': server}
        self.layers = {side: batch_norm_layers(model) for side, model in self.models.items()}

    @torch.no_grad()
    def capture(self, inputs):
        captured = {'client': {}, 'server': {}}
        hooks = []
        for side, layers in self.layers.items():
            for name, layer in layers.items():
                def record(module, layer_input, side=side, name=name):
                    values = layer_input[0].float()
                    dims = [0] + list(range(2, values.dim()))
                    captured[side][name] = (values.mean(dim=dims), values.var(dim=dims, unbiased=False))
                hooks.append(layer.register_forward_pre_hook(record))
        for model in self.models.values():
            model.train()
        self.models['server'](self.models['client'](inputs))
        for hook in hooks:
            hook.remove()
        return captured

    def buffers(self, side, captured):
        values = {name: buffer.detach() for name, buffer in self.models[side].named_buffers()}
        for name, (mean, variance) in captured[side].items():
            values[f"{name}.running_mean"] = mean.to(values[f"{name}.running_mean"].dtype)
            values[f"{name}.running_var"] = variance.to(values[f"{name}.running_var"].dtype)
        return values

    def per_example_mode(self):
        for side, model in self.models.items():
            model.train()
            for layer in self.layers[side].values():
                layer.eval()


def clipped_gradient_sum(client, server, inputs, targets, clip, microbatch, batch_statistics):
    captured = batch_statistics.capture(inputs)
    batch_statistics.per_example_mode()
    client_params = {name: param.detach() for name, param in client.named_parameters()}
    server_params = {name: param.detach() for name, param in server.named_parameters()}
    client_buffers = batch_statistics.buffers('client', captured)
    server_buffers = batch_statistics.buffers('server', captured)

    def example_loss(client_weights, server_weights, example, target):
        smashed = functional_call(client, (client_weights, client_buffers), (example.unsqueeze(0),))
        logits = functional_call(server, (server_weights, server_buffers), (smashed,))
        return F.cross_entropy(logits, target.unsqueeze(0))

    per_example_gradients = vmap(grad(example_loss, argnums=(0, 1)), in_dims=(None, None, 0, 0),
                                 randomness='different')
    client_sum = {name: torch.zeros_like(param) for name, param in client_params.items()}
    server_sum = {name: torch.zeros_like(param) for name, param in server_params.items()}
    clipped_count, total_loss, correct = 0, 0.0, 0
    for start in range(0, inputs.size(0), microbatch):
        chunk_inputs, chunk_targets = inputs[start:start + microbatch], targets[start:start + microbatch]
        client_gradients, server_gradients = per_example_gradients(client_params, server_params, chunk_inputs,
                                                                   chunk_targets)
        squared_norms = sum(g.flatten(1).pow(2).sum(1) for g in client_gradients.values()) + \
            sum(g.flatten(1).pow(2).sum(1) for g in server_gradients.values())
        total_norms = squared_norms.sqrt()
        divisor = torch.clamp(total_norms / clip, min=1.0)
        clipped_count += int((total_norms > clip).sum())
        for name, gradient in client_gradients.items():
            client_sum[name] += (gradient / divisor.view(-1, *[1] * (gradient.dim() - 1))).sum(0)
        for name, gradient in server_gradients.items():
            server_sum[name] += (gradient / divisor.view(-1, *[1] * (gradient.dim() - 1))).sum(0)
        with torch.no_grad():
            smashed = functional_call(client, (client_params, client_buffers), (chunk_inputs,))
            logits = functional_call(server, (server_params, server_buffers), (smashed,))
            total_loss += float(F.cross_entropy(logits, chunk_targets, reduction='sum'))
            correct += int(logits.argmax(1).eq(chunk_targets).sum())
    return client_sum, server_sum, clipped_count, total_loss, correct


def noise_and_normalize(gradient_sum, clip, noise_multiplier, batch_size):
    return {name: (value + clip * noise_multiplier * torch.randn_like(value)) / batch_size
            for name, value in gradient_sum.items()}


def train_split_dp_adambc(client, server, train_loader, epochs, device, target_epsilon,
                          batch_size=OFFICIAL_SETTINGS['batch_size'], lr=OFFICIAL_SETTINGS['lr'],
                          clip=OFFICIAL_SETTINGS['clip'], eps_root=OFFICIAL_SETTINGS['eps_root'],
                          betas=OFFICIAL_SETTINGS['betas'], microbatch=DEFAULT_MICROBATCH, desc='DP-AdamBC'):
    dataset = train_loader.dataset
    dp_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                           num_workers=train_loader.num_workers, pin_memory=train_loader.pin_memory)
    steps_per_epoch = len(dp_loader)
    if steps_per_epoch == 0:
        raise ValueError(f"batch size {batch_size} is larger than the {len(dataset)} training records")
    noise_multiplier = noise_multiplier_for(float(target_epsilon), steps_per_epoch, int(epochs))
    sample_rate = batch_size / len(dataset)
    print(f"  DP-AdamBC: target epsilon {target_epsilon} (delta {OFFICIAL_SETTINGS['delta']}), noise multiplier "
          f"{noise_multiplier:.4f}, clip {clip}, batch {batch_size}, {steps_per_epoch} steps per epoch, lr {lr}, "
          f"gamma {eps_root}")
    parameters = list(client.parameters()) + list(server.parameters())
    optimizer = AdamBC(parameters, dp_batch_size=batch_size, dp_noise_multiplier=noise_multiplier,
                       dp_l2_norm_clip=clip, eps_root=eps_root, lr=lr, betas=betas)
    batch_statistics = FixedBatchStatistics(client, server)
    client_names = dict(client.named_parameters())
    server_names = dict(server.named_parameters())
    history = []
    for epoch in range(epochs):
        loss_sum, clipped_sum, correct, seen, corrected_sum = 0.0, 0, 0, 0, 0.0
        for inputs, targets in tqdm(dp_loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            client.train(); server.train()
            client_sum, server_sum, clipped, batch_loss, batch_correct = clipped_gradient_sum(
                client, server, inputs, targets, clip, microbatch, batch_statistics)
            for name, value in noise_and_normalize(client_sum, clip, noise_multiplier, batch_size).items():
                client_names[name].grad = value
            for name, value in noise_and_normalize(server_sum, clip, noise_multiplier, batch_size).items():
                server_names[name].grad = value
            corrected_sum += optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += batch_loss
            clipped_sum += clipped
            correct += batch_correct
            seen += targets.numel()
        steps_done = (epoch + 1) * steps_per_epoch
        record = {'epoch': epoch + 1, 'train_loss': loss_sum / max(seen, 1),
                  'train_acc': 100.0 * correct / max(seen, 1), 'clipped_fraction': clipped_sum / max(seen, 1),
                  'corrected_fraction': corrected_sum / steps_per_epoch, 'noise_multiplier': noise_multiplier}
        history.append(record)
        print(f"  {desc} epoch {epoch + 1:3d}/{epochs} | loss {record['train_loss']:.4f} | train "
              f"{record['train_acc']:.2f}% | clipped {100 * record['clipped_fraction']:.1f}% | "
              f"v corrected {100 * record['corrected_fraction']:.1f}% | steps {steps_done}")
    history[-1]['epsilon_spent'] = spent_epsilon(noise_multiplier, sample_rate, epochs * steps_per_epoch)
    print(f"  {desc}: nominal epsilon spent {history[-1]['epsilon_spent']:.3f}")
    client.eval(); server.eval()
    return history


def make_train_fn(target_epsilon, batch_size=OFFICIAL_SETTINGS['batch_size'], lr=OFFICIAL_SETTINGS['lr'],
                  clip=OFFICIAL_SETTINGS['clip'], eps_root=OFFICIAL_SETTINGS['eps_root'],
                  microbatch=DEFAULT_MICROBATCH):
    def train_fn(client, server, train_loader, epochs, device, desc):
        return train_split_dp_adambc(client, server, train_loader, epochs, device, target_epsilon,
                                     batch_size=batch_size, lr=lr, clip=clip, eps_root=eps_root,
                                     microbatch=microbatch, desc=f"{desc} | DP-AdamBC eps={target_epsilon}")
    return train_fn
