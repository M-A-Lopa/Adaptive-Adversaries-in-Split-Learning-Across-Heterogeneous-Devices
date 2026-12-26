import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import Config


def setting_name(weight_decay=0.0, label_smoothing=0.0, mixup_alpha=0.0):
    parts = []
    if weight_decay:
        parts.append(f"wd{weight_decay:g}")
    if label_smoothing:
        parts.append(f"ls{label_smoothing:g}")
    if mixup_alpha:
        parts.append(f"mixup{mixup_alpha:g}")
    return '_'.join(parts) if parts else 'plain'


def mixup_batch(inputs, targets, alpha):
    mixing = float(np.random.beta(alpha, alpha))
    order = torch.randperm(inputs.size(0), device=inputs.device)
    return mixing * inputs + (1 - mixing) * inputs[order], targets, targets[order], mixing


def regularised_split_step(client, server, client_optimizer, server_optimizer, criterion, inputs, targets,
                           mixup_alpha):
    if mixup_alpha:
        inputs, targets_a, targets_b, mixing = mixup_batch(inputs, targets, mixup_alpha)
    client_optimizer.zero_grad()
    smashed = client(inputs)
    smashed_at_server = smashed.detach().requires_grad_(True)
    server_optimizer.zero_grad()
    outputs = server(smashed_at_server)
    if mixup_alpha:
        loss = mixing * criterion(outputs, targets_a) + (1 - mixing) * criterion(outputs, targets_b)
    else:
        loss = criterion(outputs, targets)
    loss.backward()
    server_optimizer.step()
    smashed.backward(smashed_at_server.grad)
    client_optimizer.step()
    return loss.item(), outputs.detach()


class RandomStateGuard:

    def __enter__(self):
        self.python_state = random.getstate()
        self.numpy_state = np.random.get_state()
        self.torch_state = torch.get_rng_state()
        self.cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return self

    def __exit__(self, *exception):
        random.setstate(self.python_state)
        np.random.set_state(self.numpy_state)
        torch.set_rng_state(self.torch_state)
        if self.cuda_states is not None:
            torch.cuda.set_rng_state_all(self.cuda_states)
        return False


def train_with_epoch_callback(client, server, train_loader, epochs, device, epoch_callback, weight_decay=0.0,
                              label_smoothing=0.0, mixup_alpha=0.0, lr=None, desc='SL'):
    lr = lr or Config.LEARNING_RATE
    client_optimizer = optim.Adam(client.parameters(), lr=lr, weight_decay=weight_decay)
    server_optimizer = optim.Adam(server.parameters(), lr=lr, weight_decay=weight_decay)
    client_scheduler = optim.lr_scheduler.ReduceLROnPlateau(client_optimizer, mode='min', patience=5, factor=0.5)
    server_scheduler = optim.lr_scheduler.ReduceLROnPlateau(server_optimizer, mode='min', patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    history = []
    for epoch in range(epochs):
        client.train(); server.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for inputs, targets in tqdm(train_loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            loss, outputs = regularised_split_step(client, server, client_optimizer, server_optimizer, criterion,
                                                   inputs, targets, mixup_alpha)
            loss_sum += loss
            correct += outputs.argmax(1).eq(targets).sum().item()
            seen += targets.numel()
        train_loss = loss_sum / max(len(train_loader), 1)
        client_scheduler.step(train_loss); server_scheduler.step(train_loss)
        with RandomStateGuard():
            record = epoch_callback(epoch + 1, client, server)
        record.update({'train_loss': train_loss, 'train_acc_augmented': 100.0 * correct / max(seen, 1),
                       'lr': client_optimizer.param_groups[0]['lr']})
        history.append(record)
    return history
