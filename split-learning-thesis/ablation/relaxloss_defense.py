# RelaxLoss training rule ported from the official implementation of
# "RelaxLoss: Defending Membership Inference Attacks without Losing Utility" (Chen, Yu, Fritz, ICLR 2022)
# https://github.com/DingfanChen/RelaxLoss (commit fc8c68e), source/cifar/defense/relaxloss.py (Trainer.train)
# and source/utils/ops.py (CrossEntropy_soft, one_hot_embedding)
#
# MIT License
#
# Copyright (c) 2022 DingfanChen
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
# Changes: the per-batch loss (even epochs |CE - alpha|; odd epochs normal descent above alpha, posterior
# flattening below it) is unchanged. It is applied to a split model: the loss is computed at the server and its
# gradient is returned to the client. Optimizer, learning-rate schedule, epochs and data augmentation follow this
# testbed (Adam, ReduceLROnPlateau on the training cross-entropy) so the defended model is trained exactly like the
# undefended target it is compared with, instead of the official SGD 0.1 / 300 epochs / no augmentation.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from config import Config

RELAXLOSS_UPPER = 1.0
OFFICIAL_ALPHA = {('CIFAR10', 'resnet20'): 1.0, ('CIFAR10', 'vgg11_bn'): 0.4,
                  ('CIFAR100', 'resnet20'): 3.0, ('CIFAR100', 'vgg11_bn'): 0.5}


def crossentropy_soft(outputs, soft_targets):
    return -(soft_targets * F.log_softmax(outputs, dim=1)).sum(dim=1)


def relaxloss_loss(outputs, targets, epoch, alpha, upper=RELAXLOSS_UPPER, num_classes=None):
    num_classes = num_classes or outputs.size(1)
    loss_ce_full = F.cross_entropy(outputs, targets, reduction='none')
    loss_ce = torch.mean(loss_ce_full)
    if epoch % 2 == 0:
        loss = (loss_ce - alpha).abs()
    else:
        if loss_ce > alpha:
            loss = loss_ce
        else:
            pred = torch.argmax(outputs, dim=1)
            correct = torch.eq(pred, targets).float()
            confidence_target = F.softmax(outputs, dim=1)[torch.arange(targets.size(0), device=targets.device),
                                                          targets]
            confidence_target = torch.clamp(confidence_target, min=0., max=upper)
            confidence_else = (1.0 - confidence_target) / (num_classes - 1)
            onehot = F.one_hot(targets, num_classes=num_classes).float()
            soft_targets = onehot * confidence_target.unsqueeze(-1).repeat(1, num_classes) \
                + (1 - onehot) * confidence_else.unsqueeze(-1).repeat(1, num_classes)
            loss = (1 - correct) * crossentropy_soft(outputs, soft_targets) - 1. * loss_ce_full
            loss = torch.mean(loss)
    return loss, loss_ce


def relaxloss_split_step(client, server, c_opt, s_opt, x, y, epoch, alpha, upper, num_classes):
    c_opt.zero_grad()
    smashed = client(x)
    smashed_srv = smashed.detach().requires_grad_(True)
    s_opt.zero_grad()
    out = server(smashed_srv)
    loss, loss_ce = relaxloss_loss(out, y, epoch, alpha, upper, num_classes)
    loss.backward()
    s_opt.step()
    smashed.backward(smashed_srv.grad)
    c_opt.step()
    return loss.item(), loss_ce.item(), out.detach()


def train_split_relaxloss(client, server, train_loader, epochs, device, alpha, upper=RELAXLOSS_UPPER, lr=None,
                          desc='RelaxLoss'):
    lr = lr or Config.LEARNING_RATE
    num_classes = Config.NUM_CLASSES
    c_opt = optim.Adam(client.parameters(), lr=lr)
    s_opt = optim.Adam(server.parameters(), lr=lr)
    c_sch = optim.lr_scheduler.ReduceLROnPlateau(c_opt, mode='min', patience=5, factor=0.5)
    s_sch = optim.lr_scheduler.ReduceLROnPlateau(s_opt, mode='min', patience=5, factor=0.5)
    history = []
    for ep in range(epochs):
        client.train(); server.train()
        run_loss, run_ce, correct, total = 0.0, 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"  {desc} epoch {ep + 1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            loss, ce, out = relaxloss_split_step(client, server, c_opt, s_opt, x, y, ep, alpha, upper, num_classes)
            run_loss += loss
            run_ce += ce
            correct += out.argmax(1).eq(y).sum().item()
            total += y.numel()
        n = max(len(train_loader), 1)
        train_ce, train_obj = run_ce / n, run_loss / n
        train_acc = 100.0 * correct / max(total, 1)
        c_sch.step(train_ce); s_sch.step(train_ce)
        history.append({'epoch': ep + 1, 'train_ce': train_ce, 'relaxloss_objective': train_obj,
                        'train_acc': train_acc})
        print(f"  {desc} epoch {ep + 1:3d}/{epochs} | CE {train_ce:.4f} (alpha {alpha}) | "
              f"objective {train_obj:.4f} | train {train_acc:.2f}%")
    return history


def make_train_fn(alpha, upper=RELAXLOSS_UPPER):
    def train_fn(client, server, train_loader, epochs, device, desc):
        return train_split_relaxloss(client, server, train_loader, epochs, device, alpha, upper,
                                     desc=f"{desc} | RelaxLoss a={alpha}")
    return train_fn
