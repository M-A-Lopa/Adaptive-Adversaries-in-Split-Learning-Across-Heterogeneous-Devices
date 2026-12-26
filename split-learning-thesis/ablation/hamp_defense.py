# HAMP training rule and output modification ported from the official implementation of
# "Overconfidence is a Dangerous Thing: Mitigating Membership Inference Attacks by Enforcing Less Confident
# Prediction" (Chen, Pattabiraman, NDSS 2024)
# https://github.com/DependableSystemsLab/MIA_defense_HAMP (commit a064a1f)
# cifar10/cifar-train-hamp.py (get_top1, get_soft_labels, train_pub) and
# cifar10/attack.py, cifar10/lira-inference.py (random_flip, alter_output)
# The repository has no licence file; the code is reproduced for academic evaluation with credit to the authors.
# Changes: written for PyTorch split models (client and server trained with the testbed's split-learning step and
# Adam recipe instead of SGD on a single DenseNet); soft labels built per batch from the hard labels;
# the rank-preserving replacement in alter_output is vectorised; random images drawn from a seeded generator.

import copy

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import entropy as scipy_entropy
from torch.distributions import Categorical
from tqdm import tqdm

from config import Config
from all_attacks.lira_attack import LiRAAttack
from util.split_env import NORM_STATS, make_loader, set_seed

OFFICIAL_SETTINGS = {'CIFAR10': dict(entropy_percentile=0.95, alpha=0.001),
                     'CIFAR100': dict(entropy_percentile=0.5, alpha=0.005),
                     'Purchase': dict(entropy_percentile=0.8, alpha=0.01),
                     'Texas': dict(entropy_percentile=0.6, alpha=0.01),
                     'Location': dict(entropy_percentile=0.5, alpha=0.001)}
REDUCED_PROBABILITY = 0.01
REFERENCE_BATCH = 256


def get_top1(num_classes, entropy_threshold, reduced_prob=REDUCED_PROBABILITY):
    true_target = 1
    predictions = np.zeros(num_classes)
    predictions[true_target] = 1.
    while True:
        predictions[true_target] -= reduced_prob
        predictions[:true_target] += reduced_prob / (num_classes - 1)
        predictions[true_target + 1:] += reduced_prob / (num_classes - 1)
        if scipy_entropy(predictions) >= entropy_threshold:
            break
    return predictions[true_target], predictions[true_target + 1]


def soft_label_values(num_classes, entropy_percentile):
    uniform = np.ones(num_classes) / float(num_classes)
    highest_entropy = scipy_entropy(uniform)
    return get_top1(num_classes, highest_entropy * entropy_percentile)


def soft_labels(targets, num_classes, top1_probability, other_probability):
    labels = torch.full((targets.size(0), num_classes), float(other_probability), device=targets.device)
    labels.scatter_(1, targets.view(-1, 1), float(top1_probability))
    return labels


def hamp_loss(outputs, soft_targets, alpha, entropy_penalty=True):
    log_probabilities = F.log_softmax(outputs, dim=1)
    kl_loss = F.kl_div(log_probabilities, soft_targets, reduction='sum') / outputs.numel()
    if not entropy_penalty:
        return kl_loss, kl_loss
    prediction_entropy = Categorical(probs=F.softmax(outputs, dim=1)).entropy()
    return kl_loss - alpha * torch.mean(prediction_entropy), kl_loss


def hamp_split_step(client, server, client_optimizer, server_optimizer, inputs, soft_targets, alpha):
    client_optimizer.zero_grad()
    smashed = client(inputs)
    smashed_at_server = smashed.detach().requires_grad_(True)
    server_optimizer.zero_grad()
    outputs = server(smashed_at_server)
    loss, kl_loss = hamp_loss(outputs, soft_targets, alpha)
    loss.backward()
    server_optimizer.step()
    smashed.backward(smashed_at_server.grad)
    client_optimizer.step()
    return loss.item(), kl_loss.item(), outputs.detach()


def train_split_hamp(client, server, train_loader, epochs, device, entropy_percentile, alpha, lr=None, desc='HAMP'):
    lr = lr or Config.LEARNING_RATE
    num_classes = Config.NUM_CLASSES
    top1_probability, other_probability = soft_label_values(num_classes, entropy_percentile)
    print(f"  HAMP soft label: true class {top1_probability:.4f}, every other class {other_probability:.4f} "
          f"(entropy percentile {entropy_percentile}, alpha {alpha})")
    client_optimizer = optim.Adam(client.parameters(), lr=lr)
    server_optimizer = optim.Adam(server.parameters(), lr=lr)
    client_scheduler = optim.lr_scheduler.ReduceLROnPlateau(client_optimizer, mode='min', patience=5, factor=0.5)
    server_scheduler = optim.lr_scheduler.ReduceLROnPlateau(server_optimizer, mode='min', patience=5, factor=0.5)
    history = []
    for epoch in range(epochs):
        client.train(); server.train()
        loss_sum, kl_sum, correct, seen = 0.0, 0.0, 0, 0
        for inputs, targets in tqdm(train_loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            soft_targets = soft_labels(targets, num_classes, top1_probability, other_probability)
            loss, kl_loss, outputs = hamp_split_step(client, server, client_optimizer, server_optimizer, inputs,
                                                     soft_targets, alpha)
            loss_sum += loss
            kl_sum += kl_loss
            correct += outputs.argmax(1).eq(targets).sum().item()
            seen += targets.numel()
        batches = max(len(train_loader), 1)
        train_loss, train_kl = loss_sum / batches, kl_sum / batches
        train_accuracy = 100.0 * correct / max(seen, 1)
        client_scheduler.step(train_loss); server_scheduler.step(train_loss)
        history.append({'epoch': epoch + 1, 'hamp_loss': train_loss, 'kl_loss': train_kl,
                        'train_acc': train_accuracy})
        print(f"  {desc} epoch {epoch + 1:3d}/{epochs} | HAMP loss {train_loss:.5f} | KL {train_kl:.5f} | "
              f"train {train_accuracy:.2f}%")
    return history


def make_train_fn(entropy_percentile, alpha):
    def train_fn(client, server, train_loader, epochs, device, desc):
        return train_split_hamp(client, server, train_loader, epochs, device, entropy_percentile, alpha,
                                desc=f"{desc} | HAMP p={entropy_percentile} a={alpha}")
    return train_fn


class OutputModifier:

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.generator = torch.Generator().manual_seed(int(seed))
        mean, std = NORM_STATS[dataset]
        self.mean = torch.tensor(mean).view(1, -1, 1, 1)
        self.std = torch.tensor(std).view(1, -1, 1, 1)

    def random_images(self, shape):
        images = torch.randint(0, 255, tuple(shape), generator=self.generator).float() / 255.
        return (images - self.mean) / self.std

    @torch.no_grad()
    def reference_logits(self, client, server, shape, device):
        client_was_training, server_was_training = client.training, server.training
        client.eval(); server.eval()
        logits = []
        for start in range(0, shape[0], REFERENCE_BATCH):
            count = min(REFERENCE_BATCH, shape[0] - start)
            images = self.random_images((count,) + tuple(shape[1:])).to(device)
            logits.append(server(client(images)).float())
        client.train(client_was_training); server.train(server_was_training)
        return torch.cat(logits)

    @staticmethod
    def replace_by_rank(output_logits, reference_logits):
        reference_sorted = torch.sort(reference_logits, dim=1).values
        order = torch.argsort(output_logits, dim=1)
        return torch.zeros_like(output_logits).scatter_(1, order, reference_sorted.to(output_logits.dtype))

    @torch.no_grad()
    def alter_output(self, client, server, inputs, output_logits):
        reference = self.reference_logits(client, server, inputs.shape, output_logits.device)
        return self.replace_by_rank(output_logits, reference)


def make_predict_fn(modifier):
    def predict_fn(client, server, inputs):
        output_logits = server(client(inputs)).float()
        return F.softmax(modifier.alter_output(client, server, inputs, output_logits), dim=1)
    return predict_fn


class HAMPLiRAAttack(LiRAAttack):

    def __init__(self, shokri, modifier, **kwargs):
        super().__init__(shokri, **kwargs)
        self.modifier = modifier

    @torch.no_grad()
    def _logits_batch(self, client, server, seed, batch):
        query_client, query_server = copy.deepcopy(client), copy.deepcopy(server)
        query_client.train()
        query_server.train()
        set_seed(seed)
        loader = make_loader(self.sh.raw['train_plain'], self.pool, batch_size=batch)
        outputs = []
        for inputs, _ in loader:
            inputs = inputs.to(self.device)
            views = [inputs, torch.flip(inputs, dims=[3])][:int(self.reflect) + 1]
            altered = [self.modifier.alter_output(client, server, view, query_server(query_client(view)).float())
                       for view in views]
            outputs.append(torch.stack(altered, dim=1).cpu())
        del query_client, query_server
        return torch.cat(outputs).numpy()
