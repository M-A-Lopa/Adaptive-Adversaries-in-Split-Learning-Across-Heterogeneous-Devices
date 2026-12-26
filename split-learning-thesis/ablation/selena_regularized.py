import torch
import torch.optim as optim
from tqdm import tqdm

from config import Config
from selena_defense import SoftLabelSubset, distill_split_step
from membership_regularisation import RandomStateGuard


def smooth_soft_labels(soft_targets, label_smoothing, num_classes):
    if not label_smoothing:
        return soft_targets
    uniform = 1.0 / num_classes
    return (1.0 - label_smoothing) * soft_targets + label_smoothing * uniform


def distill_regularized(client, server, raw, member_indices, soft_labels, epochs, device, epoch_callback=None,
                        lr=None, weight_decay=0.0, label_smoothing=0.0, desc='SELENA distillation'):
    lr = lr or Config.LEARNING_RATE
    loader = torch.utils.data.DataLoader(SoftLabelSubset(raw['train_aug'], member_indices, soft_labels),
                                         batch_size=Config.BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0,
                                         pin_memory=torch.cuda.is_available())
    trainable_client = [p for p in client.parameters() if p.requires_grad] or list(client.parameters())
    client_optimizer = optim.Adam(trainable_client, lr=lr, weight_decay=weight_decay)
    server_optimizer = optim.Adam(server.parameters(), lr=lr, weight_decay=weight_decay)
    client_scheduler = optim.lr_scheduler.ReduceLROnPlateau(client_optimizer, mode='min', patience=5, factor=0.5)
    server_scheduler = optim.lr_scheduler.ReduceLROnPlateau(server_optimizer, mode='min', patience=5, factor=0.5)
    history = []
    for epoch in range(epochs):
        client.train(); server.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for inputs, soft_targets, labels in tqdm(loader, desc=f"  {desc} epoch {epoch + 1}/{epochs}", leave=False):
            inputs = inputs.to(device)
            soft_targets = smooth_soft_labels(soft_targets.to(device), label_smoothing, Config.NUM_CLASSES)
            labels = labels.to(device)
            loss, outputs = distill_split_step(client, server, client_optimizer, server_optimizer, inputs,
                                               soft_targets)
            loss_sum += loss
            correct += outputs.argmax(1).eq(labels).sum().item()
            seen += labels.numel()
        train_loss = loss_sum / max(len(loader), 1)
        client_scheduler.step(train_loss); server_scheduler.step(train_loss)
        record = {'epoch': epoch + 1, 'distill_loss': train_loss,
                  'train_acc_augmented': 100.0 * correct / max(seen, 1)}
        if epoch_callback is not None:
            with RandomStateGuard():
                record.update(epoch_callback(epoch + 1, client, server))
        history.append(record)
    return history
