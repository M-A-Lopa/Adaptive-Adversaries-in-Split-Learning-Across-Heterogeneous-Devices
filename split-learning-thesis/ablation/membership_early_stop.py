import os

import torch

from config import Config
from membership_regularisation import train_with_epoch_callback, setting_name

FROZEN_PREFIX = 'frozen_client'


def full_setting_name(frozen_client, weight_decay=0.0, label_smoothing=0.0, mixup_alpha=0.0):
    name = setting_name(weight_decay, label_smoothing, mixup_alpha)
    return f"{FROZEN_PREFIX}_{name}" if frozen_client else name


def load_frozen_client_state(device):
    from all_defences.triguard_frozen_adapter import frozen_encoder_path
    path = frozen_encoder_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"TriGuard v2 pretrained client not found: {path}")
    return torch.load(path, map_location=device), path


def make_train_fn(frozen_client=False, weight_decay=0.0, label_smoothing=0.0, mixup_alpha=0.0):
    def train_fn(client, server, train_loader, epochs, device, desc):
        if frozen_client:
            from all_defences.triguard_frozen_adapter import freeze_in_place
            state, _ = load_frozen_client_state(device)
            freeze_in_place(client, state)
        return train_with_epoch_callback(client, server, train_loader, epochs, device,
                                         lambda epoch, trained_client, trained_server: {'epoch': epoch},
                                         weight_decay=weight_decay, label_smoothing=label_smoothing,
                                         mixup_alpha=mixup_alpha, lr=Config.LEARNING_RATE, desc=desc)
    return train_fn
