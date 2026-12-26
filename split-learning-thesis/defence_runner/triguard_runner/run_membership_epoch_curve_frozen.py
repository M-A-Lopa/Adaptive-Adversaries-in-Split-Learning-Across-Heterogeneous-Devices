import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(PROJECT_ROOT, 'config.py')):
    if os.path.dirname(PROJECT_ROOT) == PROJECT_ROOT:
        raise RuntimeError("config.py not found above this file")
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)
RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
for import_path in (RUNNER_DIR, os.path.join(PROJECT_ROOT, 'ablation'), PROJECT_ROOT):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

import torch

import run_membership_epoch_curve as curve
from all_defences.triguard_frozen_adapter import freeze_in_place, frozen_encoder_path

FROZEN_PREFIX = 'frozen_client'
build_unfrozen_split_models = curve.build_split_models
unfrozen_setting_name = curve.setting_name


def build_with_frozen_client(model, cut, dataset, device=None):
    client, server = build_unfrozen_split_models(model, cut, dataset, device=device)
    encoder_path = frozen_encoder_path()
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"TriGuard v2 pretrained client not found: {encoder_path}\n"
                                f"Copy it from the PC where run_triguard_freeze.py was run (same folder path), "
                                f"or run run_triguard_freeze.py for {dataset} {model} cut {cut} first.")
    state = torch.load(encoder_path, map_location=next(client.parameters()).device)
    print(f"  frozen pretrained client (as in TriGuard v2): {encoder_path}", flush=True)
    return freeze_in_place(client, state), server


def frozen_setting_name(weight_decay=0.0, label_smoothing=0.0, mixup_alpha=0.0):
    return f"{FROZEN_PREFIX}_{unfrozen_setting_name(weight_decay, label_smoothing, mixup_alpha)}"


def main():
    curve.build_split_models = build_with_frozen_client
    curve.setting_name = frozen_setting_name
    print("\n[frozen client] TriGuard v2 level-1 membership curve: client frozen from the public pretraining, only "
          "the server part learns from the member images; quick L is measured against the vanilla 'plain' run",
          flush=True)
    curve.main()


if __name__ == '__main__':
    main()
