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

import time
import argparse

import run_membership_selena_curve as selena_curve
import selena_regularized
from selena_defense import OFFICIAL_K, OFFICIAL_L


def main():
    parser = argparse.ArgumentParser(description="SELENA membership curve with weight decay and label smoothing added "
                                                 "to the self-distillation only (Split-AI sub-models unchanged); "
                                                 "logs accuracy, gap and quick membership attacks after every epoch")
    parser.add_argument('--K', type=int, default=OFFICIAL_K)
    parser.add_argument('--L', type=int, default=OFFICIAL_L)
    parser.add_argument('--sub-epochs', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=selena_curve.Config.EPOCHS)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--label-smoothing', type=float, default=0.0)
    parser.add_argument('--frozen-client', action='store_true')
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--target-size', type=int, default=None)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    weight_decay, label_smoothing = args.weight_decay, args.label_smoothing
    base_setting_name = selena_curve.setting_name

    def regularised_setting_name(frozen_client, total_models, excluded_per_member, sub_epochs):
        base = base_setting_name(frozen_client, total_models, excluded_per_member, sub_epochs)
        return f"{base}_wd{weight_decay:g}_ls{label_smoothing:g}"

    def regularised_distill(*call_args, **call_kwargs):
        return selena_regularized.distill_regularized(*call_args, weight_decay=weight_decay,
                                                       label_smoothing=label_smoothing, **call_kwargs)

    selena_curve.setting_name = regularised_setting_name
    selena_curve.distill = regularised_distill

    os.makedirs(selena_curve.curve.output_root(args.quick), exist_ok=True)
    device = selena_curve.get_device()
    started = time.time()
    for dataset in args.datasets:
        selena_curve.Config.DATASET = dataset
        raw = selena_curve.load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    selena_curve.run_one(args, raw, device, dataset, model, cut, seed)
    print(f"\n  finished in {(time.time() - started) / 60:.1f} min")


if __name__ == '__main__':
    main()
