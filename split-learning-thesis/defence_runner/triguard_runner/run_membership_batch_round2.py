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
import subprocess

import run_membership_batch as batch

DP_RUNNER = os.path.join(RUNNER_DIR, 'run_membership_dp_fixed_bn_curve.py')
SELENA_RUNNER = os.path.join(RUNNER_DIR, 'run_membership_selena_curve.py')
MIXUP_CURVES = [dict(frozen_client=False, mixup_alpha=4.0), dict(frozen_client=False, mixup_alpha=8.0),
                dict(frozen_client=True, mixup_alpha=4.0), dict(frozen_client=True, mixup_alpha=8.0)]
DP_STEPS = [('DP sanity check: fixed public BatchNorm statistics, no clipping, no noise', []),
            ('DP clipping only (clip 1, 3, 10)', ['--clips', '1', '3', '10']),
            ('DP clipping + noise at epsilon 8 (clip 1, 3, 10)', ['--clips', '1', '3', '10', '--epsilons', '8']),
            ('DP clipping + noise at epsilon 8 + mixup 2.0 (clip 1, 3, 10)',
             ['--clips', '1', '3', '10', '--epsilons', '8', '--mixup-alpha', '2'])]
SELENA_STEPS = [('SELENA on vanilla split learning', []),
                ('SELENA on the TriGuard v2 frozen client', ['--frozen-client'])]


def scope(args):
    return ['--datasets', *args.datasets, '--models', *args.models, '--cuts', *map(str, args.cuts),
            '--seeds', *map(str, args.seeds)]


def run_step(label, command):
    batch.progress(f"{label} started")
    code = subprocess.call(command, cwd=batch.PROJECT_ROOT)
    batch.progress(f"{label} finished (exit code {code})")


def run_mixup_curves(args):
    for dataset in args.datasets:
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    for settings in MIXUP_CURVES:
                        name = batch.full_setting_name(settings['frozen_client'], 0.0, 0.0, settings['mixup_alpha'])
                        if os.path.exists(os.path.join(batch.curve_dir(dataset, model, cut), name,
                                                       f"seed{seed}.csv")):
                            batch.progress(f"curve {name} already done, skipped")
                            continue
                        run_step(f"curve {name}", batch.curve_command(settings, dataset, model, cut, seed))


def run_dp_curves(args):
    for label, extra in DP_STEPS:
        run_step(label, [sys.executable, DP_RUNNER, '--lrs', f"{args.dp_lr:g}", '--batch-size', str(args.dp_batch),
                         *extra, *scope(args)])


def run_selena_curves(args):
    for label, extra in SELENA_STEPS:
        run_step(label, [sys.executable, SELENA_RUNNER, '--K', str(args.selena_k), '--L', str(args.selena_l),
                         *extra, *scope(args)])


def main():
    parser = argparse.ArgumentParser(description="Membership round 2: mixup 4 / 8 curves, DP with BatchNorm "
                                                 "statistics fixed from public CIFAR-100 (sanity, clipping, noise, "
                                                 "noise + mixup), SELENA curves, then real Shokri on every "
                                                 "early-stopping candidate that has not been attacked yet")
    parser.add_argument('--phases', nargs='+', default=['mixup', 'dp', 'selena', 'shokri'],
                        choices=['mixup', 'dp', 'selena', 'shokri'])
    parser.add_argument('--dp-lr', type=float, default=5e-4)
    parser.add_argument('--dp-batch', type=int, default=256)
    parser.add_argument('--selena-k', type=int, default=25)
    parser.add_argument('--selena-l', type=int, default=10)
    parser.add_argument('--shadows', type=int, default=25)
    parser.add_argument('--confirm-shadows', type=int, default=100, help='0 = no automatic confirmation')
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = parser.parse_args()
    os.makedirs(batch.output_root(), exist_ok=True)
    started = time.time()
    batch.progress(f"round 2 started: phases {args.phases}")
    if 'mixup' in args.phases:
        run_mixup_curves(args)
    if 'dp' in args.phases:
        run_dp_curves(args)
    if 'selena' in args.phases:
        run_selena_curves(args)
    if 'shokri' in args.phases:
        batch.run_real_shokri(args)
    batch.progress(f"round 2 finished in {(time.time() - started) / 3600:.1f} h")


if __name__ == '__main__':
    main()
