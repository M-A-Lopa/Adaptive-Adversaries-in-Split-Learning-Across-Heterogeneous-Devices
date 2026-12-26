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

import re
import time
import argparse
import subprocess
from datetime import datetime

import pandas as pd

from config import Config
from util.split_env import get_device, load_raw_datasets
import run_membership_early_stop_shokri as early_stop
from membership_early_stop import full_setting_name

CURVE_RUNNER = os.path.join(RUNNER_DIR, 'run_membership_epoch_curve.py')
FROZEN_CURVE_RUNNER = os.path.join(RUNNER_DIR, 'run_membership_epoch_curve_frozen.py')
OUTPUT_NAME = 'membership_batch'
NEW_CURVES = [dict(frozen_client=False, mixup_alpha=1.0, weight_decay=1e-4),
              dict(frozen_client=False, mixup_alpha=2.0),
              dict(frozen_client=True, mixup_alpha=1.0),
              dict(frozen_client=True, mixup_alpha=1.0, weight_decay=1e-4),
              dict(frozen_client=True, mixup_alpha=2.0),
              dict(frozen_client=True, weight_decay=1e-4)]
SETTING_PATTERN = re.compile(r'^(?:(?P<frozen>frozen_client)_)?(?:plain|(?:wd(?P<wd>[0-9.e-]+))?_?'
                             r'(?:ls(?P<ls>[0-9.e-]+))?_?(?:mixup(?P<mixup>[0-9.e-]+))?)$')


def output_root():
    return os.path.join(Config.RESULTS_DIR, OUTPUT_NAME)


def progress(message):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(f"\n{line}", flush=True)
    with open(os.path.join(output_root(), 'batch_progress.txt'), 'a') as handle:
        handle.write(line + '\n')


def curve_dir(dataset, model, cut):
    return os.path.join(Config.RESULTS_DIR, early_stop.CURVE_NAME, dataset, model, f"cut{cut}")


def curve_command(settings, dataset, model, cut, seed):
    runner = FROZEN_CURVE_RUNNER if settings.get('frozen_client') else CURVE_RUNNER
    command = [sys.executable, runner, '--datasets', dataset, '--models', model, '--cuts', str(cut),
               '--seeds', str(seed)]
    for flag, key in (('--weight-decay', 'weight_decay'), ('--label-smoothing', 'label_smoothing'),
                      ('--mixup-alpha', 'mixup_alpha')):
        if settings.get(key):
            command += [flag, f"{settings[key]:g}"]
    return command


def run_new_curves(args):
    for dataset in args.datasets:
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    for settings in NEW_CURVES:
                        name = full_setting_name(settings.get('frozen_client', False),
                                                 settings.get('weight_decay', 0.0),
                                                 settings.get('label_smoothing', 0.0),
                                                 settings.get('mixup_alpha', 0.0))
                        if os.path.exists(os.path.join(curve_dir(dataset, model, cut), name, f"seed{seed}.csv")):
                            progress(f"curve {name} already done, skipped")
                            continue
                        progress(f"curve {name} started")
                        code = subprocess.call(curve_command(settings, dataset, model, cut, seed), cwd=PROJECT_ROOT)
                        progress(f"curve {name} finished (exit code {code})")


def parse_setting(name):
    match = SETTING_PATTERN.match(name)
    if not match:
        return None
    return dict(frozen_client=bool(match['frozen']), weight_decay=float(match['wd'] or 0.0),
                label_smoothing=float(match['ls'] or 0.0), mixup_alpha=float(match['mixup'] or 0.0))


def candidates(dataset, model, cut, seed):
    found = []
    folder = curve_dir(dataset, model, cut)
    if not os.path.isdir(folder):
        return found
    for name in sorted(os.listdir(folder)):
        settings = parse_setting(name)
        if settings is None or settings['label_smoothing']:
            continue
        table = early_stop.curve_table(False, dataset, model, cut, name, seed)
        stop_epoch = early_stop.first_usable_epoch(table)
        if stop_epoch is None:
            continue
        row = table[table['epoch'] == stop_epoch].iloc[0]
        found.append(dict(name=name, settings=settings, stop_epoch=stop_epoch,
                          quick_leakage=row.get('quick_leakage_score'), test_acc=row['test_acc'], gap=row['gap']))
    return sorted(found, key=lambda item: (item['quick_leakage'] if pd.notna(item['quick_leakage']) else 9.0))


def run_real_shokri(args):
    device = get_device()
    for dataset in args.datasets:
        Config.DATASET = dataset
        raw = load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    found = candidates(dataset, model, cut, seed)
                    progress(f"{len(found)} early-stopping candidates for real Shokri: " +
                             ', '.join(f"{item['name']}@{item['stop_epoch']}" for item in found))
                    for item in found:
                        progress(f"Shokri ({args.shadows} shadows) on {item['name']} stopped at epoch "
                                 f"{item['stop_epoch']} started")
                        result = early_stop.run_one(raw, device, dataset, model, cut, seed,
                                                    stop_epoch=item['stop_epoch'], shadows=args.shadows,
                                                    **item['settings'])
                        verdict = (result or {}).get('verdict')
                        progress(f"Shokri ({args.shadows} shadows) on {item['name']}: verdict {verdict}, L "
                                 f"{(result or {}).get('leakage_score')}, test acc {(result or {}).get('test_acc')}")
                        early_stop.write_summary(False)
                        if args.confirm_shadows and verdict in (early_stop.SUCCESS, early_stop.LENIENT) and \
                                (result or {}).get('usable'):
                            progress(f"confirming {item['name']} with {args.confirm_shadows} shadows")
                            confirmed = early_stop.run_one(raw, device, dataset, model, cut, seed,
                                                           stop_epoch=item['stop_epoch'],
                                                           shadows=args.confirm_shadows, **item['settings'])
                            progress(f"confirmation of {item['name']}: verdict {(confirmed or {}).get('verdict')}, "
                                     f"L {(confirmed or {}).get('leakage_score')}")
                            early_stop.write_summary(False)


def main():
    parser = argparse.ArgumentParser(description="One long membership batch: (1) new epoch curves for "
                                                 "regulariser combinations on vanilla SL and the TriGuard v2 frozen "
                                                 "client, (2) the real Shokri attack on every early-stopping "
                                                 "candidate at its first epoch with usable accuracy, (3) automatic "
                                                 "100-shadow confirmation of anything that passes")
    parser.add_argument('--phases', nargs='+', default=['curves', 'shokri'], choices=['curves', 'shokri'])
    parser.add_argument('--shadows', type=int, default=25)
    parser.add_argument('--confirm-shadows', type=int, default=100, help='0 = no automatic confirmation')
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = parser.parse_args()
    os.makedirs(output_root(), exist_ok=True)
    started = time.time()
    progress(f"batch started: phases {args.phases}")
    if 'curves' in args.phases:
        run_new_curves(args)
    if 'shokri' in args.phases:
        run_real_shokri(args)
    progress(f"batch finished in {(time.time() - started) / 3600:.1f} h")


if __name__ == '__main__':
    main()
