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

import json
import time
import argparse
import traceback

import pandas as pd
import torch

from config import Config
from util.split_env import get_device, load_raw_datasets
from all_attacks.shokri_membership_attack import PAPER_TARGET_SIZE
import run_membership_early_stop_shokri as early_stop
from membership_early_stop import FROZEN_PREFIX
from selena_output_defense import (ModelCacheShokri, make_selena_train_fn, predict_fn_for, OUTPUT_STEPS,
                                   OFFICIAL_K, OFFICIAL_L)

OUTPUT_NAME = 'membership_selena_shokri'
CACHE_NAME = 'mia_selena'
QUICK_SETTINGS = dict(target_size=500, shadows=2, epochs=1, K=3, L=1)


def output_root(quick):
    return os.path.join(Config.RESULTS_DIR, OUTPUT_NAME + ('_quick' if quick else ''))


def setting_name(frozen_client, total_models, excluded_per_member, epochs, mixup_alpha):
    name = f"selena_K{total_models}_L{excluded_per_member}_ep{epochs}" + (f"_mixup{mixup_alpha:g}" if mixup_alpha
                                                                           else "")
    return f"{FROZEN_PREFIX}_{name}" if frozen_client else name


def run_setting(args, raw, device, dataset, model, cut, seed):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    quick = args.quick
    target_size = QUICK_SETTINGS['target_size'] if quick else (args.target_size or PAPER_TARGET_SIZE[dataset])
    shadows = QUICK_SETTINGS['shadows'] if quick else args.shadows
    epochs = QUICK_SETTINGS['epochs'] if quick else args.epochs
    total_models = QUICK_SETTINGS['K'] if quick else args.K
    excluded_per_member = QUICK_SETTINGS['L'] if quick else args.L
    setting = setting_name(args.frozen_client, total_models, excluded_per_member, epochs, args.mixup_alpha)
    stem = f"{model.lower()}_cut{cut}_{dataset}_{setting}_N{target_size}_seed{seed}"
    cache_root = os.path.join(Config.SAVE_DIR, CACHE_NAME + ('_quick' if quick else ''))
    model_cache_dir = os.path.join(cache_root, stem, 'models')
    baseline_auc, baseline_accuracy = early_stop.baseline(quick, dataset, model, cut, seed)
    train_fn = make_selena_train_fn(raw, total_models, excluded_per_member, args.sub_epochs or epochs,
                                    args.frozen_client, args.mixup_alpha)
    results = []
    for output_step in args.outputs:
        result_path = os.path.join(output_root(quick), dataset, model, f"cut{cut}", setting, output_step,
                                   f"shadows{shadows}", f"seed{seed}.json")
        previous = early_stop.load_json(result_path)
        if previous and 'error' not in previous:
            print(f"  [resume] {setting} | output {output_step} | {shadows} shadows | seed {seed}: already done",
                  flush=True)
            results.append(previous)
            continue
        print(f"\n{'#' * 78}\n#   real Shokri vs SELENA | {dataset} | {model} | cut {cut} | {setting} | output "
              f"{output_step} | {shadows} shadows | seed {seed}\n{'#' * 78}", flush=True)
        started = time.time()
        result = {'dataset': dataset, 'model': model, 'cut': cut, 'seed': seed, 'setting': setting,
                  'output_step': output_step, 'frozen_client': args.frozen_client, 'K': total_models,
                  'L': excluded_per_member, 'epochs': epochs, 'mixup_alpha': args.mixup_alpha, 'shadows': shadows,
                  'target_size': target_size, 'attacker_knows_defence': True,
                  'baseline_shokri_auc': baseline_auc, 'baseline_test_acc': baseline_accuracy}
        try:
            shokri = ModelCacheShokri(model, cut, dataset, raw, device, target_size=target_size,
                                      num_shadows=shadows, epochs=epochs, seed=seed,
                                      cache_dir=os.path.join(cache_root, stem, output_step),
                                      model_cache_dir=model_cache_dir, tag=f"selena_{output_step}",
                                      train_fn=train_fn, predict_fn=predict_fn_for(output_step, dataset, seed))
            shokri.train_target()
            shokri.build_attack_dataset()
            shokri.train_attack_models()
            attack = shokri.evaluate()
            verdict, leakage, reason = early_stop.judge(baseline_auc, attack['mia_auc'])
            result.update({'shokri': attack, 'test_acc': attack['target_nonmember_acc'],
                           'member_acc': attack['target_train_acc'], 'gap': attack['generalization_gap'],
                           'accuracy_drop': None if baseline_accuracy is None else
                           baseline_accuracy - attack['target_nonmember_acc'],
                           'shokri_auc': attack['mia_auc'], 'leakage_score': leakage, 'verdict': verdict,
                           'reason': reason})
            result['usable'] = None if result['accuracy_drop'] is None else \
                bool(result['accuracy_drop'] <= early_stop.USABLE_DROP)
            print(f"\n  {setting} | output {output_step}: test {result['test_acc']:.2f}% | gap {result['gap']:.2f} | "
                  f"Shokri AUC {attack['mia_auc']:.4f} | {reason}", flush=True)
        except Exception:
            result['error'] = traceback.format_exc()
            print(result['error'])
        result['seconds'] = round(time.time() - started)
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        with open(result_path, 'w') as handle:
            json.dump(result, handle, indent=2)
        results.append(result)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def write_summary(quick):
    rows = []
    for folder, _, files in os.walk(output_root(quick)):
        for file_name in files:
            if file_name.startswith('seed') and file_name.endswith('.json'):
                run = early_stop.load_json(os.path.join(folder, file_name))
                if run:
                    rows.append({key: run.get(key) for key in (
                        'dataset', 'model', 'cut', 'seed', 'setting', 'output_step', 'shadows', 'test_acc',
                        'baseline_test_acc', 'accuracy_drop', 'usable', 'gap', 'shokri_auc', 'baseline_shokri_auc',
                        'leakage_score', 'verdict', 'seconds')})
                    rows[-1]['error'] = 'yes' if run.get('error') else ''
    if not rows:
        print("  nothing to summarise yet")
        return
    table = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut', 'leakage_score'], na_position='last')
    path = os.path.join(output_root(quick), 'membership_selena_shokri_runs.csv')
    try:
        table.to_csv(path, index=False)
        print(f"\n  SELENA Shokri summary -> {path}")
    except PermissionError:
        print(f"\n  [warning] could not write {path}: close it in Excel and run with --summary again")
    for row in table.to_dict('records'):
        print(f"  {row['setting']} | output {row['output_step']} | test {row['test_acc']} | gap {row['gap']} | "
              f"Shokri AUC {row['shokri_auc']} | L {row['leakage_score']} | {row['verdict']}")


def main():
    parser = argparse.ArgumentParser(description="Real Shokri attack (attacker knows the defence: shadows are "
                                                 "trained with SELENA too) on SELENA, optionally with mixup and the "
                                                 "TriGuard v2 frozen client; the target and shadow models are trained "
                                                 "once and attacked under each output step")
    parser.add_argument('--outputs', nargs='+', default=list(OUTPUT_STEPS), choices=OUTPUT_STEPS)
    parser.add_argument('--mixup-alpha', type=float, default=2.0)
    parser.add_argument('--frozen-client', action='store_true')
    parser.add_argument('--K', type=int, default=OFFICIAL_K)
    parser.add_argument('--L', type=int, default=OFFICIAL_L)
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS)
    parser.add_argument('--sub-epochs', type=int, default=None)
    parser.add_argument('--shadows', type=int, default=10)
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--target-size', type=int, default=None)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    os.makedirs(output_root(args.quick), exist_ok=True)
    if args.summary:
        write_summary(args.quick)
        return
    device = get_device()
    started = time.time()
    for dataset in args.datasets:
        Config.DATASET = dataset
        raw = load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    run_setting(args, raw, device, dataset, model, cut, seed)
                    write_summary(args.quick)
    print(f"\n  finished in {(time.time() - started) / 3600:.1f} h")


if __name__ == '__main__':
    main()
