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
from util import threshold_rule as rules
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_TARGET_SIZE
from membership_early_stop import make_train_fn, full_setting_name

OUTPUT_NAME = 'membership_early_stop_shokri'
CURVE_NAME = 'membership_epoch_curve'
BASELINE_NAME = 'membership_shokri100_lira_3seeds'
CACHE_NAME = 'mia_early_stop'
FLOOR = 0.5
USABLE_DROP = 5.0
QUICK_SETTINGS = dict(target_size=500, shadows=2)
SUCCESS, LENIENT, FAILED, NOT_APPLICABLE = "SUCCESS", "LENIENT", "FAILED", "N/A"


def output_root(quick):
    return os.path.join(Config.RESULTS_DIR, OUTPUT_NAME + ('_quick' if quick else ''))


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            return json.load(handle)
    except Exception:
        return None


def curve_table(quick, dataset, model, cut, setting, seed):
    path = os.path.join(Config.RESULTS_DIR, CURVE_NAME + ('_quick' if quick else ''), dataset, model, f"cut{cut}",
                        setting, f"seed{seed}.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def first_usable_epoch(table):
    if table is None or 'accuracy_ok' not in table:
        return None
    usable = table[table['accuracy_ok'].fillna(False).astype(bool)]
    return int(usable['epoch'].iloc[0]) if len(usable) else None


def baseline(quick, dataset, model, cut, seed):
    result = load_json(os.path.join(Config.RESULTS_DIR, BASELINE_NAME + ('_quick' if quick else ''), dataset, model,
                                    f"cut{cut}", f"seed{seed}.json")) or {}
    shokri = result.get('shokri') or {}
    return rules._num(shokri.get('mia_auc')), rules._num(shokri.get('target_nonmember_acc'))


def judge(baseline_auc, defended_auc):
    if baseline_auc is None or defended_auc is None:
        return NOT_APPLICABLE, None, "result missing"
    if not rules.attack_valid(baseline_auc, FLOOR, 'auc'):
        return NOT_APPLICABLE, None, f"attack does not work without a defence (AUC {baseline_auc:.4f})"
    leakage = rules.leakage_score(defended_auc, FLOOR, baseline_auc)
    change = f"AUC {baseline_auc:.4f} -> {defended_auc:.4f} (floor {FLOOR}), L = {leakage:.3f}"
    if leakage <= rules.SUCCESS_MARGIN:
        return SUCCESS, leakage, f"{change} <= {rules.SUCCESS_MARGIN}: defended"
    if leakage <= rules.LENIENT_MARGIN:
        return LENIENT, leakage, f"{change} <= {rules.LENIENT_MARGIN}: defended (lenient)"
    return FAILED, leakage, f"{change} > {rules.LENIENT_MARGIN}: still leaks"


def run_one(raw, device, dataset, model, cut, seed, frozen_client=False, weight_decay=0.0, label_smoothing=0.0,
            mixup_alpha=0.0, stop_epoch=None, shadows=25, quick=False, resume=True, target_size=None):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    setting = full_setting_name(frozen_client, weight_decay, label_smoothing, mixup_alpha)
    target_size = QUICK_SETTINGS['target_size'] if quick else (target_size or PAPER_TARGET_SIZE[dataset])
    shadows = QUICK_SETTINGS['shadows'] if quick else shadows
    curve = curve_table(quick, dataset, model, cut, setting, seed)
    if stop_epoch is None:
        stop_epoch = first_usable_epoch(curve)
        if stop_epoch is None:
            print(f"  [skip] {setting}: no curve with an epoch at usable accuracy for {dataset} {model} cut {cut} "
                  f"seed {seed} (run the epoch-curve runner for this setting first)", flush=True)
            return None
    result_path = os.path.join(output_root(quick), dataset, model, f"cut{cut}", f"{setting}_ep{stop_epoch}",
                               f"shadows{shadows}", f"seed{seed}.json")
    previous = load_json(result_path)
    if resume and previous and 'error' not in previous:
        print(f"  [resume] {setting} stopped at epoch {stop_epoch}, {shadows} shadows, seed {seed}: already done",
              flush=True)
        return previous
    cache_dir = os.path.join(Config.SAVE_DIR, CACHE_NAME + ('_quick' if quick else ''),
                             f"{model.lower()}_cut{cut}_{dataset}_{setting}_N{target_size}_ep{stop_epoch}_seed{seed}")
    curve_row = curve[curve['epoch'] == stop_epoch].iloc[0].to_dict() if curve is not None and \
        (curve['epoch'] == stop_epoch).any() else {}
    baseline_auc, baseline_accuracy = baseline(quick, dataset, model, cut, seed)
    print(f"\n{'#' * 78}\n#   real Shokri vs early stopping | {dataset} | {model} | cut {cut} | {setting} | stop at "
          f"epoch {stop_epoch} | {shadows} shadows | seed {seed}\n{'#' * 78}", flush=True)
    started = time.time()
    result = {'dataset': dataset, 'model': model, 'cut': cut, 'seed': seed, 'setting': setting,
              'frozen_client': frozen_client, 'weight_decay': weight_decay, 'label_smoothing': label_smoothing,
              'mixup_alpha': mixup_alpha, 'stop_epoch': stop_epoch, 'shadows': shadows, 'target_size': target_size,
              'attacker_knows_defence': True, 'curve_test_acc': curve_row.get('test_acc'),
              'curve_gap': curve_row.get('gap'), 'curve_quick_leakage_score': curve_row.get('quick_leakage_score'),
              'baseline_shokri_auc': baseline_auc, 'baseline_test_acc': baseline_accuracy, 'cache': cache_dir}
    try:
        shokri = ShokriMembershipInference(model, cut, dataset, raw, device, target_size=target_size,
                                           num_shadows=shadows, epochs=stop_epoch, seed=seed, cache_dir=cache_dir,
                                           tag=f"early_stop_{setting}",
                                           train_fn=make_train_fn(frozen_client, weight_decay, label_smoothing,
                                                                  mixup_alpha))
        shokri.train_target()
        shokri.build_attack_dataset()
        shokri.train_attack_models()
        attack = shokri.evaluate()
        result['shokri'] = attack
        verdict, leakage, reason = judge(baseline_auc, attack['mia_auc'])
        result.update({'test_acc': attack['target_nonmember_acc'], 'member_acc': attack['target_train_acc'],
                       'gap': attack['generalization_gap'],
                       'accuracy_drop': None if baseline_accuracy is None else
                       baseline_accuracy - attack['target_nonmember_acc'],
                       'shokri_auc': attack['mia_auc'], 'leakage_score': leakage, 'verdict': verdict,
                       'reason': reason})
        result['usable'] = None if result['accuracy_drop'] is None else bool(result['accuracy_drop'] <= USABLE_DROP)
        print(f"\n  {setting} @ epoch {stop_epoch}: test {result['test_acc']:.2f}% (drop "
              f"{result['accuracy_drop'] if result['accuracy_drop'] is None else round(result['accuracy_drop'], 2)})"
              f" | Shokri AUC {attack['mia_auc']:.4f} | {reason}", flush=True)
    except Exception:
        result['error'] = traceback.format_exc()
        print(result['error'])
    result['seconds'] = round(time.time() - started)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w') as handle:
        json.dump(result, handle, indent=2)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def write_summary(quick):
    rows = []
    for folder, _, files in os.walk(output_root(quick)):
        for file_name in files:
            if file_name.startswith('seed') and file_name.endswith('.json'):
                run = load_json(os.path.join(folder, file_name))
                if run:
                    rows.append({key: run.get(key) for key in (
                        'dataset', 'model', 'cut', 'seed', 'setting', 'frozen_client', 'stop_epoch', 'shadows',
                        'test_acc', 'baseline_test_acc', 'accuracy_drop', 'usable', 'gap', 'shokri_auc',
                        'baseline_shokri_auc', 'leakage_score', 'verdict', 'curve_quick_leakage_score', 'seconds')})
                    rows[-1]['error'] = 'yes' if run.get('error') else ''
    if not rows:
        print("  nothing to summarise yet")
        return None
    table = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut', 'leakage_score'], na_position='last')
    path = os.path.join(output_root(quick), 'membership_early_stop_shokri_runs.csv')
    try:
        table.to_csv(path, index=False)
        print(f"\n  real Shokri summary -> {path}")
    except PermissionError:
        print(f"\n  [warning] could not write {path}: close it in Excel and run with --summary again")
    return table


def main():
    parser = argparse.ArgumentParser(description="Real Shokri attack (attacker knows the defence) on early-stopped "
                                                 "targets, optionally with weight decay / label smoothing / mixup "
                                                 "and the TriGuard v2 frozen client")
    parser.add_argument('--frozen-client', action='store_true')
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--label-smoothing', type=float, default=0.0)
    parser.add_argument('--mixup-alpha', type=float, default=0.0)
    parser.add_argument('--stop-epoch', type=int, default=None,
                        help='default: the first epoch with usable accuracy in the matching epoch curve')
    parser.add_argument('--shadows', type=int, default=25)
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    os.makedirs(output_root(args.quick), exist_ok=True)
    if args.summary:
        write_summary(args.quick)
        return
    device = get_device()
    for dataset in args.datasets:
        Config.DATASET = dataset
        raw = load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    run_one(raw, device, dataset, model, cut, seed, args.frozen_client, args.weight_decay,
                            args.label_smoothing, args.mixup_alpha, args.stop_epoch, args.shadows, args.quick)
                    write_summary(args.quick)


if __name__ == '__main__':
    main()
