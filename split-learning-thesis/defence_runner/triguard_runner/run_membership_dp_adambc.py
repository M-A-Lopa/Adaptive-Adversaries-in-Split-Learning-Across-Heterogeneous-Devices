import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(PROJECT_ROOT, 'config.py')):
    if os.path.dirname(PROJECT_ROOT) == PROJECT_ROOT:
        raise RuntimeError("config.py not found above this file")
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)
for import_path in (os.path.join(PROJECT_ROOT, 'ablation'), PROJECT_ROOT):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

import json
import time
import argparse
import traceback

import pandas as pd
import torch

from config import Config
from util.split_env import get_device, load_raw_datasets, make_loader, evaluate_accuracy
from util import threshold_rule as rules
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_NUM_SHADOWS, PAPER_TARGET_SIZE
from all_attacks.lira_attack import LiRAAttack, LIRA_PAPER_MODELS, MAIN_VARIANT
from dp_adambc_defense import make_train_fn, noise_multiplier_for, spent_epsilon, OFFICIAL_SETTINGS, DEFAULT_MICROBATCH

OUTPUT_NAME = 'membership_dp_adambc'
BASELINE_NAME = 'membership_shokri100_lira_3seeds'
CACHE_NAME = 'mia_dp_adambc'
FLOOR = 0.5
USABLE_DROP = 5.0
QUICK_SETTINGS = dict(target_size=500, shadows=2, lira_models=4, epochs=1, batch_size=64)
EPSILONS = [1.0, 3.0, 8.0]
SUCCESS, LENIENT, FAILED, NOT_APPLICABLE = "SUCCESS", "LENIENT", "FAILED", "N/A"
ATTACK_KEYS = {'shokri': ('shokri', 'mia_auc', 'mia_tpr_at_0.1fpr', 'mia_tpr_at_1fpr'),
               'lira': ('lira', f'{MAIN_VARIANT}_auc', f'{MAIN_VARIANT}_tpr_at_0.1fpr', f'{MAIN_VARIANT}_tpr_at_1fpr')}


def output_root(quick):
    return os.path.join(Config.RESULTS_DIR, OUTPUT_NAME + ('_quick' if quick else ''))


def baseline_root(quick):
    return os.path.join(Config.RESULTS_DIR, BASELINE_NAME + ('_quick' if quick else ''))


def model_stem(model, cut, dataset):
    return f"{model.lower()}_cut{cut}_{dataset}"


def setting_name(epsilon):
    return f"eps{float(epsilon):g}"


def save_csv(table, path):
    try:
        table.to_csv(path, index=False)
        return True
    except PermissionError:
        print(f"\n  [warning] could not write {path}: the file is open in another program (for example Excel). "
              f"Results are saved; close the file and run with --summary to rebuild the tables.", flush=True)
        return False


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            return json.load(handle)
    except Exception:
        return None


def run_one(args, raw, device, dataset, model, cut, seed, epsilon):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    quick = args.quick
    target_size = QUICK_SETTINGS['target_size'] if quick else (args.target_size or PAPER_TARGET_SIZE[dataset])
    shadow_count = QUICK_SETTINGS['shadows'] if quick else (
        args.shadows_cifar if dataset == 'CIFAR10' else args.shadows_mnist)
    lira_count = QUICK_SETTINGS['lira_models'] if quick else (
        args.lira_cifar if dataset == 'CIFAR10' else args.lira_mnist)
    epochs = QUICK_SETTINGS['epochs'] if quick else args.epochs
    batch_size = QUICK_SETTINGS['batch_size'] if quick else args.batch_size
    setting = setting_name(epsilon)
    cache_root = os.path.join(Config.SAVE_DIR, CACHE_NAME + ('_quick' if quick else ''))
    cache_dir = os.path.join(cache_root, f"{model_stem(model, cut, dataset)}_dpadambc_{setting}_b{batch_size}"
                                         f"_lr{args.lr:g}_c{args.clip:g}_g{args.gamma:g}_N{target_size}"
                                         f"_ep{epochs}_seed{seed}")
    result_path = os.path.join(output_root(quick), dataset, model, f"cut{cut}", setting, f"seed{seed}.json")
    previous = load_json(result_path) or {}
    if args.resume and previous and 'error' not in previous and all(a in previous for a in args.attacks):
        print(f"  [resume] {dataset} {model} cut {cut} {setting} seed {seed} already done")
        return previous
    started = time.time()
    steps_per_epoch = target_size // batch_size
    noise_multiplier = noise_multiplier_for(float(epsilon), steps_per_epoch, int(epochs))
    result = {'dataset': dataset, 'model': model, 'cut': cut, 'seed': seed, 'target_epsilon': float(epsilon),
              'delta': OFFICIAL_SETTINGS['delta'], 'noise_multiplier': noise_multiplier,
              'epsilon_spent': spent_epsilon(noise_multiplier, batch_size / target_size, epochs * steps_per_epoch),
              'epsilon_is_formal': False, 'batch_size': batch_size, 'lr': args.lr, 'clip': args.clip,
              'gamma': args.gamma, 'private_part': 'client+server', 'target_size': target_size, 'epochs': epochs,
              'cache': cache_dir, 'defence': 'dp_adambc', 'attacker_knows_defence': True}
    for attack_name in ('shokri', 'lira'):
        if attack_name not in args.attacks and isinstance(previous.get(attack_name), dict):
            result[attack_name] = previous[attack_name]
    try:
        shokri = ShokriMembershipInference(model, cut, dataset, raw, device, target_size=target_size,
                                           num_shadows=shadow_count, epochs=epochs, seed=seed, cache_dir=cache_dir,
                                           tag=f'dp_adambc_{setting}',
                                           train_fn=make_train_fn(epsilon, batch_size=batch_size, lr=args.lr,
                                                                  clip=args.clip, eps_root=args.gamma,
                                                                  microbatch=args.microbatch))
        client, server = shokri.train_target()
        member_loader = make_loader(raw['train_plain'], shokri.splits['target_in'], batch_size=256)
        nonmember_loader = make_loader(raw['train_plain'], shokri.splits['target_out'], batch_size=256)
        result['target_member_acc'] = evaluate_accuracy(client, server, member_loader, device)
        result['target_nonmember_acc'] = evaluate_accuracy(client, server, nonmember_loader, device)
        print(f"  DP-AdamBC target ({setting}): members {result['target_member_acc']:.2f}% / non-members "
              f"{result['target_nonmember_acc']:.2f}%", flush=True)
        if 'shokri' in args.attacks:
            shokri.build_attack_dataset()
            shokri.train_attack_models()
            result['shokri'] = shokri.evaluate()
        if 'lira' in args.attacks:
            lira = LiRAAttack(shokri, num_models=lira_count)
            result['lira'] = lira.run()
            lira.plot(os.path.join(output_root(quick), 'images',
                                   f"lira_roc_{model_stem(model, cut, dataset)}_{setting}_seed{seed}.png"),
                      f"LiRA vs DP-AdamBC {setting} | {model} cut {cut} {dataset} | seed {seed} | {lira_count} models")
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


def judge(baseline_auc, defended_auc):
    baseline_auc, defended_auc = rules._num(baseline_auc), rules._num(defended_auc)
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


def difference(first, second):
    return (first - second) if (first is not None and second is not None) else None


def write_summary(quick):
    rows = []
    for folder, _, files in os.walk(output_root(quick)):
        for file_name in files:
            if not (file_name.startswith('seed') and file_name.endswith('.json')):
                continue
            run = load_json(os.path.join(folder, file_name))
            if not run:
                continue
            baseline = load_json(os.path.join(baseline_root(quick), run['dataset'], run['model'], f"cut{run['cut']}",
                                              f"seed{run['seed']}.json")) or {}
            baseline_shokri = baseline.get('shokri') or {}
            accuracy_before = rules._num(baseline_shokri.get('target_nonmember_acc'))
            accuracy_after = rules._num(run.get('target_nonmember_acc'))
            member_before = rules._num(baseline_shokri.get('target_train_acc'))
            member_after = rules._num(run.get('target_member_acc'))
            row = {'dataset': run['dataset'], 'model': run['model'], 'cut': run['cut'],
                   'target_epsilon': run.get('target_epsilon'), 'epsilon_spent': run.get('epsilon_spent'),
                   'epsilon_is_formal': run.get('epsilon_is_formal'), 'noise_multiplier': run.get('noise_multiplier'),
                   'seed': run['seed'],
                   'attacker_knows_defence': run.get('attacker_knows_defence'),
                   'acc_no_defence': accuracy_before, 'acc_with_dp_adambc': accuracy_after,
                   'accuracy_drop': difference(accuracy_before, accuracy_after),
                   'member_acc_no_defence': member_before, 'member_acc_with_dp_adambc': member_after,
                   'gap_no_defence': difference(member_before, accuracy_before),
                   'gap_with_dp_adambc': difference(member_after, accuracy_after)}
            row['usable'] = None if row['accuracy_drop'] is None else bool(row['accuracy_drop'] <= USABLE_DROP)
            for attack_name, (section, auc_key, tpr01_key, tpr1_key) in ATTACK_KEYS.items():
                before, after = baseline.get(section) or {}, run.get(section) or {}
                verdict, leakage, reason = judge(before.get(auc_key), after.get(auc_key)) if after \
                    else (None, None, 'not run yet')
                row.update({f'{attack_name}_auc_no_defence': rules._num(before.get(auc_key)),
                            f'{attack_name}_auc_with_dp_adambc': rules._num(after.get(auc_key)),
                            f'{attack_name}_tpr0.1_no_defence': rules._num(before.get(tpr01_key)),
                            f'{attack_name}_tpr0.1_with_dp_adambc': rules._num(after.get(tpr01_key)),
                            f'{attack_name}_tpr1_no_defence': rules._num(before.get(tpr1_key)),
                            f'{attack_name}_tpr1_with_dp_adambc': rules._num(after.get(tpr1_key)),
                            f'{attack_name}_leakage_score': leakage, f'{attack_name}_verdict': verdict,
                            f'{attack_name}_reason': reason})
            row['error'] = 'yes' if run.get('error') else ''
            rows.append(row)
    if not rows:
        print("  nothing to summarise yet")
        return
    table = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut', 'target_epsilon', 'seed'])
    summary_path = os.path.join(output_root(quick), 'membership_dp_adambc_runs.csv')
    if not save_csv(table, summary_path):
        return
    print(f"\n  runs -> {summary_path}")

    def shown(number, style='.4f'):
        return '-' if number is None or pd.isna(number) else f"{number:{style}}"

    for row in table.to_dict('records'):
        setting = setting_name(row['target_epsilon'])
        print(f"  {row['dataset']:8s} {row['model']:10s} cut {row['cut']} | {setting} | seed {row['seed']} | "
              f"Shokri AUC {shown(row['shokri_auc_no_defence'])} -> {shown(row['shokri_auc_with_dp_adambc'])} "
              f"{row['shokri_verdict'] or '-'} | LiRA AUC {shown(row['lira_auc_no_defence'])} -> "
              f"{shown(row['lira_auc_with_dp_adambc'])} {row['lira_verdict'] or '-'} | acc "
              f"{shown(row['acc_no_defence'], '.2f')} -> {shown(row['acc_with_dp_adambc'], '.2f')}")


def main():
    parser = argparse.ArgumentParser(description="Membership defence component test: vanilla split learning trained "
                                                 "with DP-AdamBC (official bias-corrected DP-Adam, client + server "
                                                 "clipped together per example), judged by Shokri and LiRA with an "
                                                 "attacker whose shadow / LiRA models are also trained with "
                                                 "DP-AdamBC. BatchNorm is kept, so epsilon is nominal.")
    parser.add_argument('--epsilons', type=float, nargs='+', default=EPSILONS)
    parser.add_argument('--batch-size', type=int, default=OFFICIAL_SETTINGS['batch_size'])
    parser.add_argument('--lr', type=float, default=OFFICIAL_SETTINGS['lr'])
    parser.add_argument('--clip', type=float, default=OFFICIAL_SETTINGS['clip'])
    parser.add_argument('--gamma', type=float, default=OFFICIAL_SETTINGS['eps_root'])
    parser.add_argument('--microbatch', type=int, default=DEFAULT_MICROBATCH)
    parser.add_argument('--attacks', nargs='+', required=True, choices=['shokri', 'lira'])
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--epochs', type=int, default=OFFICIAL_SETTINGS['epochs'])
    parser.add_argument('--target-size', type=int, default=None)
    parser.add_argument('--shadows-cifar', type=int, default=PAPER_NUM_SHADOWS['CIFAR10'])
    parser.add_argument('--shadows-mnist', type=int, default=PAPER_NUM_SHADOWS['MNIST'])
    parser.add_argument('--lira-cifar', type=int, default=LIRA_PAPER_MODELS['CIFAR10'])
    parser.add_argument('--lira-mnist', type=int, default=LIRA_PAPER_MODELS['MNIST'])
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--resume', action='store_true')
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
                for epsilon in args.epsilons:
                    for seed in args.seeds:
                        print(f"\n{'#' * 78}\n#   membership vs DP-AdamBC | {dataset} | {model} | cut {cut} | "
                              f"{setting_name(epsilon)} | seed {seed} | attacks {', '.join(args.attacks)} | elapsed "
                              f"{(time.time() - started) / 3600:.1f} h\n{'#' * 78}", flush=True)
                        run_one(args, raw, device, dataset, model, cut, seed, epsilon)
                        write_summary(args.quick)
    print(f"\n  finished in {(time.time() - started) / 3600:.1f} h")


if __name__ == '__main__':
    main()
