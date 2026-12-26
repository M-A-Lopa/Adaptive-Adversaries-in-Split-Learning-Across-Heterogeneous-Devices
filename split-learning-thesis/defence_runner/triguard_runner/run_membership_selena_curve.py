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

import io
import json
import time
import argparse
import contextlib

import numpy as np
import pandas as pd

from config import Config
from util.split_env import get_device, load_raw_datasets, build_split_models, set_seed
from util import threshold_rule as rules
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_TARGET_SIZE
import run_membership_epoch_curve as curve
from membership_early_stop import FROZEN_PREFIX
from membership_screen import metric_attacks
from selena_defense import split_ai_soft_labels, distill, freeze_client_if_needed, OFFICIAL_K, OFFICIAL_L

QUICK_SETTINGS = dict(target_size=500, epochs=2, sub_models=3, excluded=1)


def setting_name(frozen_client, total_models, excluded_per_member, sub_epochs):
    name = f"selena_K{total_models}_L{excluded_per_member}_sub{sub_epochs}"
    return f"{FROZEN_PREFIX}_{name}" if frozen_client else name


def run_one(args, raw, device, dataset, model, cut, seed):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    quick = args.quick
    target_size = QUICK_SETTINGS['target_size'] if quick else (args.target_size or PAPER_TARGET_SIZE[dataset])
    epochs = QUICK_SETTINGS['epochs'] if quick else args.epochs
    sub_epochs = QUICK_SETTINGS['epochs'] if quick else (args.sub_epochs or args.epochs)
    total_models = QUICK_SETTINGS['sub_models'] if quick else args.K
    excluded_per_member = QUICK_SETTINGS['excluded'] if quick else args.L
    setting = setting_name(args.frozen_client, total_models, excluded_per_member, sub_epochs)
    folder = curve.run_dir(quick, dataset, model, cut, setting)
    if os.path.exists(os.path.join(folder, f"seed{seed}.csv")) and not args.force:
        print(f"  [skip] {setting} seed {seed} already done (use --force to redo)", flush=True)
        return None
    os.makedirs(folder, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        shokri = ShokriMembershipInference(model, cut, dataset, raw, device, target_size=target_size, num_shadows=0,
                                           epochs=epochs, seed=seed, cache_dir=os.path.join(folder, 'splits_only'))
    member_indices, nonmember_indices = shokri.splits['target_in'], shokri.splits['target_out']
    accuracy_before = curve.baseline_accuracy(quick, dataset, model, cut, seed)
    reference = curve.plain_reference(quick, dataset, model, cut, seed)
    print(f"\n  {dataset} {model} cut {cut} | {setting} | seed {seed} | {target_size} members | Split-AI "
          f"{total_models} sub-models x {sub_epochs} epochs, each member left out of {excluded_per_member} | "
          f"distillation {epochs} epochs", flush=True)
    started = time.time()
    soft_labels, sub_model_accuracy = split_ai_soft_labels(raw, member_indices, model, cut, dataset, device,
                                                           total_models, excluded_per_member, sub_epochs,
                                                           partition_seed=seed + 2022,
                                                           frozen_client=args.frozen_client, desc=setting)
    soft_label_accuracy = 100.0 * float((soft_labels.argmax(1) == np.asarray(
        [raw['train_plain'].targets[i] for i in member_indices])).mean())
    print(f"  Split-AI soft labels agree with the true label on {soft_label_accuracy:.2f}% of members "
          f"(sub-model accuracy on left-out members {100 * sub_model_accuracy:.2f}%)", flush=True)

    def after_epoch(epoch, client, server):
        member_probs, member_labels = curve.probabilities(client, server, raw, member_indices, device)
        nonmember_probs, nonmember_labels = curve.probabilities(client, server, raw, nonmember_indices, device)
        attacks = metric_attacks(member_probs, member_labels, nonmember_probs, nonmember_labels)
        member_acc = 100.0 * float((member_probs.argmax(1) == member_labels).mean())
        test_acc = 100.0 * float((nonmember_probs.argmax(1) == nonmember_labels).mean())
        record = {'member_acc': member_acc, 'test_acc': test_acc, 'gap': member_acc - test_acc,
                  'best_metric': attacks['best_metric'], 'best_metric_auc': attacks['best_auc'],
                  'correctness_auc': attacks['correctness_auc'], 'confidence_auc': attacks['confidence_auc'],
                  'entropy_auc': attacks['entropy_auc'], 'modified_entropy_auc': attacks['modified_entropy_auc']}
        record['accuracy_drop'] = None if accuracy_before is None else accuracy_before - test_acc
        record['accuracy_ok'] = None if accuracy_before is None else bool(accuracy_before - test_acc <=
                                                                          curve.USABLE_DROP)
        record['gap_ok'] = bool(record['gap'] <= curve.GAP_TARGET)
        print(f"  epoch {epoch:3d} | member {member_acc:6.2f}% | test {test_acc:6.2f}% | gap {record['gap']:6.2f} | "
              f"best quick attack {attacks['best_metric']} AUC {attacks['best_auc']:.4f} | accuracy ok "
              f"{record['accuracy_ok']} | gap ok {record['gap_ok']}", flush=True)
        return record

    set_seed(seed)
    client, server = build_split_models(model, cut, dataset, device=device)
    freeze_client_if_needed(client, args.frozen_client, device)
    history = distill(client, server, raw, member_indices, soft_labels, epochs, device, epoch_callback=after_epoch,
                      desc=f"{setting} distillation")
    table = pd.DataFrame(history)
    reference_auc = reference['best_metric_auc'] if reference else None
    table['quick_leakage_score'] = [rules.leakage_score(auc, curve.FLOOR, reference_auc)
                                    if reference_auc is not None and rules.attack_valid(reference_auc, curve.FLOOR,
                                                                                        'auc') else None
                                    for auc in table['best_metric_auc']]
    table['meets_both_targets'] = table['accuracy_ok'].fillna(False).astype(bool) & table['gap_ok']
    csv_path = os.path.join(folder, f"seed{seed}.csv")
    try:
        table.to_csv(csv_path, index=False)
    except PermissionError:
        csv_path = os.path.join(folder, f"seed{seed}_{int(time.time())}.csv")
        table.to_csv(csv_path, index=False)
    candidates = table[table['meets_both_targets']]
    summary = {'dataset': dataset, 'model': model, 'cut': cut, 'seed': seed, 'setting': setting,
               'frozen_client': args.frozen_client, 'K': total_models, 'L': excluded_per_member,
               'sub_epochs': sub_epochs, 'distill_epochs': epochs, 'target_size': target_size,
               'soft_label_accuracy': soft_label_accuracy, 'sub_model_accuracy': 100 * sub_model_accuracy,
               'no_defence_test_acc': accuracy_before, 'reference_quick_auc': reference_auc,
               'epochs_meeting_both_targets': candidates['epoch'].tolist(),
               'best_test_acc': float(table['test_acc'].max()), 'seconds': round(time.time() - started)}
    with open(os.path.join(folder, f"seed{seed}_summary.json"), 'w') as handle:
        json.dump(summary, handle, indent=2)
    curve.plot(table, accuracy_before, os.path.join(folder, f"seed{seed}.png"),
               f"{dataset} {model} cut {cut} | {setting} | seed {seed}")
    print(f"\n  curve -> {csv_path}\n  best test accuracy {summary['best_test_acc']:.2f}% | epochs meeting both "
          f"targets: {summary['epochs_meeting_both_targets'] or 'none'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="SELENA membership curve: Split-AI soft labels from K sub-models "
                                                 "(each member left out of L of them), then self-distillation with "
                                                 "accuracy, gap and quick membership attacks after every epoch")
    parser.add_argument('--K', type=int, default=OFFICIAL_K)
    parser.add_argument('--L', type=int, default=OFFICIAL_L)
    parser.add_argument('--sub-epochs', type=int, default=None, help='default: same as --epochs')
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS)
    parser.add_argument('--frozen-client', action='store_true')
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--target-size', type=int, default=None)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    os.makedirs(curve.output_root(args.quick), exist_ok=True)
    device = get_device()
    started = time.time()
    for dataset in args.datasets:
        Config.DATASET = dataset
        raw = load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    run_one(args, raw, device, dataset, model, cut, seed)
    print(f"\n  finished in {(time.time() - started) / 60:.1f} min")


if __name__ == '__main__':
    main()
