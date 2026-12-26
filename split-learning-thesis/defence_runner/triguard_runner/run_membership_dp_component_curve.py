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

import pandas as pd
from torch.utils.data import Subset

from config import Config
from util.split_env import get_device, load_raw_datasets, set_seed
from util import threshold_rule as rules
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_TARGET_SIZE
import run_membership_epoch_curve as curve
from run_membership_epoch_curve_frozen import build_with_frozen_client, FROZEN_PREFIX
from membership_screen import metric_attacks
from dp_components import train_server_components, component_name, DEFAULT_MICROBATCH
from dp_adambc_defense import OFFICIAL_SETTINGS

QUICK_SETTINGS = dict(target_size=500, epochs=2, batch_size=64)


def run_one(args, raw, device, dataset, model, cut, seed, lr):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    quick = args.quick
    target_size = QUICK_SETTINGS['target_size'] if quick else (args.target_size or PAPER_TARGET_SIZE[dataset])
    epochs = QUICK_SETTINGS['epochs'] if quick else args.epochs
    batch_size = QUICK_SETTINGS['batch_size'] if quick else args.batch_size
    clip = args.clip if args.clip > 0 else None
    target_epsilon = args.epsilon if args.epsilon > 0 else None
    setting = f"{FROZEN_PREFIX}_{component_name(lr, clip, target_epsilon, batch_size)}"
    folder = curve.run_dir(quick, dataset, model, cut, setting)
    os.makedirs(folder, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        shokri = ShokriMembershipInference(model, cut, dataset, raw, device, target_size=target_size, num_shadows=0,
                                           epochs=epochs, seed=seed, cache_dir=os.path.join(folder, 'splits_only'))
    member_indices, nonmember_indices = shokri.splits['target_in'], shokri.splits['target_out']
    accuracy_before = curve.baseline_accuracy(quick, dataset, model, cut, seed)
    reference = curve.plain_reference(quick, dataset, model, cut, seed)
    print(f"\n  {dataset} {model} cut {cut} | {setting} | seed {seed} | {target_size} members, {epochs} epochs | "
          f"no-defence test accuracy {accuracy_before if accuracy_before is not None else '-'}%", flush=True)

    def after_epoch(epoch, client, server):
        member_probs, member_labels = curve.probabilities(client, server, raw, member_indices, device)
        nonmember_probs, nonmember_labels = curve.probabilities(client, server, raw, nonmember_indices, device)
        attacks = metric_attacks(member_probs, member_labels, nonmember_probs, nonmember_labels)
        member_acc = 100.0 * float((member_probs.argmax(1) == member_labels).mean())
        test_acc = 100.0 * float((nonmember_probs.argmax(1) == nonmember_labels).mean())
        record = {'epoch': epoch, 'member_acc': member_acc, 'test_acc': test_acc, 'gap': member_acc - test_acc,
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
    client, server = build_with_frozen_client(model, cut, dataset, device=device)
    started = time.time()
    history = train_server_components(client, server, Subset(raw['train_aug'], [int(i) for i in member_indices]),
                                      epochs, device, after_epoch, lr=lr, clip=clip, target_epsilon=target_epsilon,
                                      batch_size=batch_size, eps_root=args.gamma, microbatch=args.microbatch,
                                      desc=f"{model} cut {cut} {setting}")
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
               'frozen_client': True, 'lr': lr, 'clip': clip, 'target_epsilon': target_epsilon,
               'epsilon_spent': history[-1].get('epsilon_spent'), 'epsilon_is_formal': False,
               'batch_size': batch_size, 'epochs': epochs, 'gamma': args.gamma, 'target_size': target_size,
               'no_defence_test_acc': accuracy_before, 'reference_quick_auc': reference_auc,
               'epochs_meeting_both_targets': candidates['epoch'].tolist(),
               'best_test_acc': float(table['test_acc'].max()),
               'best_test_acc_with_gap_ok': float(table[table['gap_ok']]['test_acc'].max())
               if table['gap_ok'].any() else None, 'seconds': round(time.time() - started)}
    with open(os.path.join(folder, f"seed{seed}_summary.json"), 'w') as handle:
        json.dump(summary, handle, indent=2)
    curve.plot(table, accuracy_before, os.path.join(folder, f"seed{seed}.png"),
               f"{dataset} {model} cut {cut} | {setting} | seed {seed}")
    print(f"\n  curve -> {csv_path}")
    print(f"  best test accuracy {summary['best_test_acc']:.2f}%")
    if len(candidates):
        print(f"  epochs meeting both targets (accuracy within {curve.USABLE_DROP:g} points, gap <= "
              f"{curve.GAP_TARGET:g}): {candidates['epoch'].tolist()}")
    else:
        print(f"  no epoch meets both targets; best test accuracy with gap <= {curve.GAP_TARGET:g}: "
              f"{summary['best_test_acc_with_gap_ok']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="DP-AdamBC component curve on the TriGuard v2 frozen client: the "
                                                 "server part is trained with the authors' bias-corrected Adam, "
                                                 "optionally with per-example clipping and noise, and measured "
                                                 "after every epoch (accuracy, gap, quick membership attacks)")
    parser.add_argument('--lrs', type=float, nargs='+', required=True)
    parser.add_argument('--clip', type=float, default=0.0, help='0 = no clipping')
    parser.add_argument('--epsilon', type=float, default=0.0, help='0 = no noise; needs --clip')
    parser.add_argument('--batch-size', type=int, default=OFFICIAL_SETTINGS['batch_size'])
    parser.add_argument('--epochs', type=int, default=OFFICIAL_SETTINGS['epochs'])
    parser.add_argument('--gamma', type=float, default=OFFICIAL_SETTINGS['eps_root'])
    parser.add_argument('--microbatch', type=int, default=DEFAULT_MICROBATCH)
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--target-size', type=int, default=None)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    if args.epsilon > 0 and args.clip <= 0:
        parser.error("--epsilon needs --clip (the noise is scaled to the clip norm)")
    os.makedirs(curve.output_root(args.quick), exist_ok=True)
    device = get_device()
    started = time.time()
    for dataset in args.datasets:
        Config.DATASET = dataset
        raw = load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    for lr in args.lrs:
                        run_one(args, raw, device, dataset, model, cut, seed, lr)
    print(f"\n  finished in {(time.time() - started) / 60:.1f} min")


if __name__ == '__main__':
    main()
