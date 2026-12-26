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

import io
import json
import time
import argparse
import contextlib

import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import Config
from util.split_env import get_device, load_raw_datasets, build_split_models, make_loader, set_seed
from util import threshold_rule as rules
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_TARGET_SIZE
from membership_screen import metric_attacks
from membership_regularisation import train_with_epoch_callback, setting_name

OUTPUT_NAME = 'membership_epoch_curve'
BASELINE_NAME = 'membership_shokri100_lira_3seeds'
FLOOR = 0.5
USABLE_DROP = 5.0
GAP_TARGET = 2.0
QUICK_SETTINGS = dict(target_size=500, epochs=2)


def output_root(quick):
    return os.path.join(Config.RESULTS_DIR, OUTPUT_NAME + ('_quick' if quick else ''))


def run_dir(quick, dataset, model, cut, setting):
    return os.path.join(output_root(quick), dataset, model, f"cut{cut}", setting)


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            return json.load(handle)
    except Exception:
        return None


def baseline_accuracy(quick, dataset, model, cut, seed):
    result = load_json(os.path.join(Config.RESULTS_DIR, BASELINE_NAME + ('_quick' if quick else ''), dataset, model,
                                    f"cut{cut}", f"seed{seed}.json")) or {}
    return rules._num((result.get('shokri') or {}).get('target_nonmember_acc'))


def plain_reference(quick, dataset, model, cut, seed):
    path = os.path.join(run_dir(quick, dataset, model, cut, 'plain'), f"seed{seed}.csv")
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path)
    return table.iloc[-1].to_dict() if len(table) else None


@torch.no_grad()
def probabilities(client, server, raw, indices, device):
    client.eval(); server.eval()
    probs, labels = [], []
    for inputs, targets in make_loader(raw['train_plain'], indices, batch_size=256):
        probs.append(F.softmax(server(client(inputs.to(device))).float(), dim=1).cpu())
        labels.append(targets)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def run_one(args, raw, device, dataset, model, cut, seed):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    quick = args.quick
    target_size = QUICK_SETTINGS['target_size'] if quick else (args.target_size or PAPER_TARGET_SIZE[dataset])
    epochs = QUICK_SETTINGS['epochs'] if quick else args.epochs
    setting = setting_name(args.weight_decay, args.label_smoothing, args.mixup_alpha)
    folder = run_dir(quick, dataset, model, cut, setting)
    os.makedirs(folder, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        shokri = ShokriMembershipInference(model, cut, dataset, raw, device, target_size=target_size, num_shadows=0,
                                           epochs=epochs, seed=seed, cache_dir=os.path.join(folder, 'splits_only'))
    member_indices, nonmember_indices = shokri.splits['target_in'], shokri.splits['target_out']
    accuracy_before = baseline_accuracy(quick, dataset, model, cut, seed)
    reference = plain_reference(quick, dataset, model, cut, seed) if setting != 'plain' else None
    print(f"\n  {dataset} {model} cut {cut} | {setting} | seed {seed} | {target_size} members, {epochs} epochs | "
          f"no-defence test accuracy {accuracy_before if accuracy_before is not None else '-'}%", flush=True)

    def after_epoch(epoch, client, server):
        member_probs, member_labels = probabilities(client, server, raw, member_indices, device)
        nonmember_probs, nonmember_labels = probabilities(client, server, raw, nonmember_indices, device)
        attacks = metric_attacks(member_probs, member_labels, nonmember_probs, nonmember_labels)
        member_acc = 100.0 * float((member_probs.argmax(1) == member_labels).mean())
        test_acc = 100.0 * float((nonmember_probs.argmax(1) == nonmember_labels).mean())
        record = {'epoch': epoch, 'member_acc': member_acc, 'test_acc': test_acc, 'gap': member_acc - test_acc,
                  'best_metric': attacks['best_metric'], 'best_metric_auc': attacks['best_auc'],
                  'correctness_auc': attacks['correctness_auc'], 'confidence_auc': attacks['confidence_auc'],
                  'entropy_auc': attacks['entropy_auc'], 'modified_entropy_auc': attacks['modified_entropy_auc']}
        record['accuracy_drop'] = None if accuracy_before is None else accuracy_before - test_acc
        record['accuracy_ok'] = None if accuracy_before is None else bool(accuracy_before - test_acc <= USABLE_DROP)
        record['gap_ok'] = bool(record['gap'] <= GAP_TARGET)
        print(f"  epoch {epoch:3d} | member {member_acc:6.2f}% | test {test_acc:6.2f}% | gap {record['gap']:6.2f} | "
              f"best quick attack {attacks['best_metric']} AUC {attacks['best_auc']:.4f} | accuracy ok "
              f"{record['accuracy_ok']} | gap ok {record['gap_ok']}", flush=True)
        return record

    set_seed(seed)
    client, server = build_split_models(model, cut, dataset, device=device)
    train_loader = make_loader(raw['train_aug'], member_indices, shuffle=True, drop_last=True)
    started = time.time()
    history = train_with_epoch_callback(client, server, train_loader, epochs, device, after_epoch,
                                        weight_decay=args.weight_decay, label_smoothing=args.label_smoothing,
                                        mixup_alpha=args.mixup_alpha, desc=f"{model} cut {cut} {setting}")
    table = pd.DataFrame(history)
    reference_auc = reference['best_metric_auc'] if reference else table['best_metric_auc'].iloc[-1]
    table['quick_leakage_score'] = [rules.leakage_score(auc, FLOOR, reference_auc)
                                    if rules.attack_valid(reference_auc, FLOOR, 'auc') else None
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
               'weight_decay': args.weight_decay, 'label_smoothing': args.label_smoothing,
               'mixup_alpha': args.mixup_alpha, 'epochs': epochs, 'target_size': target_size,
               'no_defence_test_acc': accuracy_before, 'reference_quick_auc': reference_auc,
               'epochs_meeting_both_targets': candidates['epoch'].tolist(),
               'best_test_acc_with_gap_ok': float(table[table['gap_ok']]['test_acc'].max())
               if table['gap_ok'].any() else None, 'seconds': round(time.time() - started)}
    with open(os.path.join(folder, f"seed{seed}_summary.json"), 'w') as handle:
        json.dump(summary, handle, indent=2)
    plot(table, accuracy_before, os.path.join(folder, f"seed{seed}.png"),
         f"{dataset} {model} cut {cut} | {setting} | seed {seed}")
    print(f"\n  curve -> {csv_path}")
    if len(candidates):
        print(f"  epochs meeting both targets (accuracy within {USABLE_DROP:g} points, gap <= {GAP_TARGET:g}): "
              f"{candidates['epoch'].tolist()}")
    else:
        print(f"  no epoch meets both targets; best test accuracy with gap <= {GAP_TARGET:g}: "
              f"{summary['best_test_acc_with_gap_ok']}")
    return summary


def plot(table, accuracy_before, path, title):
    figure, (accuracy_axis, attack_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    accuracy_axis.plot(table['epoch'], table['member_acc'], label='members (train)')
    accuracy_axis.plot(table['epoch'], table['test_acc'], label='non-members (test)')
    if accuracy_before is not None:
        accuracy_axis.axhline(accuracy_before - USABLE_DROP, color='grey', linestyle='--',
                              label=f'accuracy limit ({accuracy_before - USABLE_DROP:.1f}%)')
    gap_axis = accuracy_axis.twinx()
    gap_axis.plot(table['epoch'], table['gap'], color='tab:red', alpha=0.6, label='gap')
    gap_axis.axhline(GAP_TARGET, color='tab:red', linestyle=':', alpha=0.6)
    gap_axis.set_ylabel('gap (points)')
    accuracy_axis.set_xlabel('epoch'); accuracy_axis.set_ylabel('accuracy (%)')
    lines = accuracy_axis.get_legend_handles_labels()[0] + gap_axis.get_legend_handles_labels()[0]
    labels = accuracy_axis.get_legend_handles_labels()[1] + gap_axis.get_legend_handles_labels()[1]
    accuracy_axis.legend(lines, labels, fontsize=8, loc='lower right')
    for column, label in (('correctness_auc', 'correctness'), ('confidence_auc', 'confidence'),
                          ('entropy_auc', 'entropy'), ('modified_entropy_auc', 'modified entropy')):
        attack_axis.plot(table['epoch'], table[column], label=label)
    attack_axis.axhline(FLOOR, color='grey', linestyle='--')
    attack_axis.set_xlabel('epoch'); attack_axis.set_ylabel('quick attack AUC'); attack_axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Membership early-stopping / regularisation curve: trains one "
                                                 "undefended-style target exactly like the membership target and, "
                                                 "after every epoch, records member and test accuracy, the gap and "
                                                 "four shadow-free metric attacks")
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS)
    parser.add_argument('--target-size', type=int, default=None)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--label-smoothing', type=float, default=0.0)
    parser.add_argument('--mixup-alpha', type=float, default=0.0)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    os.makedirs(output_root(args.quick), exist_ok=True)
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
