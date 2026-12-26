import os
import sys

_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_root, 'config.py')):
    if os.path.dirname(_root) == _root:
        raise RuntimeError("config.py not found above this file")
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)

import json
import time
import shutil
import argparse
import traceback

import numpy as np
import pandas as pd
import torch

from config import Config
from util.split_env import get_device, load_raw_datasets
from util import threshold_rule as TR
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_NUM_SHADOWS, PAPER_TARGET_SIZE
from all_attacks.lira_attack import LiRAAttack, LIRA_PAPER_MODELS, VARIANTS, MAIN_VARIANT

OUT_NAME = 'membership_shokri100_lira_3seeds'
CACHE_NAME = 'mia_shokri100_lira'
FLOOR = 0.5
QUICK = dict(target_size=500, shadows=2, lira_models=4, epochs=1)


def out_dir(quick):
    return os.path.join(Config.RESULTS_DIR, OUT_NAME + ('_quick' if quick else ''))


def stem(model, cut, ds):
    return f"{model.lower()}_cut{cut}_{ds}"


def reuse_old_cache(old_dir, new_dir):
    if not os.path.isdir(old_dir):
        return 0
    os.makedirs(new_dir, exist_ok=True)
    n = 0
    for f in sorted(os.listdir(old_dir)):
        if f == 'target.pth' or (f.startswith('shadow_') and f.endswith('.npz')):
            dst = os.path.join(new_dir, f)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(old_dir, f), dst)
                n += 1
    return n


def run_one(args, raw, device, ds, model, cut, seed):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, model, cut
    q = args.quick
    N = QUICK['target_size'] if q else (args.target_size or PAPER_TARGET_SIZE[ds])
    k = QUICK['shadows'] if q else (args.shadows_cifar if ds == 'CIFAR10' else args.shadows_mnist)
    M = QUICK['lira_models'] if q else (args.lira_cifar if ds == 'CIFAR10' else args.lira_mnist)
    epochs = QUICK['epochs'] if q else args.epochs
    base = os.path.join(Config.SAVE_DIR, CACHE_NAME + ('_quick' if q else ''))
    cache = os.path.join(base, f"{stem(model, cut, ds)}_N{N}_ep{epochs}_seed{seed}")
    res_path = os.path.join(out_dir(q), ds, model, f"cut{cut}", f"seed{seed}.json")
    if args.resume and os.path.exists(res_path):
        old = json.load(open(res_path))
        if 'error' not in old and all(a in old for a in args.attacks):
            print(f"  [resume] {ds} {model} cut {cut} seed {seed} already done")
            return old
    if not q:
        old_dir = os.path.join(Config.SAVE_DIR, 'mia', f"{stem(model, cut, ds)}_no_defense_N{N}_ep{epochs}_seed{seed}")
        n = reuse_old_cache(old_dir, cache)
        if n:
            print(f"  reused {n} cached files (target and 10-shadow run) from {old_dir} (copied, originals untouched)")
    prev = {}
    if os.path.exists(res_path):
        try:
            prev = json.load(open(res_path))
        except Exception:
            prev = {}
    t0 = time.time()
    out = {'dataset': ds, 'model': model, 'cut': cut, 'seed': seed, 'target_size': N, 'epochs': epochs,
           'cache': cache}
    for a in ('shokri', 'lira'):
        if a not in args.attacks and isinstance(prev.get(a), dict):
            out[a] = prev[a]
    try:
        sh = ShokriMembershipInference(model, cut, ds, raw, device, target_size=N, num_shadows=k, epochs=epochs,
                                       seed=seed, cache_dir=cache, tag='no_defense')
        sh.train_target()
        if 'shokri' in args.attacks:
            sh.build_attack_dataset()
            sh.train_attack_models()
            out['shokri'] = sh.evaluate()
        if 'lira' in args.attacks:
            lira = LiRAAttack(sh, num_models=M)
            out['lira'] = lira.run()
            lira.plot(os.path.join(out_dir(q), 'images', f"lira_roc_{stem(model, cut, ds)}_seed{seed}.png"),
                      f"LiRA | {model} cut {cut} {ds} | seed {seed} | {M} models")
    except Exception:
        out['error'] = traceback.format_exc()
        print(out['error'])
    out['seconds'] = round(time.time() - t0)
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(res_path, 'w') as f:
        json.dump(out, f, indent=2)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def flat_row(r):
    row = {k: r.get(k) for k in ('dataset', 'model', 'cut', 'seed', 'target_size', 'epochs', 'seconds')}
    s = r.get('shokri') or {}
    for k in ('num_shadows', 'target_train_acc', 'target_nonmember_acc', 'generalization_gap', 'mia_accuracy',
              'mia_precision', 'mia_recall', 'mia_auc', 'mia_tpr_at_0.1fpr', 'mia_tpr_at_1fpr'):
        row[f'shokri_{k}'] = s.get(k)
    row['shokri_valid'] = TR.attack_valid(s.get('mia_auc'), FLOOR, 'auc') if s else None
    lr = r.get('lira') or {}
    row['lira_models'] = lr.get('num_models')
    row['lira_reflect'] = lr.get('reflect')
    row['lira_query_batch'] = lr.get('query_batch')
    for key, _ in VARIANTS:
        for m in ('auc', 'acc', 'tpr_at_0.1fpr', 'tpr_at_1fpr'):
            row[f'lira_{key}_{m}'] = lr.get(f'{key}_{m}')
    row['lira_main_variant'] = MAIN_VARIANT if lr else None
    row['lira_valid'] = TR.attack_valid(lr.get(f'{MAIN_VARIANT}_auc'), FLOOR, 'auc') if lr else None
    row['error'] = 'yes' if r.get('error') else ''
    return row


def save_csv(df, path):
    try:
        df.to_csv(path, index=False)
        return True
    except PermissionError:
        print(f"\n  [warning] could not write {path}: the file is open in another program (for example Excel). "
              f"Results are saved; close the file and run with --summary to rebuild the tables.", flush=True)
        return False


def write_summary(quick):
    d = out_dir(quick)
    rows = []
    for root, _, files in os.walk(d):
        for f in files:
            if f.startswith('seed') and f.endswith('.json'):
                rows.append(flat_row(json.load(open(os.path.join(root, f)))))
    if not rows:
        print("  nothing to summarise yet")
        return
    runs = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut', 'seed'])
    if not save_csv(runs, os.path.join(d, 'membership_runs.csv')):
        return
    num = [c for c in runs.columns if c.startswith(('shokri_', 'lira_')) and c not in
           ('shokri_valid', 'lira_valid', 'lira_reflect', 'lira_main_variant', 'shokri_num_shadows',
            'lira_models', 'lira_query_batch')]
    for c in num:
        runs[c] = pd.to_numeric(runs[c], errors='coerce')
    out = []
    for (ds, m, cut), g in runs.groupby(['dataset', 'model', 'cut']):
        r = {'dataset': ds, 'model': m, 'cut': int(cut), 'seeds': ' '.join(str(int(s)) for s in sorted(g['seed'])),
             'n_seeds': len(g), 'shokri_valid_seeds': int((g['shokri_valid'] == True).sum()),
             'lira_valid_seeds': int((g['lira_valid'] == True).sum())}
        for c in num:
            if g[c].notna().any():
                r[f'{c}_mean'] = float(g[c].mean())
                r[f'{c}_std'] = float(g[c].std(ddof=0))
        out.append(r)
    s = pd.DataFrame(out)
    if not save_csv(s, os.path.join(d, 'membership_summary.csv')):
        return
    print(f"\n  runs    -> {os.path.join(d, 'membership_runs.csv')}")
    print(f"  summary -> {os.path.join(d, 'membership_summary.csv')}")
    for r in s.to_dict('records'):
        sa = r.get('shokri_mia_auc_mean', float('nan'))
        la = r.get(f'lira_{MAIN_VARIANT}_auc_mean', float('nan'))
        lt = r.get(f'lira_{MAIN_VARIANT}_tpr_at_0.1fpr_mean', float('nan'))
        print(f"  {r['dataset']:8s} {r['model']:10s} cut {r['cut']} | Shokri AUC {sa:.4f} (valid "
              f"{r['shokri_valid_seeds']}/{r['n_seeds']}) | LiRA AUC {la:.4f}, TPR@0.1%FPR {lt:.2f}% (valid "
              f"{r['lira_valid_seeds']}/{r['n_seeds']})")


def main():
    ap = argparse.ArgumentParser(description="Undefended membership inference: Shokri et al. with the paper's shadow "
                                             "counts, and LiRA (Carlini et al.) on the same target model")
    ap.add_argument('--datasets', nargs='+', default=['CIFAR10', 'MNIST'], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--attacks', nargs='+', default=['shokri', 'lira'], choices=['shokri', 'lira'])
    ap.add_argument('--target-size', type=int, default=None)
    ap.add_argument('--shadows-cifar', type=int, default=PAPER_NUM_SHADOWS['CIFAR10'])
    ap.add_argument('--shadows-mnist', type=int, default=PAPER_NUM_SHADOWS['MNIST'])
    ap.add_argument('--lira-cifar', type=int, default=LIRA_PAPER_MODELS['CIFAR10'])
    ap.add_argument('--lira-mnist', type=int, default=LIRA_PAPER_MODELS['MNIST'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    os.makedirs(out_dir(args.quick), exist_ok=True)
    if args.summary:
        write_summary(args.quick)
        return
    device = get_device()
    start = time.time()
    for ds in args.datasets:
        Config.DATASET = ds
        raw = load_raw_datasets(ds)
        for m in args.models:
            for c in args.cuts:
                for seed in args.seeds:
                    print(f"\n{'#' * 78}\n#   membership | {ds} | {m} | cut {c} | seed {seed} | attacks "
                          f"{', '.join(args.attacks)} | elapsed {(time.time() - start) / 3600:.1f} h\n{'#' * 78}",
                          flush=True)
                    run_one(args, raw, device, ds, m, c, seed)
                    write_summary(args.quick)


if __name__ == '__main__':
    main()
