import os
import sys

_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_root, 'config.py')):
    if os.path.dirname(_root) == _root:
        raise RuntimeError("config.py not found above this file")
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, 'ablation'))

import json
import time
import argparse
import traceback

import pandas as pd
import torch

from config import Config
from util.split_env import get_device, load_raw_datasets, make_loader, evaluate_accuracy
from util import threshold_rule as TR
from all_attacks.shokri_membership_attack import ShokriMembershipInference, PAPER_NUM_SHADOWS, PAPER_TARGET_SIZE
from all_attacks.lira_attack import LiRAAttack, LIRA_PAPER_MODELS, MAIN_VARIANT
from relaxloss_defense import make_train_fn, RELAXLOSS_UPPER

OUT_NAME = 'membership_relaxloss'
BASE_NAME = 'membership_shokri100_lira_3seeds'
CACHE_NAME = 'mia_relaxloss'
FLOOR = 0.5
USABLE_DROP = 5.0
QUICK = dict(target_size=500, shadows=2, lira_models=4, epochs=1)
SUCCESS, LENIENT, FAILED, NOT_APPLICABLE = "SUCCESS", "LENIENT", "FAILED", "N/A"
ATTACK_AUC = {'shokri': ('shokri', 'mia_auc', 'mia_tpr_at_0.1fpr', 'mia_tpr_at_1fpr'),
              'lira': ('lira', f'{MAIN_VARIANT}_auc', f'{MAIN_VARIANT}_tpr_at_0.1fpr', f'{MAIN_VARIANT}_tpr_at_1fpr')}


def out_dir(quick):
    return os.path.join(Config.RESULTS_DIR, OUT_NAME + ('_quick' if quick else ''))


def base_dir(quick):
    return os.path.join(Config.RESULTS_DIR, BASE_NAME + ('_quick' if quick else ''))


def stem(model, cut, ds):
    return f"{model.lower()}_cut{cut}_{ds}"


def akey(alpha):
    return f"alpha{float(alpha):g}"


def save_csv(df, path):
    try:
        df.to_csv(path, index=False)
        return True
    except PermissionError:
        print(f"\n  [warning] could not write {path}: the file is open in another program (for example Excel). "
              f"Results are saved; close the file and run with --summary to rebuild the tables.", flush=True)
        return False


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None


def run_one(args, raw, device, ds, model, cut, seed, alpha):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, model, cut
    q = args.quick
    N = QUICK['target_size'] if q else (args.target_size or PAPER_TARGET_SIZE[ds])
    k = QUICK['shadows'] if q else (args.shadows_cifar if ds == 'CIFAR10' else args.shadows_mnist)
    M = QUICK['lira_models'] if q else (args.lira_cifar if ds == 'CIFAR10' else args.lira_mnist)
    epochs = QUICK['epochs'] if q else args.epochs
    base = os.path.join(Config.SAVE_DIR, CACHE_NAME + ('_quick' if q else ''))
    cache = os.path.join(base, f"{stem(model, cut, ds)}_relaxloss_a{float(alpha):g}_u{float(args.upper):g}"
                               f"_N{N}_ep{epochs}_seed{seed}")
    res_path = os.path.join(out_dir(q), ds, model, f"cut{cut}", akey(alpha), f"seed{seed}.json")
    prev = load_json(res_path) or {}
    if args.resume and prev and 'error' not in prev and all(a in prev for a in args.attacks):
        print(f"  [resume] {ds} {model} cut {cut} alpha {alpha} seed {seed} already done")
        return prev
    t0 = time.time()
    out = {'dataset': ds, 'model': model, 'cut': cut, 'seed': seed, 'alpha': float(alpha), 'upper': float(args.upper),
           'target_size': N, 'epochs': epochs, 'cache': cache, 'defence': 'relaxloss',
           'attacker_knows_defence': True}
    for a in ('shokri', 'lira'):
        if a not in args.attacks and isinstance(prev.get(a), dict):
            out[a] = prev[a]
    try:
        sh = ShokriMembershipInference(model, cut, ds, raw, device, target_size=N, num_shadows=k, epochs=epochs,
                                       seed=seed, cache_dir=cache, tag=f'relaxloss_a{float(alpha):g}',
                                       train_fn=make_train_fn(alpha, args.upper))
        client, server = sh.train_target()
        out['target_member_acc'] = evaluate_accuracy(
            client, server, make_loader(raw['train_plain'], sh.splits['target_in'], batch_size=256), device)
        out['target_nonmember_acc'] = evaluate_accuracy(
            client, server, make_loader(raw['train_plain'], sh.splits['target_out'], batch_size=256), device)
        print(f"  RelaxLoss target (alpha {alpha}): members {out['target_member_acc']:.2f}% / non-members "
              f"{out['target_nonmember_acc']:.2f}%", flush=True)
        if 'shokri' in args.attacks:
            sh.build_attack_dataset()
            sh.train_attack_models()
            out['shokri'] = sh.evaluate()
        if 'lira' in args.attacks:
            lira = LiRAAttack(sh, num_models=M)
            out['lira'] = lira.run()
            lira.plot(os.path.join(out_dir(q), 'images',
                                   f"lira_roc_{stem(model, cut, ds)}_{akey(alpha)}_seed{seed}.png"),
                      f"LiRA vs RelaxLoss a={alpha} | {model} cut {cut} {ds} | seed {seed} | {M} models")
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


def judge(base, dfd):
    base, dfd = TR._num(base), TR._num(dfd)
    if base is None or dfd is None:
        return NOT_APPLICABLE, None, "result missing"
    if not TR.attack_valid(base, FLOOR, 'auc'):
        return NOT_APPLICABLE, None, f"attack does not work without a defence (AUC {base:.4f})"
    L = TR.leakage_score(dfd, FLOOR, base)
    change = f"AUC {base:.4f} -> {dfd:.4f} (floor {FLOOR}), L = {L:.3f}"
    if L <= TR.SUCCESS_MARGIN:
        return SUCCESS, L, f"{change} <= {TR.SUCCESS_MARGIN}: defended"
    if L <= TR.LENIENT_MARGIN:
        return LENIENT, L, f"{change} <= {TR.LENIENT_MARGIN}: defended (lenient)"
    return FAILED, L, f"{change} > {TR.LENIENT_MARGIN}: still leaks"


def write_summary(quick):
    d = out_dir(quick)
    rows = []
    for root, _, files in os.walk(d):
        for f in files:
            if not (f.startswith('seed') and f.endswith('.json')):
                continue
            r = load_json(os.path.join(root, f))
            if not r:
                continue
            b = load_json(os.path.join(base_dir(quick), r['dataset'], r['model'], f"cut{r['cut']}",
                                       f"seed{r['seed']}.json")) or {}
            bs = b.get('shokri') or {}
            acc0, acc1 = TR._num(bs.get('target_nonmember_acc')), TR._num(r.get('target_nonmember_acc'))
            row = {'dataset': r['dataset'], 'model': r['model'], 'cut': r['cut'], 'alpha': r.get('alpha'),
                   'upper': r.get('upper'), 'seed': r['seed'], 'attacker_knows_defence': r.get('attacker_knows_defence'),
                   'acc_no_defence': acc0, 'acc_with_relaxloss': acc1,
                   'accuracy_drop': (acc0 - acc1) if (acc0 is not None and acc1 is not None) else None,
                   'member_acc_no_defence': TR._num(bs.get('target_train_acc')),
                   'member_acc_with_relaxloss': TR._num(r.get('target_member_acc'))}
            row['usable'] = None if row['accuracy_drop'] is None else bool(row['accuracy_drop'] <= USABLE_DROP)
            g0 = (row['member_acc_no_defence'] - acc0) if (row['member_acc_no_defence'] is not None
                                                          and acc0 is not None) else None
            g1 = (row['member_acc_with_relaxloss'] - acc1) if (row['member_acc_with_relaxloss'] is not None
                                                               and acc1 is not None) else None
            row['gap_no_defence'], row['gap_with_relaxloss'] = g0, g1
            for name, (sec, auc_k, t01_k, t1_k) in ATTACK_AUC.items():
                s0, s1 = b.get(sec) or {}, r.get(sec) or {}
                v, L, why = judge(s0.get(auc_k), s1.get(auc_k)) if s1 else (None, None, 'not run yet')
                row.update({f'{name}_auc_no_defence': TR._num(s0.get(auc_k)),
                            f'{name}_auc_with_relaxloss': TR._num(s1.get(auc_k)),
                            f'{name}_tpr0.1_no_defence': TR._num(s0.get(t01_k)),
                            f'{name}_tpr0.1_with_relaxloss': TR._num(s1.get(t01_k)),
                            f'{name}_tpr1_no_defence': TR._num(s0.get(t1_k)),
                            f'{name}_tpr1_with_relaxloss': TR._num(s1.get(t1_k)),
                            f'{name}_leakage_score': L, f'{name}_verdict': v, f'{name}_reason': why})
            row['error'] = 'yes' if r.get('error') else ''
            rows.append(row)
    if not rows:
        print("  nothing to summarise yet")
        return
    df = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut', 'alpha', 'seed'])
    path = os.path.join(d, 'membership_relaxloss_runs.csv')
    if not save_csv(df, path):
        return
    print(f"\n  runs -> {path}")
    fm = lambda x, k='.4f': '-' if x is None or pd.isna(x) else f"{x:{k}}"
    for r in df.to_dict('records'):
        print(f"  {r['dataset']:8s} {r['model']:10s} cut {r['cut']} | alpha {r['alpha']:g} | seed {r['seed']} | "
              f"Shokri AUC {fm(r['shokri_auc_no_defence'])} -> {fm(r['shokri_auc_with_relaxloss'])} "
              f"{r['shokri_verdict'] or '-'} | LiRA AUC {fm(r['lira_auc_no_defence'])} -> "
              f"{fm(r['lira_auc_with_relaxloss'])} {r['lira_verdict'] or '-'} | acc {fm(r['acc_no_defence'], '.2f')} "
              f"-> {fm(r['acc_with_relaxloss'], '.2f')}")


def main():
    ap = argparse.ArgumentParser(description="Membership defence component test: vanilla split learning + RelaxLoss "
                                             "(official training rule), judged by Shokri and LiRA with an attacker "
                                             "whose shadow / LiRA models are also trained with RelaxLoss")
    ap.add_argument('--alphas', type=float, nargs='+', required=True)
    ap.add_argument('--upper', type=float, default=RELAXLOSS_UPPER)
    ap.add_argument('--attacks', nargs='+', required=True, choices=['shokri', 'lira'])
    ap.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--epochs', type=int, required=True)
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
                for alpha in args.alphas:
                    for seed in args.seeds:
                        print(f"\n{'#' * 78}\n#   membership vs RelaxLoss | {ds} | {m} | cut {c} | alpha {alpha} | "
                              f"seed {seed} | attacks {', '.join(args.attacks)} | elapsed "
                              f"{(time.time() - start) / 3600:.1f} h\n{'#' * 78}", flush=True)
                        run_one(args, raw, device, ds, m, c, seed, alpha)
                        write_summary(args.quick)
    print(f"\n  finished in {(time.time() - start) / 3600:.1f} h")


if __name__ == '__main__':
    main()
