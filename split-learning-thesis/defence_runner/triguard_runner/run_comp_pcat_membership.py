import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
_r = HERE
while not os.path.exists(os.path.join(_r, 'config.py')) and os.path.dirname(_r) != _r:
    _r = os.path.dirname(_r)
for _p in (_r, os.path.join(_r, 'ablation'), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import comp_common as CC
import comp_pcat_mia as PM
from comp_common import Config, E


def run_pcat(ctx, state, args, quick):
    rf = CC.ResultFile('pcat', 'pcat', quick)
    b = E.baseline('pcat')
    rake_cache = {}
    ref_key = 'triguard_frozen_no_component'
    for job in PM.pcat_jobs(ctx, state, args):
        key, name, src, lvl, val, _ = job
        if args.only and key not in args.only and key != ref_key:
            continue
        if args.resume and rf.done('pcat', key, lvl):
            print(f"  [resume] pcat | {key} [{lvl}] already done", flush=True)
            continue
        print(f"\n{'-' * 78}\n  PCAT | {name} [{lvl}] | {Config.MODEL_NAME} cut {Config.CUT_LAYER} {Config.DATASET}"
              f"\n{'-' * 78}", flush=True)
        CC.set_seed(args.seed)
        t0 = time.time()
        try:
            m, acc, note = PM.run_pcat_job(ctx, job, state, args, rake_cache)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> {key} [{lvl}] failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        ref = rf.get('pcat', ref_key, 'none')
        without = m if key == ref_key else (CC.fnum(ref['metric_with_component']) if ref else None)
        acc_wo = acc if key == ref_key else (CC.fnum(ref['accuracy_with_component']) if ref else None)
        row = CC.build_row('pcat', key, src, lvl, val, b['value'], b['floor'], without, m, b.get('base_acc'),
                           acc_wo, acc, b.get('base_acc'), note, seconds=round(time.time() - t0), quick=quick)
        if key == ref_key:
            row['responsibility'] = 'reference (TriGuard frozen without any added component)'
        rf.put(row)
        CC.print_row(row)
    if (not args.only or 'model_rake_r2_paper' in args.only) and not (args.resume and rf.done(
            'label_leakage', 'model_rake_r2_paper', 'none')):
        print(f"\n  label leakage with Model Rake R2 (client trains again)", flush=True)
        CC.set_seed(args.seed)
        t0 = time.time()
        try:
            auc = PM.rake_r2_label_leakage(ctx, args)
            bl = E.baseline('label_leakage')
            row = CC.build_row('label_leakage', 'model_rake_r2_paper', 'Model Rake R2 side effect', 'none', None,
                               bl['value'], bl['floor'], 0.5, auc, None, None, None, None,
                               'without = TriGuard frozen (no gradient reaches the client, AUC 0.5)',
                               seconds=round(time.time() - t0), quick=quick)
            row['responsibility'] = 'side-effect check: does label leakage come back?'
            rf.put(row)
            CC.print_row(row)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> R2 label leakage failed: {type(exc).__name__}: {exc}", flush=True)
    print(f"\n  saved -> {rf.path}", flush=True)


def run_membership(ctx, state, args, quick):
    rf = CC.ResultFile('membership', 'membership', quick)
    b = E.baseline('membership')
    ref_key = 'triguard_frozen_no_component'
    for job in PM.mia_jobs(ctx, state):
        key, name, src, lvl, val, _ = job
        if args.only and key not in args.only and key != ref_key:
            continue
        if args.resume and rf.done('membership', key, lvl):
            print(f"  [resume] membership | {key} [{lvl}] already done", flush=True)
            continue
        print(f"\n{'-' * 78}\n  MEMBERSHIP | {name} [{lvl}] | {Config.MODEL_NAME} cut {Config.CUT_LAYER} "
              f"{Config.DATASET}\n{'-' * 78}", flush=True)
        CC.set_seed(args.seed)
        t0 = time.time()
        try:
            m, acc, note, N, ep = PM.run_mia_job(ctx, job, state)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> {key} [{lvl}] failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        ref = rf.get('membership', ref_key, 'none')
        without = m if key == ref_key else (CC.fnum(ref['metric_with_component']) if ref else None)
        acc_wo = acc if key == ref_key else (CC.fnum(ref['accuracy_with_component']) if ref else None)
        acc_nd = PM.no_defence_nonmember_acc(N, ep)
        acc_ref = acc_nd if acc_nd is not None else acc_wo
        note = note + ' | accuracy = target accuracy on non-members (unseen records)'
        row = CC.build_row('membership', key, src, lvl, val, b['value'], b['floor'], without, m, acc_nd, acc_wo, acc,
                           acc_ref, note, seconds=round(time.time() - t0), quick=quick)
        if key == ref_key:
            row['responsibility'] = 'reference (TriGuard frozen without any added component)'
        rf.put(row)
        CC.print_row(row)
    print(f"\n  saved -> {rf.path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Component test inside frozen TriGuard: PCAT and membership inference")
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--attacks', nargs='+', default=['pcat', 'membership'], choices=['pcat', 'membership'])
    ap.add_argument('--victim-epochs', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--only', nargs='+', default=None, help='run only these component keys (reference always kept)')
    ap.add_argument('--rake-pretrain-epochs', type=int, default=None)
    ap.add_argument('--rake-pretrain-lr', type=float, default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    Config.EPOCHS = args.victim_epochs
    for ds in args.datasets:
        for m in args.models:
            for c in args.cuts:
                CC.set_config(ds, m, c)
                todo = [a for a in args.attacks if E.is_valid(a)]
                skip = [a for a in args.attacks if a not in todo]
                print(f"\n{'#' * 78}\n#   component test | {m} | cut {c} | {ds} | seed {args.seed} | victim epochs "
                      f"{args.victim_epochs}\n#   run: {', '.join(todo) or '(nothing)'}"
                      + (f"\n#   skipped (attack does not work without a defence here): {', '.join(skip)}" if skip else '')
                      + f"\n{'#' * 78}", flush=True)
                if not todo:
                    continue
                S = CC.settings(args.quick)
                CC.set_seed(args.seed)
                ctx = CC.make_ctx(S, need_raw=True)
                state = CC.encoder_state(ctx['device'])
                if 'pcat' in todo:
                    run_pcat(ctx, state, args, args.quick)
                if 'membership' in todo:
                    run_membership(ctx, state, args, args.quick)


if __name__ == '__main__':
    main()
