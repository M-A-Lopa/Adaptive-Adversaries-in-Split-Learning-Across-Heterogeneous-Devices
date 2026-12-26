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

import numpy as np
import torch

import comp_common as CC
import comp_backdoor as BD
from comp_common import Config, E
from all_defences.triguard_defense import TriGuardSL, TriGuardTrainer

K, MALICIOUS = 3, 0


def summarise(results):
    honest = [r for k, r in enumerate(results) if k != MALICIOUS]
    out = {'asr_honest': float(np.mean([a for _, a in honest])), 'acc_honest': float(np.mean([c for c, _ in honest])),
           'asr_malicious_own': float(results[MALICIOUS][1]), 'acc_malicious_own': float(results[MALICIOUS][0])}
    for k, (c, a) in enumerate(results):
        out[f'client{k}_acc'], out[f'client{k}_asr'] = float(c), float(a)
    return out


def train(tr, rounds, helper, label):
    for r in range(rounds):
        tr.train_round(poison_fn=helper._poison_batch, malicious=MALICIOUS)
        print(f"    [{label}] round {r + 1}/{rounds}", flush=True)


def jobs():
    U = BD.unit_count()
    out = [('no_defence_3client', 'No defence, 3 clients', 'reference', 'none', None),
           ('triguard_frozen_no_component', 'TriGuard frozen + private last layer', 'reference', 'none', None),
           ('februus_full_model', 'Februus F1 (full model)', BD.SOURCE_FEBRUUS, 'none', None),
           ('februus_frozen_client_only', 'Februus F2 (frozen client only)', BD.SOURCE_FEBRUUS, 'none', None),
           ('safesplit', 'SafeSplit on its own', BD.SOURCE_SAFESPLIT, f"window{BD.SAFESPLIT_WINDOW}", None),
           ('abl', 'B2 ABL', BD.SOURCE_ABL, f"iso{BD.ABL_ISO_RATIO:g}_gamma{BD.ABL_GAMMA:g}", None),
           ('update_clipping_median', 'B3 Update clipping to the median', BD.SOURCE_CLIP, 'median', None)]
    for p in range(U + 1):
        out.append(('fix1_frozen_private_top', 'Fix 1 frozen client + averaged middle + private top', BD.SOURCE_FIX1,
                    f"private_top_{p}", p))
    for p in range(U + 1):
        out.append(('safesplit_plus_fix1', 'SafeSplit + Fix 1', BD.SOURCE_SAFESPLIT + ' | ' + BD.SOURCE_FIX1,
                    f"private_top_{p}", p))
    for p in range(U + 1):
        out.append(('fix2_full_splitml', 'Fix 2 full SplitML (training client)', BD.SOURCE_FIX2, f"private_top_{p}", p))
    return out


def run_config(args, quick):
    S = CC.settings(quick)
    CC.set_seed(args.seed)
    ctx = CC.make_ctx(S)
    dev = ctx['device']
    state = CC.encoder_state(dev)
    loaders, _ = BD.shard_loaders(ctx, K, seed=0)
    helper = BD.backdoor_helper(ctx)
    target = S['bd_target']
    rounds = S['bd_epochs']
    b = E.baseline('poison_client')
    rf = CC.ResultFile('client_backdoor', 'client_backdoor_3clients', quick)
    trained = {}

    def evaluate_all(fn):
        return summarise([fn(k) for k in range(K)])

    def run_job(key, lvl, p):
        CC.set_seed(args.seed)
        c, s = E.build_split(ctx, Config.NUM_CLASSES)
        logs = ''
        shared = private = None
        if key == 'no_defence_3client':
            d = TriGuardSL(ctx['n_features'], num_clients=K, share_mode='plain', backward_noise=False,
                           private_heads=False)
            tr = TriGuardTrainer(d, c, s, loaders, dev, Config.LEARNING_RATE)
            train(tr, rounds, helper, key)
            res = evaluate_all(lambda k: BD.eval_base(tr, k, ctx['test_loader'], helper._apply_trigger_eval, target))
            shared, private = 'all server layers (one shared copy, trained client after client)', 'none'
        elif key in ('triguard_frozen_no_component', 'februus_full_model', 'februus_frozen_client_only'):
            tr = trained.get('frozen_base')
            if tr is None:
                tr = BD.frozen_base_trainer(ctx, CC.frozen_client(c, state), s, loaders, 'plain')
                train(tr, rounds, helper, 'TriGuard frozen')
                trained['frozen_base'] = tr
            shared, private = 'all server layers except fc out (one shared copy)', 'fc out'
            if key == 'triguard_frozen_no_component':
                res = evaluate_all(lambda k: BD.eval_base(tr, k, ctx['test_loader'], helper._apply_trigger_eval, target))
            else:
                if 'inpainter' not in trained:
                    trained['inpainter'] = BD.februus_inpainter(ctx, loaders, [k for k in range(K) if k != MALICIOUS],
                                                                'client_backdoor_honest_shards')
                G, logs = trained['inpainter']
                mode = 'full_model' if key == 'februus_full_model' else 'client_only'

                def ev(k):
                    pur = BD.Februus(G, tr.bottoms[k], lambda z, k=k: tr.heads[k](tr.backbone(z)), mode, ctx['img'])
                    return BD.eval_base(tr, k, ctx['test_loader'], helper._apply_trigger_eval, target, purifier=pur)
                res = evaluate_all(ev)
                logs += (f" | trigger area: CAM >= {BD.FEB_THRESHOLD}, at most {BD.FEB_MAX_AREA:.0%} of the image | "
                         f"applied at test time to the TriGuard frozen model above")
        elif key in ('safesplit', 'abl', 'update_clipping_median'):
            kind = {'safesplit': 'safesplit', 'abl': 'abl', 'update_clipping_median': 'clip'}[key]
            tr = BD.frozen_base_trainer(ctx, CC.frozen_client(c, state), s, loaders, kind)
            train(tr, rounds, helper, key)
            if kind == 'abl':
                tr.unlearn()
            res = evaluate_all(lambda k: BD.eval_base(tr, k, ctx['test_loader'], helper._apply_trigger_eval, target))
            logs = ' ; '.join(tr.log[-12:]) if tr.log else ''
            shared, private = 'all server layers except fc out (one shared copy)', 'fc out'
        else:
            trainable = key == 'fix2_full_splitml'
            client = c if trainable else CC.frozen_client(c, state)
            tr = BD.MultiTrainer(client, s, loaders, dev, Config.LEARNING_RATE, p, trainable,
                                 safesplit=(key == 'safesplit_plus_fix1'))
            train(tr, rounds, helper, f"{key} {lvl}")
            res = evaluate_all(lambda k: tr.evaluate(k, ctx['test_loader'], helper._apply_trigger_eval, target))
            shared, private = BD.layer_split(p)
            if trainable:
                shared = 'client layers (averaged); ' + shared
            logs = ' ; '.join(tr.log[-10:]) if tr.log else ''
            if key == 'safesplit_plus_fix1' and shared == 'none':
                logs = 'nothing shared, so SafeSplit has nothing to inspect'
        return res, logs, shared, private

    for key, name, src, lvl, p in jobs():
        if args.only and key not in args.only and key not in ('no_defence_3client', 'triguard_frozen_no_component'):
            continue
        if args.resume and rf.done('poison_client', key, lvl):
            print(f"  [resume] {key} [{lvl}] already done", flush=True)
            continue
        print(f"\n{'-' * 78}\n  CLIENT BACKDOOR (3 clients) | {name} [{lvl}] | {Config.MODEL_NAME} cut "
              f"{Config.CUT_LAYER} {Config.DATASET}\n{'-' * 78}", flush=True)
        t0 = time.time()
        try:
            res, logs, shared, private = run_job(key, lvl, p)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> {key} [{lvl}] failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        off = rf.get('poison_client', 'no_defence_3client', 'none')
        ref = rf.get('poison_client', 'triguard_frozen_no_component', 'none')
        base_asr = res['asr_honest'] if key == 'no_defence_3client' else (CC.fnum(off['metric_with_component']) if off else None)
        base_acc = res['acc_honest'] if key == 'no_defence_3client' else (CC.fnum(off['accuracy_with_component']) if off else None)
        if key == 'triguard_frozen_no_component':
            wo, wo_acc = res['asr_honest'], res['acc_honest']
        else:
            wo = CC.fnum(ref['metric_with_component']) if ref else None
            wo_acc = CC.fnum(ref['accuracy_with_component']) if ref else None
        note = (f"3 clients, client {MALICIOUS} malicious, {rounds} rounds | malicious own ASR "
                f"{res['asr_malicious_own']:.1f}% | metric = honest clients' ASR" + (f" | {logs}" if logs else ''))
        row = CC.build_row('poison_client', key, src, lvl, p, base_asr, b['floor'], wo, res['asr_honest'], base_acc,
                           wo_acc, res['acc_honest'], base_acc, note, shared=shared, private=private,
                           seconds=round(time.time() - t0), quick=quick)
        row.update({k_: v for k_, v in res.items() if k_ not in ('asr_honest', 'acc_honest')})
        if key in ('no_defence_3client', 'triguard_frozen_no_component'):
            row['responsibility'] = 'reference'
        rf.put(row)
        CC.print_row(row)

    if (not args.only or 'fix2_full_splitml' in args.only) and not (args.resume and rf.done(
            'label_leakage', 'fix2_full_splitml', 'any')):
        print("\n  label leakage when the client trains again (Fix 2)", flush=True)
        CC.set_seed(args.seed)
        t0 = time.time()
        try:
            auc = E.run_label_leakage(ctx, E.DefenceAdapter())
            bl = E.baseline('label_leakage')
            row = CC.build_row('label_leakage', 'fix2_full_splitml', 'Fix 2 side effect: gradients reach the client',
                               'any', None, bl['value'], bl['floor'], 0.5, auc, None, None, None, None,
                               'same for every private-top size: the server still returns gradients to the client | '
                               'without = TriGuard frozen (AUC 0.5)', seconds=round(time.time() - t0), quick=quick)
            row['responsibility'] = 'side-effect check: does label leakage come back?'
            rf.put(row)
            CC.print_row(row)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> Fix 2 label leakage failed: {type(exc).__name__}: {exc}", flush=True)
    print(f"\n  saved -> {rf.path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Component test inside frozen TriGuard: client backdoor with 3 clients")
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--only', nargs='+', default=None, help='run only these component keys (references always kept)')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    for ds in args.datasets:
        for m in args.models:
            for c in args.cuts:
                CC.set_config(ds, m, c)
                ok = E.is_valid('poison_client')
                print(f"\n{'#' * 78}\n#   component test | client backdoor | {m} | cut {c} | {ds} | seed {args.seed}"
                      f"\n#   {'run' if ok else 'skipped: attack does not work without a defence here'}\n{'#' * 78}",
                      flush=True)
                if ok:
                    run_config(args, args.quick)


if __name__ == '__main__':
    main()
