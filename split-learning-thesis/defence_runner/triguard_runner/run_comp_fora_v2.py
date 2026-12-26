import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_root(start):
    d = start
    while True:
        if os.path.exists(os.path.join(d, 'config.py')):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(start)
        d = parent


ROOT = _find_root(HERE)
for _p in (os.path.join(ROOT, 'ablation'), os.path.join(ROOT, 'attack_runner'), HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import json
import time
import argparse
import traceback
import contextlib
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import Subset, DataLoader

from config import Config
import main_final as MF
from util.split_env import load_raw_datasets, set_seed
from util import threshold_rule as TR
from all_attacks.fora_attack_v2 import FORA_AUX_SIZE
import comp_fora_v2 as CF
import defended_engine as E

OUT_NAME = 'comp_fora_v2_triguard'
UNDEFENDED_NAME = 'fora_v2_official'
BASELINES = os.path.join(ROOT, 'util', 'undefended_baselines.csv')
QUICK = dict(iterations=30, aux=128, eval_images=8)
USABLE_DROP = 5.0
ORIG_RESULTS_DIR = Config.RESULTS_DIR
BUDGET = {'iterations': None}


def out_root(quick, seed):
    it = BUDGET['iterations']
    name = OUT_NAME + (f"_it{it}" if it else '') + ('_quick' if quick else '')
    return os.path.join(ROOT, 'results', name, f"seed{seed}")


def part_result(quick, seed, ds, model, cut, part):
    r = MF.load_json(os.path.join(MF.config_dir(out_root(quick, seed), ds, model, cut), part, 'attack_fora_v2.json'))
    if not isinstance(r, dict) or 'error' in r or 'summary' not in r:
        return None
    return r['summary']


def comparison_base(quick, seed, ds, model, cut):
    own = part_result(quick, seed, ds, model, cut, 'none')
    if own is not None:
        return own, 'no-defence run in this folder (same budget)'
    off = undefended(quick, seed, ds, model, cut)
    if off is None:
        return None, 'no no-defence result'
    it = BUDGET['iterations']
    if it and int(off.get('iterations') or 0) != int(it):
        return None, (f"no-defence result in {UNDEFENDED_NAME} used {off.get('iterations')} iterations, not {it}; "
                      f"add 'none' to --parts")
    return off, f"{UNDEFENDED_NAME} (same budget)"


def undefended_path(quick, seed, ds, model, cut):
    root = os.path.join(ROOT, 'results', UNDEFENDED_NAME + ('_quick' if quick else ''), f"seed{seed}")
    return os.path.join(MF.config_dir(root, ds, model, cut), 'attack_fora_v2.json')


def floor_of(ds, model, cut):
    if not os.path.exists(BASELINES):
        return None
    b = pd.read_csv(BASELINES, keep_default_na=False)
    r = b[(b.attack == 'fora') & (b.dataset == ds) & (b.model == model) & (b.cut.astype(int) == cut)]
    return TR._num(r.iloc[0]['floor']) if len(r) else None


def undefended(quick, seed, ds, model, cut):
    r = MF.load_json(undefended_path(quick, seed, ds, model, cut))
    if not isinstance(r, dict) or 'error' in r or 'summary' not in r:
        return None
    return r['summary']


def loader(ds, shuffle, drop_last, batch=None):
    return DataLoader(ds, batch_size=batch or Config.BATCH_SIZE, shuffle=shuffle, drop_last=drop_last, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def run_one(args, raw, ds, model, cut, seed, part, base):
    q = args.quick
    d = os.path.join(MF.config_dir(out_root(q, seed), ds, model, cut), part)
    os.makedirs(d, exist_ok=True)
    res_path = os.path.join(d, 'attack_fora_v2.json')
    if args.resume and os.path.exists(res_path) and 'error' not in (MF.load_json(res_path) or {}):
        print(f"  [resume] {ds} {model} cut {cut} seed {seed} {part} already done")
        return
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, model, cut
    Config.RESULTS_DIR = ORIG_RESULTS_DIR
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    if q:
        iterations, aux_size, eval_images = QUICK['iterations'], QUICK['aux'], QUICK['eval_images']
    else:
        iterations = args.iterations or int((base or {}).get('iterations') or 40000)
        aux_size = args.aux_size or int((base or {}).get('aux_size') or FORA_AUX_SIZE)
        eval_images = args.eval_images or int((base or {}).get('eval_images') or 32)
    spec = CF.PARTS[part]
    tee = MF.Tee(os.path.join(d, 'run_log.txt'), sys.stdout)
    with contextlib.redirect_stdout(tee):
        print("\n" + "#" * 78)
        print(f"#  FORA v2 vs TriGuard v2 part '{part}' | {ds} | {model} | cut {cut} | seed {seed} | "
              f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"#  {spec['name']}")
        print("#" * 78)
        t0 = time.time()
        try:
            set_seed(seed)
            in_ch, img = MF.in_channels_of(ds), MF.image_size_of(ds)
            ctx = {'model': model, 'cut': cut, 'in_ch': in_ch, 'img': img, 'device': device}
            client, server = MF.build_split(ctx, Config.NUM_CLASSES)
            enc = ''
            if spec['frozen']:
                client, enc = CF.load_frozen(client, device)
                print(f"  frozen pretrained client: {enc}")
            Config.RESULTS_DIR = d
            train_ds = raw['train_plain']
            aux_ds = Subset(raw['test_plain'], range(min(aux_size, len(raw['test_plain']))))
            tag = f"{model.lower()}_cut{cut}_{ds}_{part}"
            atk = CF.DefendedFORAV2(client, server, in_ch, img, dataset=ds, tag=tag, frozen=spec['frozen'],
                                    shares=spec['shares'])
            set_seed(seed + 52)
            atk.run(loader(train_ds, True, True), loader(aux_ds, True, True), iterations)
            summary = atk.reconstruct(loader(train_ds, False, False), num_images=eval_images, tag=tag)
            summary['victim_test_accuracy'] = atk.victim_accuracy(loader(raw['test_plain'], False, False, 256))
            g = torch.Generator().manual_seed(seed)
            fixed_idx = torch.randperm(len(train_ds), generator=g)[:8].tolist()
            fixed_x = torch.stack([train_ds[i][0] for i in fixed_idx])
            torch.save(atk.reconstruct_batch(fixed_x), os.path.join(d, 'recon_fora_v2.pt'))
            summary.update(iterations=iterations, aux_size=aux_size, eval_images=eval_images, seed=seed, part=part,
                           part_name=spec['name'], frozen=spec['frozen'], shares=spec['shares'],
                           frozen_encoder=enc, not_used=CF.NOT_USED,
                           smashed_shape=f"({atk.channels}, {atk.spatial}, {atk.spatial})")
            print(f"  Victim test accuracy (trained during the attack): {summary['victim_test_accuracy']:.2f}%")
            print(f"  Skipped attacker steps (non-finite loss): {summary['skipped_steps']}")
            MF.save_json(res_path, {'summary': summary, 'history': atk.history, 'seconds': time.time() - t0})
            pd.DataFrame(atk.history).to_csv(os.path.join(d, 'history_fora_v2.csv'), index=False)
        except Exception:
            err = traceback.format_exc()
            print(err)
            MF.save_json(res_path, {'error': err, 'seconds': time.time() - t0})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tee.close()


def write_summary(quick, seed, datasets, models, cuts):
    rows = []
    for ds in datasets:
        for m in models:
            for c in cuts:
                base, base_src = comparison_base(quick, seed, ds, m, c)
                base = base or {}
                floor = floor_of(ds, m, c)
                b_ssim, b_acc = TR._num(base.get('ssim')), TR._num(base.get('victim_test_accuracy'))
                for part in CF.PARTS:
                    path = os.path.join(MF.config_dir(out_root(quick, seed), ds, m, c), part, 'attack_fora_v2.json')
                    r = MF.load_json(path)
                    if r is None:
                        continue
                    s = r.get('summary', {}) if isinstance(r, dict) else {}
                    ssim, acc = TR._num(s.get('ssim')), TR._num(s.get('victim_test_accuracy'))
                    if part == 'none':
                        v = 'attack works' if TR.attack_valid(ssim, floor, 'ssim') else 'attack does not work'
                        why, L = 'no-defence run (the reference for the other parts)', None
                    else:
                        v, why, L = E.judge('reconstruction', b_ssim, floor, ssim)
                    drop = (b_acc - acc) if (b_acc is not None and acc is not None) else None
                    sk = s.get('skipped_steps') or {}
                    rows.append({'dataset': ds, 'model': m, 'cut': c, 'seed': seed, 'part': part,
                                 'part_name': CF.PARTS[part]['name'], 'ssim_no_defence': b_ssim,
                                 'ssim_with_part': ssim, 'floor': floor, 'leakage_score': L, 'verdict': v,
                                 'reason': why, 'reference_ssim_with_part': s.get('reference_ssim'),
                                 'reference_ssim_no_defence': base.get('reference_ssim'),
                                 'psnr_with_part': s.get('psnr'), 'output_spread': s.get('recon_std'),
                                 'victim_acc_no_defence': b_acc, 'victim_acc_with_part': acc,
                                 'accuracy_drop': drop, 'usable': None if drop is None else bool(drop <= USABLE_DROP),
                                 'skipped_attacker_steps': sum(sk.values()) if isinstance(sk, dict) else None,
                                 'iterations': s.get('iterations'), 'iterations_no_defence': base.get('iterations'),
                                 'compared_with': base_src,
                                 'not_used_parts': CF.NOT_USED, 'error': 'yes' if 'error' in r else ''})
    if not rows:
        print("  nothing to summarise yet")
        return
    df = pd.DataFrame(rows)
    df['part'] = pd.Categorical(df['part'], list(CF.PARTS))
    df = df.sort_values(['dataset', 'model', 'cut', 'part'])
    path = os.path.join(out_root(quick, seed), f"fora_v2_components_seed{seed}.csv")
    df.to_csv(path, index=False)
    print(f"\n  summary -> {path}")
    f = lambda x, k='.3f': '-' if x is None or pd.isna(x) else f"{x:{k}}"
    for r in df.to_dict('records'):
        print(f"  {r['dataset']:8s} {r['model']:10s} cut {r['cut']} | {str(r['part']):6s} | SSIM {f(r['ssim_no_defence'])}"
              f" -> {f(r['ssim_with_part'])} (floor {f(r['floor'])}) | L {f(r['leakage_score'])} | {r['verdict']} | "
              f"acc {f(r['victim_acc_no_defence'], '.2f')} -> {f(r['victim_acc_with_part'], '.2f')}")


def main():
    ap = argparse.ArgumentParser(description="Component test: FORA v2 (official-code port) against the TriGuard v2 "
                                             "parts that act on it (frozen client, secret-shared smashed data)")
    ap.add_argument('--parts', nargs='+', required=True, choices=list(CF.PARTS))
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--datasets', nargs='+', default=MF.DATASETS, choices=MF.DATASETS)
    ap.add_argument('--models', nargs='+', default=MF.MODELS, choices=MF.MODELS)
    ap.add_argument('--cuts', type=int, nargs='+', default=MF.CUTS, choices=MF.CUTS)
    ap.add_argument('--iterations', type=int, default=None,
                    help="default: same as the no-defence run in fora_v2_official; any other value writes to its "
                         "own folder and needs 'none' in --parts")
    ap.add_argument('--aux-size', type=int, default=None, help='default: same as the no-defence run')
    ap.add_argument('--eval-images', type=int, default=None, help='default: same as the no-defence run')
    ap.add_argument('--include-invalid', action='store_true',
                    help='also run configurations where FORA v2 does not work without a defence')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    BUDGET['iterations'] = None if args.quick else args.iterations
    args.parts = [p for p in CF.PARTS if p in args.parts]
    for seed in args.seeds:
        os.makedirs(out_root(args.quick, seed), exist_ok=True)
    if args.summary:
        for seed in args.seeds:
            write_summary(args.quick, seed, args.datasets, args.models, args.cuts)
        return
    start = time.time()
    for ds in args.datasets:
        raw = load_raw_datasets(ds)
        for m in args.models:
            for c in args.cuts:
                for seed in args.seeds:
                    floor = floor_of(ds, m, c)
                    parts = list(args.parts)
                    if 'none' in parts:
                        print(f"\n[fora v2 components] {ds} {m} cut {c} seed {seed} none "
                              f"(elapsed {(time.time() - start) / 3600:.1f} h)")
                        run_one(args, raw, ds, m, c, seed, 'none', None)
                        write_summary(args.quick, seed, MF.DATASETS, MF.MODELS, MF.CUTS)
                        parts.remove('none')
                    if not parts:
                        continue
                    base, src = comparison_base(args.quick, seed, ds, m, c)
                    if base is None and not args.quick:
                        print(f"\n[skip] {ds} {m} cut {c} seed {seed}: {src}")
                        continue
                    valid = TR.attack_valid(TR._num((base or {}).get('ssim')), floor, 'ssim')
                    if not valid and not args.quick and not args.include_invalid:
                        print(f"\n[skip] {ds} {m} cut {c} seed {seed}: FORA v2 does not work here without a "
                              f"defence at this budget (SSIM {base.get('ssim'):.3f}, floor {floor}, from {src}), "
                              f"nothing to defend")
                        continue
                    for part in parts:
                        print(f"\n[fora v2 components] {ds} {m} cut {c} seed {seed} {part} "
                              f"(elapsed {(time.time() - start) / 3600:.1f} h)")
                        run_one(args, raw, ds, m, c, seed, part, base)
                        write_summary(args.quick, seed, MF.DATASETS, MF.MODELS, MF.CUTS)
    print(f"\n[fora v2 components] finished in {(time.time() - start) / 3600:.1f} h")


if __name__ == '__main__':
    main()
