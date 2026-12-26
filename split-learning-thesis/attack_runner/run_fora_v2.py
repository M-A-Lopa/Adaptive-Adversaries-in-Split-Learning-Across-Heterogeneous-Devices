import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_r = HERE
while not os.path.exists(os.path.join(_r, 'config.py')) and os.path.dirname(_r) != _r:
    _r = os.path.dirname(_r)
for _p in (_r, HERE):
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
from all_attacks.fora_attack_v2 import FORAOfficialV2, FORA_AUX_SIZE

OUT_NAME = 'fora_v2_official'
BASELINES = os.path.join(MF.ROOT, 'util', 'undefended_baselines.csv')
OFFICIAL_ITERATIONS = 40000
QUICK = dict(iterations=30, aux=128, eval_images=8)


def out_root(quick, seed):
    return os.path.join(MF.ROOT, 'results', OUT_NAME + ('_quick' if quick else ''), f"seed{seed}")


def baseline_row(ds, model, cut):
    if not os.path.exists(BASELINES):
        return {}
    b = pd.read_csv(BASELINES, keep_default_na=False)
    r = b[(b.attack == 'fora') & (b.dataset == ds) & (b.model == model) & (b.cut.astype(int) == cut)]
    return r.iloc[0].to_dict() if len(r) else {}


def loader(ds, shuffle, drop_last, batch=None):
    return DataLoader(ds, batch_size=batch or Config.BATCH_SIZE, shuffle=shuffle, drop_last=drop_last, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def run_one(args, raw, ds, model, cut, seed):
    q = args.quick
    d = MF.config_dir(out_root(q, seed), ds, model, cut)
    os.makedirs(d, exist_ok=True)
    res_path = os.path.join(d, 'attack_fora_v2.json')
    if args.resume and os.path.exists(res_path) and 'error' not in (MF.load_json(res_path) or {}):
        print(f"  [resume] {ds} {model} cut {cut} seed {seed} already done")
        return MF.load_json(res_path)
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, model, cut
    Config.RESULTS_DIR = d
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    iterations = QUICK['iterations'] if q else args.iterations
    aux_size = QUICK['aux'] if q else args.aux_size
    eval_images = QUICK['eval_images'] if q else args.eval_images
    tee = MF.Tee(os.path.join(d, 'run_log.txt'), sys.stdout)
    result = None
    with contextlib.redirect_stdout(tee):
        print("\n" + "#" * 78)
        print(f"#  FORA v2 (official-code port) | {ds} | {model} | cut {cut} | seed {seed} | "
              f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        print("#" * 78)
        t0 = time.time()
        try:
            set_seed(seed)
            in_ch, img = MF.in_channels_of(ds), MF.image_size_of(ds)
            ctx = {'model': model, 'cut': cut, 'in_ch': in_ch, 'img': img, 'device': device}
            client, server = MF.build_split(ctx, Config.NUM_CLASSES)
            train_ds = raw['train_plain']
            aux_ds = Subset(raw['test_plain'], range(min(aux_size, len(raw['test_plain']))))
            tag = f"{model.lower()}_cut{cut}_{ds}"
            atk = FORAOfficialV2(client, server, in_ch, img, dataset=ds, tag=tag)
            set_seed(seed + 52)
            atk.run(loader(train_ds, True, True), loader(aux_ds, True, True), iterations)
            summary = atk.reconstruct(loader(train_ds, False, False), num_images=eval_images, tag=tag)
            summary['victim_test_accuracy'] = atk.victim_accuracy(loader(raw['test_plain'], False, False, 256))
            g = torch.Generator().manual_seed(seed)
            fixed_idx = torch.randperm(len(train_ds), generator=g)[:8].tolist()
            fixed_x = torch.stack([train_ds[i][0] for i in fixed_idx])
            torch.save(atk.reconstruct_batch(fixed_x), os.path.join(d, 'recon_fora_v2.pt'))
            summary.update(iterations=iterations, aux_size=aux_size, eval_images=eval_images, seed=seed, a=atk.a,
                           substitute='VGG-style (official)', substitute_cfg=str(atk.vgg_cfg),
                           smashed_shape=f"({atk.channels}, {atk.spatial}, {atk.spatial})")
            print(f"  Victim test accuracy (trained during the attack): {summary['victim_test_accuracy']:.2f}%")
            result = {'summary': summary, 'history': atk.history, 'seconds': time.time() - t0}
            MF.save_json(res_path, result)
            pd.DataFrame(atk.history).to_csv(os.path.join(d, 'history_fora_v2.csv'), index=False)
        except Exception:
            err = traceback.format_exc()
            print(err)
            MF.save_json(res_path, {'error': err, 'seconds': time.time() - t0})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tee.close()
    return result


def write_summary(quick, seed, datasets, models, cuts):
    root = out_root(quick, seed)
    rows = []
    for ds in datasets:
        for m in models:
            for c in cuts:
                r = MF.load_json(os.path.join(MF.config_dir(root, ds, m, c), 'attack_fora_v2.json'))
                if r is None:
                    continue
                s = r.get('summary', {}) if isinstance(r, dict) else {}
                b = baseline_row(ds, m, c)
                floor = TR._num(b.get('floor'))
                ssim = TR._num(s.get('ssim'))
                rows.append({'dataset': ds, 'model': m, 'cut': c, 'seed': seed, 'fora_v2_ssim': ssim,
                             'fora_v2_psnr': s.get('psnr'), 'fora_v2_mse': s.get('mse'),
                             'reference_ssim_upper_bound': s.get('reference_ssim'),
                             'output_spread': s.get('recon_std'), 'floor': floor,
                             'gap_above_floor': (ssim - floor) if (ssim is not None and floor is not None) else None,
                             'min_gap': TR.MIN_GAP['ssim'], 'fora_v2_valid': TR.attack_valid(ssim, floor, 'ssim'),
                             'fora_v1_ssim': TR._num(b.get('value')), 'fora_v1_valid': b.get('valid'),
                             'victim_test_accuracy': s.get('victim_test_accuracy'), 'iterations': s.get('iterations'),
                             'aux_size': s.get('aux_size'), 'smashed_shape': s.get('smashed_shape'),
                             'substitute_cfg': s.get('substitute_cfg'), 'error': 'yes' if 'error' in r else ''})
    if not rows:
        print("  nothing to summarise yet")
        return
    path = os.path.join(root, f"fora_v2_summary_seed{seed}.csv")
    df = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut'])
    df.to_csv(path, index=False)
    print(f"\n  summary -> {path}")
    for r in df.to_dict('records'):
        v2 = '-' if r['fora_v2_ssim'] is None or pd.isna(r['fora_v2_ssim']) else f"{r['fora_v2_ssim']:.3f}"
        v1 = '-' if r['fora_v1_ssim'] is None or pd.isna(r['fora_v1_ssim']) else f"{r['fora_v1_ssim']:.3f}"
        fl = '-' if r['floor'] is None or pd.isna(r['floor']) else f"{r['floor']:.3f}"
        print(f"  {r['dataset']:8s} {r['model']:10s} cut {r['cut']} | v1 SSIM {v1} -> v2 SSIM {v2} | floor {fl} | "
              f"works now: {r['fora_v2_valid']}")


def main():
    ap = argparse.ArgumentParser(description="FORA v2: port of the official FORA code (attack runs while the victim "
                                             "trains from scratch, VGG-style substitute, official decoder, "
                                             "discriminator and MK-MMD)")
    ap.add_argument('--datasets', nargs='+', default=MF.DATASETS, choices=MF.DATASETS)
    ap.add_argument('--models', nargs='+', default=MF.MODELS, choices=MF.MODELS)
    ap.add_argument('--cuts', type=int, nargs='+', default=MF.CUTS, choices=MF.CUTS)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--iterations', type=int, default=OFFICIAL_ITERATIONS)
    ap.add_argument('--aux-size', type=int, default=FORA_AUX_SIZE)
    ap.add_argument('--eval-images', type=int, default=32)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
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
                    print(f"\n[fora v2] {ds} {m} cut {c} seed {seed} (elapsed {(time.time() - start) / 3600:.1f} h)")
                    run_one(args, raw, ds, m, c, seed)
                    write_summary(args.quick, seed, args.datasets, args.models, args.cuts)
    print(f"\n[fora v2] finished in {(time.time() - start) / 3600:.1f} h")


if __name__ == '__main__':
    main()
