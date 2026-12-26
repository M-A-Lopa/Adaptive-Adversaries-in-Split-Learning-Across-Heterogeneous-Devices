import os
import sys
import glob
import shutil

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(ROOT, 'config.py')) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
from config import Config
from dataset import DatasetLoader
import all_attacks.fsha_attack as FS
from util.threshold_rule import leakage_score, SUCCESS_MARGIN, LENIENT_MARGIN, MIN_GAP

RECON = ('whitebox', 'ae_decoder', 'fsha', 'fora')
DATASETS = ('MNIST', 'CIFAR10')
N_IMAGES = 32
BASELINES = os.path.join(ROOT, 'util', 'undefended_baselines.csv')
VALID = os.path.join(ROOT, 'util', 'valid_configs.csv')
RESULTS = os.path.join(ROOT, 'results')
CHANNEL_MEAN = {'MNIST': [0.1307], 'CIFAR10': [0.4914, 0.4822, 0.4465]}
NOT_VALID = "attack does not succeed undefended in this config (attack phase, updated floor)"


def test_images(dataset):
    ds = DatasetLoader(dataset_name=dataset).test_loader.dataset
    out, seen = [], 0
    for x, _ in DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False):
        out.append(FS.denormalize(x, dataset))
        seen += x.shape[0]
        if seen >= N_IMAGES:
            break
    return torch.cat(out)[:N_IMAGES]


def constant_floors(dataset):
    imgs = test_images(dataset)
    shape = (1,) + tuple(imgs.shape[1:])
    guesses = {'black': torch.zeros(shape), 'white': torch.ones(shape), 'grey': torch.full(shape, 0.5),
               'mean_intensity': torch.tensor(CHANNEL_MEAN[dataset]).view(1, -1, 1, 1).expand(shape).clone()}
    return {k: float(np.mean([FS.compute_ssim(imgs[i:i + 1], g) for i in range(len(imgs))]))
            for k, g in guesses.items()}


def new_floors():
    b = pd.read_csv(BASELINES)
    out = {}
    for ds in DATASETS:
        old = float(b[(b.dataset == ds) & b.attack.isin(RECON)].floor.max())
        cands = constant_floors(ds)
        cands['mean_image (old floor)'] = old
        best = max(cands, key=cands.get)
        out[ds] = (cands[best], best, cands)
        print(f"\n{ds}: no-information SSIM on the first {N_IMAGES} test images")
        for k, v in sorted(cands.items(), key=lambda kv: -kv[1]):
            print(f"   {k:24s} {v:.4f}{'   <- new floor' if k == best else ''}")
    return out


def update_baselines(floors):
    b = pd.read_csv(BASELINES)
    if 'floor_mean_image' not in b.columns:
        b['floor_mean_image'] = b['floor']
        b['floor_rule'] = 'mean image'
    lost = []
    for ds, (f, rule, _) in floors.items():
        m = (b.dataset == ds) & b.attack.isin(RECON)
        b.loc[m, 'floor'] = b.loc[m, 'floor_mean_image'].clip(lower=f)
        b.loc[m, 'floor_rule'] = f"max of no-information guesses ({rule})"
        new_valid = (b.loc[m, 'value'] - b.loc[m, 'floor']) >= MIN_GAP['ssim']
        was = b.loc[m, 'valid'].astype(str).str.lower() == 'true'
        for i in b.loc[m].index[was & ~new_valid]:
            lost.append(tuple(b.loc[i, ['attack', 'dataset', 'model', 'cut']]))
        b.loc[m, 'valid'] = new_valid
    b.to_csv(BASELINES, index=False)
    if os.path.exists(VALID):
        v = pd.read_csv(VALID)
        key = ['attack', 'dataset', 'model', 'cut']
        v = v.drop(columns='valid').merge(b[key + ['valid']], on=key, how='left')
        v.to_csv(VALID, index=False)
    return b, lost


def rejudge(b):
    lookup = b.set_index(['attack', 'dataset', 'model', 'cut'])
    changes = []
    for f in sorted(glob.glob(os.path.join(RESULTS, '*_all_attacks_*.csv'))):
        d = pd.read_csv(f)
        touched = False
        for i, r in d.iterrows():
            if r['attack'] not in RECON or str(r.get('metric')) != 'SSIM':
                continue
            k = (r['attack'], r['dataset'], r['model'], int(r['cut_layer']))
            if k not in lookup.index:
                continue
            base = lookup.loc[k]
            floor, ceiling = float(base['floor']), float(base['value'])
            old_v = r['verdict'] if isinstance(r['verdict'], str) else 'N/A'
            d.at[i, 'floor'] = floor
            touched = True
            if str(base['valid']).lower() != 'true':
                if old_v != 'N/A':
                    d.at[i, 'verdict'], d.at[i, 'defense_working'] = 'N/A', 'N/A'
                    d.at[i, 'leakage_score'], d.at[i, 'reason'] = np.nan, NOT_VALID
                    changes.append((r['defense'], *k, old_v, 'N/A'))
                continue
            val = r['metric_with_defense']
            if pd.isna(val) or old_v == 'N/A':
                continue
            L = leakage_score(val, floor, ceiling)
            txt = f"SSIM {ceiling:.3f} -> {float(val):.3f} (floor {floor:.3f}), L = {L:.3f}"
            if L <= SUCCESS_MARGIN:
                v, why, w = 'SUCCESS', f"{txt} <= {SUCCESS_MARGIN}: defended", 'YES'
            elif L <= LENIENT_MARGIN:
                v, why, w = 'LENIENT', f"{txt} <= {LENIENT_MARGIN}: defended (lenient)", 'YES (lenient)'
            else:
                v, why, w = 'FAILED', f"{txt} > {LENIENT_MARGIN}: still leaks", 'NO'
            d.at[i, 'leakage_score'], d.at[i, 'verdict'], d.at[i, 'reason'], d.at[i, 'defense_working'] = L, v, why, w
            if v != old_v:
                changes.append((r['defense'], *k, old_v, v))
        if touched:
            d.to_csv(f, index=False)
    return changes


def main():
    stamp = 'before_floor_fix'
    shutil.copy(BASELINES, BASELINES.replace('.csv', f'_{stamp}.csv'))
    if os.path.exists(VALID):
        shutil.copy(VALID, VALID.replace('.csv', f'_{stamp}.csv'))
    backup = f"{RESULTS}_{stamp}"
    if not os.path.exists(backup):
        os.makedirs(backup)
        for f in glob.glob(os.path.join(RESULTS, '*_all_attacks_*.csv')):
            shutil.copy(f, backup)
    print(f"backups: {backup} and util/*_{stamp}.csv")
    floors = new_floors()
    b, lost = update_baselines(floors)
    print(f"\nattack-phase reconstruction cases that are no longer valid: {len(lost)}")
    for x in lost:
        print('   ', x)
    changes = rejudge(b)
    print(f"\ndefended verdicts changed: {len(changes)}")
    for c in changes:
        print(f"   {c[0]:28s} {c[1]:10s} {c[2]:8s} {c[3]:10s} cut{c[4]}  {c[5]} -> {c[6]}")
    pd.DataFrame(changes, columns=['defense', 'attack', 'dataset', 'model', 'cut', 'old', 'new']).to_csv(
        os.path.join(RESULTS, 'floor_fix_changes.csv'), index=False)
    print(f"\nsaved {os.path.join(RESULTS, 'floor_fix_changes.csv')}")


if __name__ == '__main__':
    main()
