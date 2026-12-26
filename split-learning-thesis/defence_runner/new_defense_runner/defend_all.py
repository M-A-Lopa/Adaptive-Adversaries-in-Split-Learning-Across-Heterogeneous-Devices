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
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import traceback

from config import Config
from defended_engine import run_defence, save_results, print_table
from defence_adapters import ADAPTERS

ORDER = ['r3elu', 'protoguard', 'ressfl', 'splitfss', 'splitml', 'pgsl', 'pham_dpsl', 'triguard',
         'label_protection', 'splitguard', 'safesplit', 'securesplit', 'zorro']


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="All defences vs all valid attacks")
    ap.add_argument('--model', default=Config.MODEL_NAME, choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cut', type=int, default=Config.CUT_LAYER, choices=[1, 2, 3, 4])
    ap.add_argument('--dataset', default=Config.DATASET, choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--defences', default='all')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()

    names = ORDER if a.defences == 'all' else [n.strip() for n in a.defences.split(',')]
    grid = ([(ds, m, c) for ds in ('MNIST', 'CIFAR10') for m in ('KAGN', 'PyramidCNN') for c in (1, 2, 3, 4)]
            if a.all else [(a.dataset, a.model, a.cut)])

    rows = []
    out = f"{Config.RESULTS_DIR}/all_defences_vs_all_attacks.csv"
    for ds, m, c in grid:
        Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, m, c
        for name in names:
            if name not in ADAPTERS:
                print(f"[!] unknown defence '{name}', skipping", flush=True)
                continue
            try:
                rows += run_defence(ADAPTERS[name](), quick=a.quick, resume=a.resume)
            except Exception:
                traceback.print_exc()
            save_results(rows, out)

    print_table(rows, "ALL DEFENCES vs ALL VALID ATTACKS")
    print(f"\n  Saved -> {out}", flush=True)