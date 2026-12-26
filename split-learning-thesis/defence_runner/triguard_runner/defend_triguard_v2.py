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


def _engine_dir(root):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith('.') and d not in ('__pycache__', 'results', 'data', 'checkpoints')]
        if 'defended_engine.py' in fn:
            return dp
    raise ImportError("defended_engine.py not found under the project folder")


ROOT = _find_root(HERE)
for _p in (ROOT, HERE, _engine_dir(ROOT), os.path.join(ROOT, 'ablation')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import random

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from config import Config
from defended_engine import run_defence
from all_defences.triguard_v2_adapter import TriGuardV2Adapter

OUT_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_v2_all_attacks')


def _redirect_images():
    root = os.path.abspath(Config.RESULTS_DIR)
    img_dir = os.path.join(OUT_DIR, 'images')

    def fix(path):
        if isinstance(path, (str, os.PathLike)) and os.path.dirname(os.path.abspath(path)) == root:
            os.makedirs(img_dir, exist_ok=True)
            return os.path.join(img_dir, os.path.basename(path))
        return path

    fig_save, plt_save = Figure.savefig, plt.savefig
    Figure.savefig = lambda self, fname, *a, **k: fig_save(self, fix(fname), *a, **k)
    plt.savefig = lambda fname, *a, **k: plt_save(fix(fname), *a, **k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TriGuard-SL v2 (frozen client + secret sharing + SafeSplit with "
                                             "per-round averaging + secret-shared server weights + Februus F2) "
                                             "vs all valid attacks")
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--victim-epochs', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--server-seeds', type=int, nargs='+', required=True)
    ap.add_argument('--private-top', type=int, required=True)
    ap.add_argument('--share-mode', default='full_ring')
    ap.add_argument('--num-clients', type=int, default=3)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    Config.EPOCHS = a.victim_epochs
    os.makedirs(OUT_DIR, exist_ok=True)
    _redirect_images()
    for ds in a.datasets:
        for m in a.models:
            for c in a.cuts:
                Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, m, c
                random.seed(a.seed)
                np.random.seed(a.seed)
                torch.manual_seed(a.seed)
                adapter = TriGuardV2Adapter(share_mode=a.share_mode, num_clients=a.num_clients,
                                            private_top=a.private_top, server_seeds=a.server_seeds, out_dir=OUT_DIR)
                suffix = '_quick' if a.quick else ''
                out = os.path.join(OUT_DIR, f"{adapter.tag()}_all_attacks_{m.lower()}_cut{c}_{ds}{suffix}.csv")
                run_defence(adapter, quick=a.quick, out_name=out, resume=a.resume)
