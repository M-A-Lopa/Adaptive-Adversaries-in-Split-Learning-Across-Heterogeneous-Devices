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
for _p in (ROOT, HERE, _engine_dir(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import random

import numpy as np
import torch

from config import Config
from defended_engine import run_defence
from all_defences.triguard_frozen_adapter import TriGuardFrozenAdapter


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TriGuard-SL with a frozen pretrained client vs all valid attacks")
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--victim-epochs', type=int, required=True)
    ap.add_argument('--share-mode', default='full_ring')
    ap.add_argument('--num-clients', type=int, default=3)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    Config.EPOCHS = a.victim_epochs
    for ds in a.datasets:
        for m in a.models:
            for c in a.cuts:
                Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, m, c
                random.seed(a.seed)
                np.random.seed(a.seed)
                torch.manual_seed(a.seed)
                run_defence(TriGuardFrozenAdapter(share_mode=a.share_mode, num_clients=a.num_clients),
                            quick=a.quick, resume=a.resume)
