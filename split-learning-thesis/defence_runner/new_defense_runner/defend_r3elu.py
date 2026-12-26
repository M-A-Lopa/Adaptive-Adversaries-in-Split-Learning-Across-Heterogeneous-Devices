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

from config import Config
from defended_engine import run_defence
from defence_adapters import R3eLUAdapter


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="R3eLU (Mao et al.) vs all valid attacks")
    ap.add_argument('--model', default=Config.MODEL_NAME, choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cut', type=int, default=Config.CUT_LAYER, choices=[1, 2, 3, 4])
    ap.add_argument('--dataset', default=Config.DATASET, choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epsilon', type=float, default=1.0)
    ap.add_argument('--k-fraction', type=float, default=0.5)
    ap.add_argument('--clip', type=float, default=10.0)
    a = ap.parse_args()

    def make():
        return R3eLUAdapter(epsilon=a.epsilon, k_fraction=a.k_fraction, clip=a.clip)

    if a.all:
        for ds in ('MNIST', 'CIFAR10'):
            for m in ('KAGN', 'PyramidCNN'):
                for c in (1, 2, 3, 4):
                    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, m, c
                    run_defence(make(), quick=a.quick, resume=a.resume)
    else:
        Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET = a.model, a.cut, a.dataset
        run_defence(make(), quick=a.quick, resume=a.resume)