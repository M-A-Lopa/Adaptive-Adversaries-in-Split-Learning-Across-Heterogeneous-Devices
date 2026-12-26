import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_root(start):
    current = start
    while True:
        if os.path.exists(os.path.join(current, 'config.py')):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return os.path.dirname(start)
        current = parent


def _engine_dir(root):
    for directory, subdirs, filenames in os.walk(root):
        subdirs[:] = [d for d in subdirs if not d.startswith('.')
                      and d not in ('__pycache__', 'results', 'data', 'checkpoints')]
        if 'defended_engine.py' in filenames:
            return directory
    raise ImportError("defended_engine.py not found under the project folder")


ROOT = _find_root(HERE)
for import_path in (ROOT, HERE, _engine_dir(ROOT), os.path.join(ROOT, 'ablation')):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

import argparse
import random

import numpy as np
import torch

import defended_engine as engine
from config import Config
from defended_engine import run_defence
from all_defences.triguard_v2_selena_adapter import TriGuardV2SelenaAdapter

OUT_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_v2_selena_membership')
PRIVATE_TOP_TABLE = {'KAGN': {1: 3, 2: 3, 3: 3, 4: 2}, 'PyramidCNN': {1: 4, 2: 4, 3: 3, 4: 3}}


def main():
    parser = argparse.ArgumentParser(description="TriGuard-SL v2 with SELENA as the membership defence (frozen "
                                                 "client + Split-AI + self-distillation + output step) against the "
                                                 "membership attack only")
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['MNIST', 'CIFAR10'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--victim-epochs', type=int, required=True,
                        help='SELENA self-distillation epochs for the target and shadow models')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--selena-K', type=int, default=25)
    parser.add_argument('--selena-L', type=int, default=10)
    parser.add_argument('--selena-sub-epochs', type=int, default=50)
    parser.add_argument('--selena-mixup-alpha', type=float, default=0.0)
    parser.add_argument('--output-step', default='score_replacement',
                        choices=['none', 'top1', 'score_replacement'])
    parser.add_argument('--shadows', type=int, default=None,
                        help='override the number of shadow models (engine default is 10)')
    parser.add_argument('--members', type=int, default=None, help='override the membership target size')
    parser.add_argument('--share-mode', default='full_ring')
    parser.add_argument('--num-clients', type=int, default=3)
    parser.add_argument('--private-top', type=int, default=None,
                        help='default: the per-model, per-cut table value (KAGN 3/3/3/2, PyramidCNN 4/4/3/3)')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    Config.EPOCHS = args.victim_epochs
    if args.shadows is not None:
        engine.SETTINGS_FULL['mia_shadows'] = args.shadows
        engine.SETTINGS_QUICK['mia_shadows'] = args.shadows
    if args.members is not None:
        engine.SETTINGS_FULL['mia_target'] = args.members
        engine.SETTINGS_QUICK['mia_target'] = args.members
    os.makedirs(OUT_DIR, exist_ok=True)

    for dataset in args.datasets:
        for model in args.models:
            for cut in args.cuts:
                Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
                random.seed(args.seed)
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)
                private_top = args.private_top if args.private_top is not None else PRIVATE_TOP_TABLE[model][cut]
                adapter = TriGuardV2SelenaAdapter(share_mode=args.share_mode, num_clients=args.num_clients,
                                                  private_top=private_top, server_seeds=(args.seed,),
                                                  selena_total_models=args.selena_K,
                                                  selena_excluded_per_member=args.selena_L,
                                                  selena_sub_epochs=args.selena_sub_epochs,
                                                  selena_mixup_alpha=args.selena_mixup_alpha,
                                                  output_step=args.output_step, seed=args.seed, out_dir=OUT_DIR)
                suffix = '_quick' if args.quick else ''
                out_name = os.path.join(OUT_DIR, f"{adapter.tag()}_membership_{model.lower()}_cut{cut}_"
                                                 f"{dataset}_seed{args.seed}{suffix}.csv")
                run_defence(adapter, quick=args.quick, out_name=out_name, resume=args.resume)


if __name__ == '__main__':
    main()