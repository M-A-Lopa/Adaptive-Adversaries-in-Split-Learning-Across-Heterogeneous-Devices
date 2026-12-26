
import sys, os
_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_root, 'config.py')):      
    if os.path.dirname(_root) == _root:
        raise RuntimeError("config.py not found above this file")
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)

import argparse
from config import Config
from util.split_env import get_device, load_raw_datasets, append_rows_csv
from all_attacks.pcat_attack import PCATAttack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', nargs='+', default=['PyramidCNN', 'KAGN'], choices=['PyramidCNN', 'KAGN'])
    ap.add_argument('--cut', nargs='+', type=int, default=[Config.CUT_LAYER], choices=[1, 2, 3, 4])
    ap.add_argument('--dataset', nargs='+', default=[Config.DATASET], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--aux-per-class', type=int, default=None, help='paper: 250 (CIFAR10), 5 (MNIST)')
    ap.add_argument('--start-batch', type=int, default=100)
    ap.add_argument('--epochs', type=int, default=Config.EPOCHS)
    ap.add_argument('--vanilla-iters', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    for ds in args.dataset:
        Config.DATASET = ds
        raw = load_raw_datasets(ds)
        out_csv = f"{Config.RESULTS_DIR}/pcat_{ds}.csv"
        for model in args.model:
            Config.MODEL_NAME = model
            for cut in args.cut:
                Config.CUT_LAYER = cut
                attack = PCATAttack(model, cut, ds, raw, device, aux_per_class=args.aux_per_class,
                                    start_batch=args.start_batch, epochs=args.epochs,
                                    vanilla_iters=args.vanilla_iters, seed=args.seed)
                res = attack.run()
                append_rows_csv(out_csv, [res], ['model', 'cut_layer', 'dataset', 'defense',
                                                 'aux_per_class', 'start_batch'])
                print(f"  saved -> {out_csv}")


if __name__ == '__main__':
    main()