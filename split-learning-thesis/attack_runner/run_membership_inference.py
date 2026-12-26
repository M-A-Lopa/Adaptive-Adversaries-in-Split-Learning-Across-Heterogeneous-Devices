
import sys, os
_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_root, 'config.py')):      # find the repo root from any sub-folder
    if os.path.dirname(_root) == _root:
        raise RuntimeError("config.py not found above this file")
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)

import argparse
from config import Config
from util.split_env import get_device, load_raw_datasets, append_rows_csv
from all_attacks.membership_inference_attack import ShokriMembershipInference, PAPER_NUM_SHADOWS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', nargs='+', default=['PyramidCNN', 'KAGN'], choices=['PyramidCNN', 'KAGN'])
    ap.add_argument('--cut', nargs='+', type=int, default=[Config.CUT_LAYER], choices=[1, 2, 3, 4])
    ap.add_argument('--dataset', nargs='+', default=[Config.DATASET], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--target-size', type=int, default=None, help='paper: 2500-15000 (CIFAR10), 10000 (MNIST)')
    ap.add_argument('--num-shadows', type=int, default=None, help='paper: 100 (CIFAR10), 50 (MNIST)')
    ap.add_argument('--epochs', type=int, default=Config.EPOCHS)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    for ds in args.dataset:
        Config.DATASET = ds
        raw = load_raw_datasets(ds)
        out_csv = f"{Config.RESULTS_DIR}/membership_inference_{ds}.csv"
        for model in args.model:
            Config.MODEL_NAME = model
            for cut in args.cut:
                Config.CUT_LAYER = cut
                k = args.num_shadows if args.num_shadows is not None else PAPER_NUM_SHADOWS[ds]
                attack = ShokriMembershipInference(model, cut, ds, raw, device,
                                                   target_size=args.target_size, num_shadows=k,
                                                   epochs=args.epochs, seed=args.seed)
                res = attack.run()
                append_rows_csv(out_csv, [res], ['model', 'cut_layer', 'dataset', 'defense',
                                                 'target_size', 'num_shadows'])
                print(f"  saved -> {out_csv}")


if __name__ == '__main__':
    main()