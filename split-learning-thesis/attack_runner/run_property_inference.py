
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
from all_attacks.property_inference_attack import MaoPropertyInference, PROPERTIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', nargs='+', default=['PyramidCNN', 'KAGN'], choices=['PyramidCNN', 'KAGN'])
    ap.add_argument('--cut', nargs='+', type=int, default=[Config.CUT_LAYER], choices=[1, 2, 3, 4])
    ap.add_argument('--dataset', nargs='+', default=[Config.DATASET], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--property', nargs='+', default=None, help='default: all properties of the dataset')
    ap.add_argument('--arch', default='mlp', choices=['mlp', 'linear'])
    ap.add_argument('--n-aux', type=int, default=5000)
    ap.add_argument('--n-eval', type=int, default=10000)
    ap.add_argument('--attack-epochs', type=int, default=30)
    ap.add_argument('--victim-epochs', type=int, default=Config.EPOCHS)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    for ds in args.dataset:
        Config.DATASET = ds
        raw = load_raw_datasets(ds)
        props = args.property or PROPERTIES[ds]
        out_csv = f"{Config.RESULTS_DIR}/property_inference_{ds}.csv"
        for model in args.model:
            Config.MODEL_NAME = model
            for cut in args.cut:
                Config.CUT_LAYER = cut
                for prop in props:
                    if prop not in PROPERTIES[ds]:
                        print(f"  [skip] property '{prop}' is not defined for {ds}")
                        continue
                    attack = MaoPropertyInference(model, cut, ds, raw, device, prop,
                                                  n_aux=args.n_aux, n_eval=args.n_eval, arch=args.arch,
                                                  attack_epochs=args.attack_epochs,
                                                  victim_epochs=args.victim_epochs, seed=args.seed)
                    res = attack.run()
                    append_rows_csv(out_csv, [res], ['model', 'cut_layer', 'dataset', 'property',
                                                     'defense', 'inference_model'])
                    print(f"  saved -> {out_csv}")


if __name__ == '__main__':
    main()