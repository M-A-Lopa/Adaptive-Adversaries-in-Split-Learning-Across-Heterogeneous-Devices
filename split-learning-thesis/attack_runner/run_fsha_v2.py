import os
import sys

RUNNER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = RUNNER_DIR
while not os.path.exists(os.path.join(PROJECT_ROOT, 'config.py')):
    if os.path.dirname(PROJECT_ROOT) == PROJECT_ROOT:
        raise RuntimeError("config.py not found above this file")
    PROJECT_ROOT = os.path.dirname(PROJECT_ROOT)
for import_path in (os.path.join(PROJECT_ROOT, 'attack_runner'), PROJECT_ROOT):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

import time
import argparse
import traceback
import contextlib
from datetime import datetime

import pandas as pd
import torch

from config import Config
import main_final as suite
from util.split_env import set_seed
from util import threshold_rule as rules
from all_attacks.fsha_attack_v2 import FSHAOfficialV2, OFFICIAL_ITERATIONS

OUTPUT_NAME = 'fsha_v2_official'
BASELINES_PATH = os.path.join(PROJECT_ROOT, 'util', 'undefended_baselines.csv')
SEED_REPEATS_NAME = 'attack_seed_repeats'
QUICK_SETTINGS = dict(iterations=20, eval_images=8)


def output_root(quick, seed):
    return os.path.join(PROJECT_ROOT, 'results', OUTPUT_NAME + ('_quick' if quick else ''), f"seed{seed}")


def baseline_row(dataset, model, cut):
    if not os.path.exists(BASELINES_PATH):
        return {}
    table = pd.read_csv(BASELINES_PATH, keep_default_na=False)
    match = table[(table.attack == 'fsha') & (table.dataset == dataset) & (table.model == model)
                  & (table.cut.astype(int) == cut)]
    return match.iloc[0].to_dict() if len(match) else {}


def fsha_v1_ssim(dataset, model, cut, seed):
    if seed == 0:
        return rules._num(baseline_row(dataset, model, cut).get('value'))
    path = os.path.join(suite.config_dir(os.path.join(PROJECT_ROOT, 'results', SEED_REPEATS_NAME, 'own_suite',
                                                      f"seed{seed}"), dataset, model, cut), 'attack_fsha.json')
    result = suite.load_json(path)
    if not isinstance(result, dict) or 'error' in result:
        return None
    return rules._num((result.get('summary') or {}).get('ssim'))


def run_one(args, dataset, model, cut, seed, data_cache):
    quick = args.quick
    run_dir = suite.config_dir(output_root(quick, seed), dataset, model, cut)
    os.makedirs(run_dir, exist_ok=True)
    result_path = os.path.join(run_dir, 'attack_fsha_v2.json')
    previous = suite.load_json(result_path)
    if isinstance(previous, dict) and 'error' not in previous:
        print(f"  [skip] FSHA v2 {dataset} {model} cut {cut} seed {seed} already done")
        return
    settings = suite.QUICK if quick else suite.FULL
    iterations = QUICK_SETTINGS['iterations'] if quick else args.iterations
    eval_images = QUICK_SETTINGS['eval_images'] if quick else args.eval_images
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    log = suite.Tee(os.path.join(run_dir, 'run_log.txt'), sys.stdout)
    with contextlib.redirect_stdout(log):
        print("\n" + "#" * 78)
        print(f"#  FSHA v2 (official-code port) | {dataset} | {model} | cut {cut} | seed {seed} | "
              f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        print("#" * 78)
        started = time.time()
        try:
            if (dataset, seed) not in data_cache:
                data_cache[(dataset, seed)] = suite.get_data(dataset, settings, seed)
            train_set, test_set = data_cache[(dataset, seed)]
            set_seed(seed)
            in_channels = suite.in_channels_of(dataset)
            victim_client = suite.build_client(model, cut, in_channels)
            attack = FSHAOfficialV2(victim_client, in_channels, dataset,
                                    tag=f"{model.lower()}_cut{cut}_{dataset}_seed{seed}")
            private_loader = suite.make_loader(train_set, True, drop_last=True)
            public_loader = suite.make_loader(test_set, True, drop_last=True)
            attack.hijack(private_loader, public_loader, iterations)
            summary = attack.reconstruct(suite.make_loader(train_set, False), num_images=eval_images)
            figure_images = next(iter(suite.make_loader(test_set, False)))[0][:settings['fig_images']]
            torch.save({'originals': suite.denorm(figure_images, dataset).cpu(),
                        'reconstructions': attack.reconstruct_batch(figure_images).cpu()},
                       os.path.join(run_dir, 'recon_fsha_v2.pt'))
            summary.update(iterations=iterations, eval_images=eval_images, seed=seed,
                           smashed_shape=f"({attack.smashed_channels}, {attack.smashed_spatial}, "
                                         f"{attack.smashed_spatial})")
            suite.save_json(result_path, {'summary': summary, 'history': attack.history,
                                          'seconds': time.time() - started})
            pd.DataFrame(attack.history).to_csv(os.path.join(run_dir, 'history_fsha_v2.csv'), index=False)
        except Exception:
            error_text = traceback.format_exc()
            print(error_text)
            suite.save_json(result_path, {'error': error_text, 'seconds': time.time() - started})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log.close()


def write_summary(args):
    rows = []
    for dataset in args.datasets:
        for model in args.models:
            for cut in args.cuts:
                floor = rules._num(baseline_row(dataset, model, cut).get('floor'))
                for seed in args.seeds:
                    result = suite.load_json(os.path.join(suite.config_dir(output_root(args.quick, seed), dataset,
                                                                           model, cut), 'attack_fsha_v2.json'))
                    if result is None:
                        continue
                    summary = result.get('summary', {}) if isinstance(result, dict) else {}
                    ssim_v2 = rules._num(summary.get('ssim'))
                    ssim_v1 = fsha_v1_ssim(dataset, model, cut, seed)
                    rows.append({'dataset': dataset, 'model': model, 'cut': cut, 'seed': seed,
                                 'fsha_v2_ssim': ssim_v2, 'fsha_v1_ssim': ssim_v1, 'floor': floor,
                                 'min_gap': rules.MIN_GAP['ssim'],
                                 'fsha_v2_works': rules.attack_valid(ssim_v2, floor, 'ssim'),
                                 'fsha_v1_works': rules.attack_valid(ssim_v1, floor, 'ssim'),
                                 'fsha_v2_psnr': summary.get('psnr'), 'iterations': summary.get('iterations'),
                                 'error': 'yes' if isinstance(result, dict) and 'error' in result else ''})
    if not rows:
        print("  nothing to summarise yet")
        return
    table = pd.DataFrame(rows).sort_values(['dataset', 'model', 'cut', 'seed'])
    summary_path = os.path.join(PROJECT_ROOT, 'results', OUTPUT_NAME + ('_quick' if args.quick else ''),
                                'fsha_v2_summary.csv')
    try:
        table.to_csv(summary_path, index=False)
        print(f"\n  summary -> {summary_path}")
    except PermissionError:
        print(f"\n  [warning] could not write {summary_path}: close it in Excel and run with --summary again")

    def shown(number):
        return '-' if number is None or pd.isna(number) else f"{number:.3f}"

    for row in table.to_dict('records'):
        print(f"  {row['dataset']:8s} {row['model']:10s} cut {row['cut']} seed {row['seed']} | v1 SSIM "
              f"{shown(row['fsha_v1_ssim'])} -> v2 SSIM {shown(row['fsha_v2_ssim'])} | floor {shown(row['floor'])} | "
              f"v2 works: {row['fsha_v2_works']}")


def main():
    parser = argparse.ArgumentParser(description="FSHA v2: port of the official FSHA code (per-channel gradient "
                                                 "penalty, same-start updates, official pilot) on the undefended "
                                                 "KAGN / PyramidCNN testbed")
    parser.add_argument('--datasets', nargs='+', default=suite.DATASETS, choices=suite.DATASETS)
    parser.add_argument('--models', nargs='+', default=suite.MODELS, choices=suite.MODELS)
    parser.add_argument('--cuts', type=int, nargs='+', default=suite.CUTS, choices=suite.CUTS)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--iterations', type=int, default=OFFICIAL_ITERATIONS)
    parser.add_argument('--eval-images', type=int, default=suite.FULL['fsha_eval_images'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    for seed in args.seeds:
        os.makedirs(output_root(args.quick, seed), exist_ok=True)
    if args.summary:
        write_summary(args)
        return
    suite.WORKERS = max(0, args.workers)
    started = time.time()
    data_cache = {}
    for dataset in args.datasets:
        for model in args.models:
            for cut in args.cuts:
                for seed in args.seeds:
                    print(f"\n[fsha v2] {dataset} {model} cut {cut} seed {seed} "
                          f"(elapsed {(time.time() - started) / 3600:.1f} h)", flush=True)
                    run_one(args, dataset, model, cut, seed, data_cache)
                    write_summary(args)
    print(f"\n[fsha v2] finished in {(time.time() - started) / 3600:.1f} h")


if __name__ == '__main__':
    main()
