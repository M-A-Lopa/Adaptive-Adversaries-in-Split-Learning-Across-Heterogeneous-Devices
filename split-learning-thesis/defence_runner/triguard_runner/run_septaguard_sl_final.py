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
from all_defences.septaguard_sl_adapter import SeptaGuardSLAdapter

OUT_DIR = os.path.join(Config.RESULTS_DIR, 'septaguard_sl_final')
MEMBERSHIP_ONLY = frozenset({'membership'})
PRIVATE_TOP_TABLE = {'KAGN': {1: 3, 2: 3, 3: 3, 4: 2}, 'PyramidCNN': {1: 4, 2: 4, 3: 3, 4: 3}}


def build_adapter(seed, args, model, cut):
    private_top = args.private_top if args.private_top is not None else PRIVATE_TOP_TABLE[model][cut]
    return SeptaGuardSLAdapter(share_mode=args.share_mode, num_clients=args.num_clients,
                               private_top=private_top, server_seeds=(seed,),
                               selena_total_models=args.selena_K, selena_excluded_per_member=args.selena_L,
                               selena_sub_epochs=args.selena_sub_epochs,
                               selena_distill_epochs=args.selena_distill_epochs,
                               selena_mixup_alpha=args.selena_mixup_alpha, output_step=args.output_step,
                               seed=seed, out_dir=OUT_DIR)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_membership_seed(args, model, cut, dataset, membership_seed):
    seed_everything(membership_seed)
    adapter = build_adapter(membership_seed, args, model, cut)
    adapter.attacks = MEMBERSHIP_ONLY
    adapter.is_detector = True
    suffix = '_quick' if args.quick else ''
    out_name = os.path.join(OUT_DIR, f"{adapter.tag()}_membership_{model.lower()}_cut{cut}_"
                                     f"{dataset}_seed{membership_seed}{suffix}.csv")
    run_defence(adapter, quick=args.quick, out_name=out_name, resume=args.resume)


def run_for_config(args, dataset, model, cut):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    if not args.membership_only:
        seed_everything(args.seed)
        full_adapter = build_adapter(args.seed, args, model, cut)
        suffix = '_quick' if args.quick else ''
        full_out = os.path.join(OUT_DIR, f"{full_adapter.tag()}_all_attacks_{model.lower()}_cut{cut}_"
                                         f"{dataset}_seed{args.seed}{suffix}.csv")
        run_defence(full_adapter, quick=args.quick, out_name=full_out, resume=args.resume)
    if not engine.is_valid('membership'):
        print(f"\n  [skip] membership seeds for {model} cut {cut} {dataset}: membership does not succeed undefended "
              f"in this config", flush=True)
        return
    for membership_seed in args.membership_seeds:
        if not args.membership_only and membership_seed == args.seed:
            continue
        run_membership_seed(args, model, cut, dataset, membership_seed)


# ---------------------------------------------------------------------------------------------------------------
# FORA v2 (official-code port) against SeptaGuard-SL  (--fora-v2)
#
# defended_engine.run_fora only knows FORA v1. FORA v2 trains the victim from scratch while it attacks, so it cannot
# reuse the engine's already-trained victim; this section runs it here instead. It takes from the SeptaGuard-SL
# adapter (built by build_adapter, same settings as the full suite) the two parts that act on what FORA sees -
# the frozen pretrained client and the secret-shared smashed data - which are also the two parts the engine gives
# FORA v1 (adapter.client_for_defence(victim) + adapter.view). The other components never touch the smashed data.
# Judged with util/threshold_rule.py against results/fora_v2_official/seed<N>/ and the FORA floor in
# util/undefended_baselines.csv. Each config writes only to its own folder and CSV, so parallel terminals are safe.
# ---------------------------------------------------------------------------------------------------------------
FORA_V2_OUT = 'septaguard_sl_fora_v2'
FORA_V2_UNDEFENDED = 'fora_v2_official'
FORA_V2_QUICK = dict(iterations=30, aux=128, eval_images=8)
ORIG_RESULTS_DIR = Config.RESULTS_DIR


def _fora_v2_root(quick, seed):
    return os.path.join(ROOT, ORIG_RESULTS_DIR, FORA_V2_OUT + ('_quick' if quick else ''), f"seed{seed}")


def _fora_v2_undefended(MF, quick, seed, dataset, model, cut):
    root = os.path.join(ROOT, ORIG_RESULTS_DIR, FORA_V2_UNDEFENDED + ('_quick' if quick else ''), f"seed{seed}")
    r = MF.load_json(os.path.join(MF.config_dir(root, dataset, model, cut), 'attack_fora_v2.json'))
    if not isinstance(r, dict) or 'error' in r or 'summary' not in r:
        return None
    return r['summary']


def _fora_v2_row(adapter, TR, seed, base, floor, summary, note, error=None):
    row = engine.base_row('fora', adapter.tag(), adapter.stage())
    row['attack_name'] = 'FORA v2 (official-code port, Xu et al. CVPR 2024)'
    b_ssim = TR._num((base or {}).get('ssim'))
    b_acc = TR._num((base or {}).get('victim_test_accuracy'))
    row.update({'metric': 'SSIM', 'metric_no_defense': b_ssim, 'floor': floor, 'accuracy_no_defense': b_acc,
                'seed': seed, 'note': note})
    if error is not None or summary is None:
        row.update({'verdict': engine.NOT_APPLICABLE, 'defense_working': engine.NOT_APPLICABLE,
                    'reason': error or 'no defended result'})
        return row
    ssim, acc = TR._num(summary.get('ssim')), TR._num(summary.get('victim_test_accuracy'))
    v, why, L = engine.judge('reconstruction', b_ssim, floor, ssim)
    row.update({'metric_with_defense': ssim, 'leakage_score': L, 'verdict': v, 'reason': why,
                'defense_working': {engine.SUCCESS: 'YES', engine.LENIENT: 'YES (lenient)',
                                    engine.FAILED: 'NO'}.get(v, v),
                'accuracy_with_defense': acc,
                'delta_accuracy': (acc - b_acc) if (acc is not None and b_acc is not None) else None,
                'psnr_with_defense': TR._num(summary.get('psnr')), 'iterations': summary.get('iterations'),
                'iterations_no_defense': (base or {}).get('iterations'),
                'skipped_attacker_steps': sum((summary.get('skipped_steps') or {}).values())})
    return row


def run_fora_v2_config(args, raw, dataset, model, cut):
    import sys as _sys
    import time
    import contextlib
    import traceback
    from datetime import datetime
    import pandas as pd
    from torch.utils.data import Subset, DataLoader
    if os.path.join(ROOT, 'attack_runner') not in _sys.path:
        _sys.path.insert(0, os.path.join(ROOT, 'attack_runner'))
    import main_final as MF
    import comp_fora_v2 as CF
    from util.split_env import set_seed
    from util import threshold_rule as TR

    seed, quick = args.seed, args.quick
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    Config.RESULTS_DIR = ORIG_RESULTS_DIR
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    in_ch, img = MF.in_channels_of(dataset), MF.image_size_of(dataset)

    def loader(ds, shuffle, drop_last, batch=None):
        return DataLoader(ds, batch_size=batch or Config.BATCH_SIZE, shuffle=shuffle, drop_last=drop_last,
                          num_workers=0, pin_memory=torch.cuda.is_available())

    train_ds = raw['train_plain']
    seed_everything(seed)
    adapter = build_adapter(seed, args, model, cut)
    probe = engine.build_client(in_ch).to(device)
    with torch.no_grad():
        z = probe(torch.zeros(2, in_ch, img, img, device=device))
    # setup() loads the frozen encoder; its path depends on Config.RESULTS_DIR, so call it before that changes
    adapter.setup(n_features=z[0].numel(), shape=tuple(z.shape[1:]), device=device, in_ch=in_ch,
                  loader=loader(train_ds, True, True))
    adapter._restore_build_client()
    tag = adapter.tag()
    suffix = '_quick' if quick else ''
    out_root = _fora_v2_root(quick, seed)
    csv_path = os.path.join(out_root, f"{tag}_fora_v2_{model.lower()}_cut{cut}_{dataset}_seed{seed}{suffix}.csv")
    d = MF.config_dir(out_root, dataset, model, cut)
    os.makedirs(d, exist_ok=True)
    res_path = os.path.join(d, 'attack_fora_v2.json')

    base = _fora_v2_undefended(MF, quick, seed, dataset, model, cut)
    b = engine.baseline('fora')
    floor = TR._num(b['floor']) if b else None
    if quick:
        iterations, aux_size, eval_images = (FORA_V2_QUICK['iterations'], FORA_V2_QUICK['aux'],
                                             FORA_V2_QUICK['eval_images'])
    else:
        iterations, aux_size, eval_images = args.fora_v2_iterations, CF_AUX_SIZE(), 32
    note = (f"FORA v2 vs SeptaGuard-SL parts that act on FORA: frozen pretrained client + secret-shared smashed "
            f"data ({adapter.share_mode}); the other components do not touch the smashed data | {iterations} "
            f"iterations, victim trained during the attack (official FORA protocol) | undefended reference: "
            f"{FORA_V2_UNDEFENDED}/seed{seed}")

    if not quick:
        if base is None:
            engine.save_results([_fora_v2_row(adapter, TR, seed, None, floor, None, note,
                                              f"no undefended FORA v2 result in {FORA_V2_UNDEFENDED}/seed{seed}")],
                                csv_path)
            print(f"\n  [skip] FORA v2 {model} cut {cut} {dataset}: no undefended FORA v2 result", flush=True)
            return
        if int(base.get('iterations') or 0) != int(iterations):
            print(f"  [warn] undefended FORA v2 used {base.get('iterations')} iterations, this run uses {iterations}",
                  flush=True)
        if not TR.attack_valid(TR._num(base.get('ssim')), floor, 'ssim'):
            engine.save_results([_fora_v2_row(adapter, TR, seed, base, floor, None, note,
                                              'attack does not succeed undefended in this config')], csv_path)
            print(f"\n  [skip] FORA v2 {model} cut {cut} {dataset}: does not work undefended "
                  f"(SSIM {base.get('ssim'):.3f}, floor {floor})", flush=True)
            return

    if args.resume and os.path.exists(res_path):
        r = MF.load_json(res_path) or {}
        if 'error' not in r and 'summary' in r:
            print(f"  [resume] FORA v2 {model} cut {cut} {dataset} seed {seed} already done", flush=True)
            engine.save_results([_fora_v2_row(adapter, TR, seed, base, floor, r['summary'], note)], csv_path)
            return

    tee = MF.Tee(os.path.join(d, 'run_log.txt'), _sys.stdout)
    with contextlib.redirect_stdout(tee):
        print("\n" + "#" * 78)
        print(f"#  FORA v2 vs {tag} | {dataset} | {model} | cut {cut} | seed {seed} | "
              f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"#  frozen client: {adapter.enc_path}")
        print("#" * 78)
        t0 = time.time()
        summary, err = None, None
        try:
            set_seed(seed)
            ctx = {'model': model, 'cut': cut, 'in_ch': in_ch, 'img': img, 'device': device}
            client, server = MF.build_split(ctx, Config.NUM_CLASSES)
            client = adapter.frozen(client)
            Config.RESULTS_DIR = d
            aux_ds = Subset(raw['test_plain'], range(min(aux_size, len(raw['test_plain']))))
            img_tag = f"{model.lower()}_cut{cut}_{dataset}_septaguard"
            atk = CF.DefendedFORAV2(client, server, in_ch, img, dataset=dataset, tag=img_tag, frozen=True,
                                    shares=True, share_mode=adapter.share_mode)
            atk.share = adapter.share
            set_seed(seed + 52)
            atk.run(loader(train_ds, True, True), loader(aux_ds, True, True), iterations)
            summary = atk.reconstruct(loader(train_ds, False, False), num_images=eval_images, tag=img_tag)
            summary['victim_test_accuracy'] = atk.victim_accuracy(loader(raw['test_plain'], False, False, 256))
            g = torch.Generator().manual_seed(seed)
            fixed_idx = torch.randperm(len(train_ds), generator=g)[:8].tolist()
            fixed_x = torch.stack([train_ds[i][0] for i in fixed_idx])
            torch.save(atk.reconstruct_batch(fixed_x), os.path.join(d, 'recon_fora_v2.pt'))
            summary.update(iterations=iterations, aux_size=aux_size, eval_images=eval_images, seed=seed,
                           defence=tag, frozen_encoder=adapter.enc_path, share_mode=adapter.share_mode,
                           smashed_shape=f"({atk.channels}, {atk.spatial}, {atk.spatial})")
            print(f"  Victim test accuracy (trained during the attack): {summary['victim_test_accuracy']:.2f}%")
            MF.save_json(res_path, {'summary': summary, 'history': atk.history, 'seconds': time.time() - t0})
            pd.DataFrame(atk.history).to_csv(os.path.join(d, 'history_fora_v2.csv'), index=False)
        except Exception as exc:
            print(traceback.format_exc())
            MF.save_json(res_path, {'error': traceback.format_exc(), 'seconds': time.time() - t0})
            err = f"run failed: {type(exc).__name__}: {exc}"
        finally:
            Config.RESULTS_DIR = ORIG_RESULTS_DIR
        row = _fora_v2_row(adapter, TR, seed, base, floor, summary, note, err)
        engine.save_results([row], csv_path)
        print(f"  -> {row.get('verdict')}  {row.get('reason')}")
        print(f"  row -> {csv_path}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tee.close()


def CF_AUX_SIZE():
    from all_attacks.fora_attack_v2 import FORA_AUX_SIZE
    return FORA_AUX_SIZE


def fora_v2_summary(args):
    import glob
    import pandas as pd
    for seed in [args.seed]:
        root = _fora_v2_root(args.quick, seed)
        files = sorted(f for f in glob.glob(os.path.join(root, '*_fora_v2_*.csv'))
                       if not os.path.basename(f).startswith('fora_v2_all_'))
        if not files:
            print(f"  nothing to summarise in {root}")
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).sort_values(['dataset', 'model', 'cut_layer'])
        path = os.path.join(root, f"fora_v2_all_configs_seed{seed}{'_quick' if args.quick else ''}.csv")
        df.to_csv(path, index=False)
        print(f"\n  FORA v2 summary ({len(df)} configs) -> {path}")
        fmt = lambda x, k='.3f': '-' if x is None or pd.isna(x) else f"{x:{k}}"
        for r in df.to_dict('records'):
            print(f"  {r['dataset']:8s} {r['model']:10s} cut {r['cut_layer']} | SSIM "
                  f"{fmt(r.get('metric_no_defense'))} -> {fmt(r.get('metric_with_defense'))} (floor "
                  f"{fmt(r.get('floor'))}) | L {fmt(r.get('leakage_score'))} | {r['verdict']} | acc "
                  f"{fmt(r.get('accuracy_no_defense'), '.2f')} -> {fmt(r.get('accuracy_with_defense'), '.2f')}")


def main():
    parser = argparse.ArgumentParser(description="Final SeptaGuard-SL run for the full attack suite (SELENA as the "
                                                 "membership component); the full suite runs at --seed, membership "
                                                 "also runs at every --membership-seeds value; --membership-only runs "
                                                 "membership alone; attacks that do not succeed undefended are "
                                                 "skipped automatically")
    parser.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['MNIST', 'CIFAR10'])
    parser.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    parser.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    parser.add_argument('--seed', type=int, default=0, help='seed for the full attack suite')
    parser.add_argument('--membership-seeds', type=int, nargs='+', default=[0, 1, 2],
                        help='seeds membership is measured at (the --seed value runs inside the full suite)')
    parser.add_argument('--membership-only', action='store_true',
                        help='skip the full attack suite; run only membership at the --membership-seeds values')
    parser.add_argument('--victim-epochs', type=int, default=None,
                        help='training epochs for the shared victim used by inversion/PCAT/property')
    parser.add_argument('--shadows', type=int, default=100, help='shadow models for membership (paper CIFAR-10: 100)')
    parser.add_argument('--members', type=int, default=None, help='membership target size (default: paper size)')
    parser.add_argument('--selena-K', type=int, default=25)
    parser.add_argument('--selena-L', type=int, default=10)
    parser.add_argument('--selena-sub-epochs', type=int, default=50)
    parser.add_argument('--selena-distill-epochs', type=int, default=100)
    parser.add_argument('--selena-mixup-alpha', type=float, default=0.0)
    parser.add_argument('--output-step', default='score_replacement',
                        choices=['none', 'top1', 'score_replacement'])
    parser.add_argument('--share-mode', default='full_ring')
    parser.add_argument('--num-clients', type=int, default=3)
    parser.add_argument('--private-top', type=int, default=None,
                        help='default: the per-model, per-cut table value (KAGN 3/3/3/2, PyramidCNN 4/4/3/3)')
    parser.add_argument('--quick', action='store_true', help='tiny smoke test; results get a _quick suffix')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fora-v2', action='store_true',
                        help='run only FORA v2 (official-code port) against SeptaGuard-SL for the given configs, '
                             'instead of the full suite; results in results/septaguard_sl_fora_v2/seed<N>/')
    parser.add_argument('--fora-v2-iterations', type=int, default=40000,
                        help='FORA v2 iterations (default 40000, the budget of results/fora_v2_official)')
    parser.add_argument('--fora-v2-summary', action='store_true',
                        help='merge the per-config FORA v2 CSVs into one file and print them')
    args = parser.parse_args()

    Config.EPOCHS = args.victim_epochs
    engine.SETTINGS_FULL['mia_shadows'] = args.shadows
    engine.SETTINGS_QUICK['mia_shadows'] = args.shadows
    if args.members is not None:
        engine.SETTINGS_FULL['mia_target'] = args.members
        engine.SETTINGS_QUICK['mia_target'] = args.members
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.fora_v2_summary:
        fora_v2_summary(args)
        return
    if args.fora_v2:
        from util.split_env import load_raw_datasets
        for dataset in args.datasets:
            raw = load_raw_datasets(dataset)
            for model in args.models:
                for cut in args.cuts:
                    print(f"\n[septaguard fora v2] {dataset} {model} cut {cut} seed {args.seed}", flush=True)
                    run_fora_v2_config(args, raw, dataset, model, cut)
        return
    if args.victim_epochs is None:
        parser.error('--victim-epochs is required for the full suite')

    for dataset in args.datasets:
        for model in args.models:
            for cut in args.cuts:
                run_for_config(args, dataset, model, cut)


if __name__ == '__main__':
    main()