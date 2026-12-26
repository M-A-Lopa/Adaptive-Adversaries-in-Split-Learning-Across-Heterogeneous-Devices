import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import argparse

import pandas as pd

import run_triguard_backdoor_options as RO
import comp_common as CC
from comp_common import Config, E
import all_defences.triguard_backdoor_options as BO

OUT_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_private_top_sweep_3seeds')
SOURCE = 'SplitML private-layer idea (per-round averaged middle + private top), no detection step'


def key(p):
    return f"P{int(p)}"


def register(p):
    BO.OPTIONS[key(p)] = dict(name=f"Private top {int(p)}, SafeSplit off", private_top=int(p), safesplit=False,
                              source=SOURCE)


def config_path(quick):
    suffix = '_quick' if quick else ''
    return os.path.join(OUT_DIR, f"private_top_sweep_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_"
                                 f"{Config.DATASET}{suffix}.csv")


def reused_no_defence(seed, quick):
    rows = RO.load_rows(RO.config_path(quick))
    r = RO.find(rows, 'none', seed)
    if r is None:
        return None
    r = dict(r)
    r['source'] = 'reference (same no-defence run as options A/B/C, reused from triguard_backdoor_options_3seeds)'
    return r


def run_config(args):
    S = CC.settings(args.quick)
    CC.set_seed(args.seeds[0])
    ctx = CC.make_ctx(S)
    bc = BO.BackdoorContext(ctx)
    U = len(BO.server_layer_names())
    sizes = [p for p in (args.sizes if args.sizes is not None else range(U + 1)) if 0 <= p <= U]
    for p in sizes:
        register(p)
    path = config_path(args.quick)
    rows = RO.load_rows(path) if args.resume else []
    for seed in args.seeds:
        nd = RO.find(rows, 'none', seed)
        if nd is None and not args.no_reuse:
            nd = reused_no_defence(seed, args.quick)
            if nd is not None:
                print(f"  no defence | seed {seed}: reused from triguard_backdoor_options_3seeds "
                      f"(honest ASR {float(nd['asr_honest']):.2f}%)", flush=True)
                RO.put(rows, nd, path)
        if nd is None:
            print(f"\n{'-' * 78}\n  no defence | seed {seed} | {Config.MODEL_NAME} cut {Config.CUT_LAYER} "
                  f"{Config.DATASET}\n{'-' * 78}", flush=True)
            t0 = time.time()
            att = bc.run_no_defence(seed, True)
            nd = RO.base_fields(seed, args.quick, bc.rounds)
            nd.update({'option': 'none', 'option_name': 'No defence (3 clients)', 'source': 'reference',
                       'asr_honest': att['asr_honest'], 'acc_honest': att['acc_honest'],
                       'asr_malicious_own': att['asr_malicious_own'], 'acc_malicious_own': att['acc_malicious_own']})
            if not args.no_clean:
                nd['clean_acc_honest'] = bc.run_no_defence(seed, False)['acc_honest']
            nd['seconds'] = round(time.time() - t0)
            RO.put(rows, nd, path)
        for p in sizes:
            k = key(p)
            if args.resume and RO.find(rows, k, seed) is not None:
                print(f"  [resume] private top {p} | seed {seed} already done", flush=True)
                continue
            print(f"\n{'-' * 78}\n  private top {p} of {U} server layers | seed {seed} | {Config.MODEL_NAME} cut "
                  f"{Config.CUT_LAYER} {Config.DATASET}\n{'-' * 78}", flush=True)
            t0 = time.time()
            att = bc.run_option(k, seed, True)
            nd_asr, nd_acc = CC.fnum(nd['asr_honest']), CC.fnum(nd['acc_honest'])
            v, why, L, floor = BO.judge(nd_asr, att['asr_honest'])
            shared, private = BO.layer_split(p)
            row = RO.base_fields(seed, args.quick, bc.rounds)
            row.update({'option': k, 'option_name': BO.OPTIONS[k]['name'], 'source': SOURCE, 'private_top': p,
                        'server_layers': U, 'shared_count': U - p, 'shared_layers': shared,
                        'private_layers': private, 'asr_no_defence': nd_asr, 'acc_no_defence': nd_acc,
                        'floor': floor, 'asr_honest': att['asr_honest'], 'acc_honest': att['acc_honest'],
                        'asr_malicious_own': att['asr_malicious_own'],
                        'acc_malicious_own': att['acc_malicious_own'], 'leakage_score': L, 'verdict': v,
                        'reason': why,
                        'accuracy_drop': (nd_acc - att['acc_honest']) if nd_acc is not None else None})
            if not args.no_clean:
                cl = bc.run_option(k, seed, False)
                nd_clean = CC.fnum(nd.get('clean_acc_honest'))
                row.update({'clean_acc_no_defence': nd_clean, 'clean_acc_honest': cl['acc_honest'],
                            'clean_accuracy_drop': (nd_clean - cl['acc_honest']) if nd_clean is not None else None})
            row['seconds'] = round(time.time() - t0)
            RO.put(rows, row, path)
            print(f"  -> private top {p} | seed {seed} | honest ASR {nd_asr:.2f}% -> {att['asr_honest']:.2f}% | {v} | "
                  f"acc {att['acc_honest']:.2f}% (no defence {nd_acc:.2f}%)", flush=True)
    print(f"\n  saved -> {path}", flush=True)


def write_summary(quick):
    suffix = '_quick' if quick else ''
    files = [f for f in os.listdir(OUT_DIR) if f.startswith('private_top_sweep_') and f.endswith(f"{suffix}.csv")
             and (quick or not f.endswith('_quick.csv'))] if os.path.isdir(OUT_DIR) else []
    if not files:
        print("  nothing to summarise yet", flush=True)
        return
    d = pd.concat([pd.read_csv(os.path.join(OUT_DIR, f), keep_default_na=False) for f in files])
    d = d[d['option'].astype(str) != 'none'].copy()
    if d.empty:
        return
    for c in ['private_top', 'server_layers', 'shared_count', 'asr_no_defence', 'asr_honest', 'acc_honest',
              'accuracy_drop', 'clean_accuracy_drop', 'leakage_score', 'asr_malicious_own']:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    ok = [E.SUCCESS, E.LENIENT]
    per = []
    for (ds, m, cut, p), g in d.groupby(['dataset', 'model', 'cut_layer', 'private_top']):
        gv = g[g['verdict'] != E.NOT_APPLICABLE]
        r = {'dataset': ds, 'model': m, 'cut_layer': int(cut), 'private_top': int(p),
             'server_layers': int(g['server_layers'].iloc[0]), 'shared_count': int(g['shared_count'].iloc[0]),
             'shared_layers': g['shared_layers'].iloc[0], 'private_layers': g['private_layers'].iloc[0],
             'seeds': ' '.join(str(int(s)) for s in sorted(g['seed'])), 'n_seeds': len(g),
             'valid_seeds': len(gv), 'success_seeds': int((gv['verdict'] == E.SUCCESS).sum()),
             'defended_seeds': int(gv['verdict'].isin(ok).sum()),
             'verdicts': ' / '.join(g.sort_values('seed')['verdict'].astype(str))}
        for c in ['asr_honest', 'accuracy_drop', 'clean_accuracy_drop', 'leakage_score', 'asr_malicious_own']:
            if c in gv.columns and gv[c].notna().any():
                r[f'{c}_mean'] = float(gv[c].mean())
                r[f'{c}_max'] = float(gv[c].max())
        r['all_valid_seeds_success'] = bool(r['valid_seeds'] > 0 and r['success_seeds'] == r['valid_seeds'])
        r['all_valid_seeds_defended'] = bool(r['valid_seeds'] > 0 and r['defended_seeds'] == r['valid_seeds'])
        per.append(r)
    s = pd.DataFrame(per).sort_values(['dataset', 'model', 'cut_layer', 'private_top'])
    RO.save_rows(s.to_dict('records'), os.path.join(OUT_DIR, f"summary_private_top_sweep{suffix}.csv"))

    mins = []
    for (ds, m, cut), g in s.groupby(['dataset', 'model', 'cut_layer']):
        g = g.sort_values('private_top')
        sizes = list(g['private_top'])

        def smallest(col):
            for p in sizes:
                if g[g['private_top'] >= p][col].all():
                    return int(p)
            return None

        def first(col):
            hit = g[g[col]]
            return int(hit['private_top'].iloc[0]) if len(hit) else None

        r = {'dataset': ds, 'model': m, 'cut_layer': int(cut), 'server_layers': int(g['server_layers'].iloc[0]),
             'sizes_tested': ' '.join(str(int(p)) for p in sizes), 'seeds': g['seeds'].iloc[0],
             'smallest_success_all_seeds': first('all_valid_seeds_success'),
             'smallest_success_all_seeds_and_above': smallest('all_valid_seeds_success'),
             'smallest_defended_all_seeds': first('all_valid_seeds_defended'),
             'smallest_defended_all_seeds_and_above': smallest('all_valid_seeds_defended')}
        for sd in sorted({int(x) for x in d['seed']}):
            ds_ = d[(d['dataset'] == ds) & (d['model'] == m) & (d['cut_layer'] == cut) & (d['seed'] == sd)]
            hit = ds_[ds_['verdict'] == E.SUCCESS].sort_values('private_top')
            r[f'seed{sd}_smallest_success'] = int(hit['private_top'].iloc[0]) if len(hit) else None
        mins.append(r)
    mn = pd.DataFrame(mins).sort_values(['dataset', 'model', 'cut_layer'])
    RO.save_rows(mn.to_dict('records'), os.path.join(OUT_DIR, f"minimum_private_top{suffix}.csv"))
    print(f"\n  summary -> {os.path.join(OUT_DIR, f'summary_private_top_sweep{suffix}.csv')}", flush=True)
    print(f"  minimum -> {os.path.join(OUT_DIR, f'minimum_private_top{suffix}.csv')}", flush=True)
    print("\n  smallest private top that is SUCCESS on every seed, with every larger size also SUCCESS on every seed:")
    for r in mn.itertuples():
        v = r.smallest_success_all_seeds_and_above
        print(f"  {r.dataset:8s} {r.model:10s} cut {r.cut_layer} ({r.server_layers} server layers): "
              f"{'none of the tested sizes' if v is None or pd.isna(v) else int(v)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Client backdoor, 3 clients: every private-top size (0 = everything "
                                             "shared, up to all server layers private), SafeSplit off, several seeds")
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--sizes', type=int, nargs='+', default=None, help='private-top sizes (default: 0 to all)')
    ap.add_argument('--no-clean', action='store_true', help='skip the no-attack runs (clean accuracy)')
    ap.add_argument('--no-reuse', action='store_true', help='rerun the no-defence runs instead of reusing them')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--summary', action='store_true', help='only rebuild the summary from saved results')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.summary:
        write_summary(args.quick)
        return
    for ds in args.datasets:
        for m in args.models:
            for c in args.cuts:
                CC.set_config(ds, m, c)
                ok = E.is_valid('poison_client')
                print(f"\n{'#' * 78}\n#   private-top sweep | client backdoor | {m} | cut {c} | {ds} | seeds "
                      f"{args.seeds}\n#   {'run' if ok else 'skipped: attack does not work without a defence here'}"
                      f"\n{'#' * 78}", flush=True)
                if ok:
                    run_config(args)
                    write_summary(args.quick)


if __name__ == '__main__':
    main()
