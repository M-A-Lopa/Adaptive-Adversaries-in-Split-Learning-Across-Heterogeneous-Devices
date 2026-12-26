import os
import sys
import time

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

import numpy as np
import pandas as pd

import comp_common as CC
from comp_common import Config, E
import all_defences.triguard_backdoor_options as BO

OUT_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_backdoor_options_3seeds')


def config_path(quick):
    suffix = '_quick' if quick else ''
    return os.path.join(OUT_DIR, f"backdoor_options_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_"
                                 f"{Config.DATASET}{suffix}.csv")


def load_rows(path):
    if not os.path.exists(path):
        return []
    try:
        return pd.read_csv(path, keep_default_na=False).to_dict('records')
    except Exception:
        return []


def save_rows(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    for _ in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(2)
    print(f"  [warn] could not write {path}; latest copy left at {tmp}", flush=True)


def find(rows, option, seed):
    for r in rows:
        if str(r['option']) == str(option) and int(r['seed']) == int(seed):
            return r
    return None


def put(rows, row, path):
    rows[:] = [r for r in rows if not (str(r['option']) == str(row['option']) and int(r['seed']) == int(row['seed']))]
    rows.append(row)
    save_rows(rows, path)


def base_fields(seed, quick, rounds):
    return {'dataset': Config.DATASET, 'model': Config.MODEL_NAME, 'cut_layer': Config.CUT_LAYER, 'seed': seed,
            'num_clients': BO.K, 'malicious_client': BO.MALICIOUS, 'rounds': rounds, 'quick': quick}


def run_config(args):
    S = CC.settings(args.quick)
    CC.set_seed(args.seeds[0])
    ctx = CC.make_ctx(S)
    bc = BO.BackdoorContext(ctx)
    path = config_path(args.quick)
    rows = load_rows(path) if args.resume else []
    for seed in args.seeds:
        nd = find(rows, 'none', seed)
        if nd is None:
            print(f"\n{'-' * 78}\n  no defence | seed {seed} | {Config.MODEL_NAME} cut {Config.CUT_LAYER} {Config.DATASET}"
                  f"\n{'-' * 78}", flush=True)
            t0 = time.time()
            att = bc.run_no_defence(seed, True)
            row = base_fields(seed, args.quick, bc.rounds)
            row.update({'option': 'none', 'option_name': 'No defence (3 clients)', 'source': 'reference',
                        'asr_honest': att['asr_honest'], 'acc_honest': att['acc_honest'],
                        'asr_malicious_own': att['asr_malicious_own'], 'acc_malicious_own': att['acc_malicious_own']})
            if not args.no_clean:
                cl = bc.run_no_defence(seed, False)
                row['clean_acc_honest'] = cl['acc_honest']
            row['seconds'] = round(time.time() - t0)
            put(rows, row, path)
            nd = row
        else:
            print(f"  [resume] no defence | seed {seed} already done", flush=True)
        for opt in args.options:
            if args.resume and find(rows, opt, seed) is not None:
                print(f"  [resume] option {opt} | seed {seed} already done", flush=True)
                continue
            spec = BO.OPTIONS[opt]
            print(f"\n{'-' * 78}\n  option {opt}: {spec['name']} | seed {seed} | {Config.MODEL_NAME} cut "
                  f"{Config.CUT_LAYER} {Config.DATASET}\n{'-' * 78}", flush=True)
            t0 = time.time()
            att = bc.run_option(opt, seed, True)
            nd_asr, nd_acc = CC.fnum(nd['asr_honest']), CC.fnum(nd['acc_honest'])
            v, why, L, floor = BO.judge(nd_asr, att['asr_honest'])
            p_used = BO.effective_private_top(spec['private_top'], spec.get('min_shared', 0))
            shared, private = BO.layer_split(p_used)
            row = base_fields(seed, args.quick, bc.rounds)
            row.update({'option': opt, 'option_name': spec['name'], 'source': spec['source'],
                        'private_top_requested': spec['private_top'], 'private_top_used': p_used,
                        'shared_layers': shared, 'private_layers': private, 'safesplit': spec['safesplit'],
                        'asr_no_defence': nd_asr, 'acc_no_defence': nd_acc, 'floor': floor,
                        'asr_honest': att['asr_honest'], 'acc_honest': att['acc_honest'],
                        'asr_malicious_own': att['asr_malicious_own'], 'acc_malicious_own': att['acc_malicious_own'],
                        'leakage_score': L, 'verdict': v, 'reason': why,
                        'accuracy_drop': (nd_acc - att['acc_honest']) if nd_acc is not None else None,
                        'safesplit_excluded_rounds': att['safesplit_excluded_rounds'] if spec['safesplit'] else None,
                        'safesplit_logged_rounds': att['safesplit_logged_rounds'] if spec['safesplit'] else None,
                        'safesplit_log': att['safesplit_log'] if spec['safesplit'] else ''})
            if not args.no_clean:
                cl = bc.run_option(opt, seed, False)
                nd_clean = CC.fnum(nd.get('clean_acc_honest'))
                row.update({'clean_acc_no_defence': nd_clean, 'clean_acc_honest': cl['acc_honest'],
                            'clean_accuracy_drop': (nd_clean - cl['acc_honest']) if nd_clean is not None else None})
            row['seconds'] = round(time.time() - t0)
            put(rows, row, path)
            print(f"  -> option {opt} | seed {seed} | honest ASR {nd_asr:.2f}% -> {att['asr_honest']:.2f}% | {v} | "
                  f"acc {att['acc_honest']:.2f}% (no defence {nd_acc:.2f}%)", flush=True)
    print(f"\n  saved -> {path}", flush=True)


def write_summary(quick):
    suffix = '_quick' if quick else ''
    files = [f for f in os.listdir(OUT_DIR) if f.startswith('backdoor_options_') and f.endswith(f"{suffix}.csv")
             and (quick or not f.endswith('_quick.csv'))] if os.path.isdir(OUT_DIR) else []
    if not files:
        return
    d = pd.concat([pd.read_csv(os.path.join(OUT_DIR, f), keep_default_na=False) for f in files])
    d = d[d['option'].astype(str) != 'none'].copy()
    if d.empty:
        return
    num = ['asr_no_defence', 'asr_honest', 'acc_no_defence', 'acc_honest', 'accuracy_drop', 'leakage_score',
           'clean_accuracy_drop', 'safesplit_excluded_rounds']
    for c in num:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    out = []
    for (ds, m, cut, opt), g in d.groupby(['dataset', 'model', 'cut_layer', 'option']):
        r = {'dataset': ds, 'model': m, 'cut_layer': cut, 'option': opt, 'option_name': g['option_name'].iloc[0],
             'private_top_used': g['private_top_used'].iloc[0], 'shared_layers': g['shared_layers'].iloc[0],
             'private_layers': g['private_layers'].iloc[0], 'seeds': ' '.join(str(int(s)) for s in sorted(g['seed'])),
             'n_seeds': len(g), 'valid_seeds': int((g['verdict'] != E.NOT_APPLICABLE).sum()),
             'defended_seeds': int(g['verdict'].isin([E.SUCCESS, E.LENIENT]).sum()),
             'verdicts': ' / '.join(g.sort_values('seed')['verdict'].astype(str))}
        gv = g[g['verdict'] != E.NOT_APPLICABLE]
        for c in num:
            if c in gv.columns and gv[c].notna().any():
                r[f'{c}_mean'] = float(gv[c].mean())
                r[f'{c}_std'] = float(gv[c].std(ddof=0))
        out.append(r)
    s = pd.DataFrame(out).sort_values(['option', 'dataset', 'model', 'cut_layer'])
    save_rows(s.to_dict('records'), os.path.join(OUT_DIR, f"summary_backdoor_options{suffix}.csv"))
    print(f"\n  summary -> {os.path.join(OUT_DIR, f'summary_backdoor_options{suffix}.csv')}", flush=True)
    for opt, g in s.groupby('option'):
        drop = g['accuracy_drop_mean'].max() if 'accuracy_drop_mean' in g.columns else float('nan')
        print(f"  option {opt} ({g['option_name'].iloc[0]}): defended in {int(g['defended_seeds'].sum())} of "
              f"{int(g['valid_seeds'].sum())} runs where the attack worked ({int(g['n_seeds'].sum()) - int(g['valid_seeds'].sum())} "
              f"runs skipped: attack failed without a defence), worst mean accuracy drop {drop:.2f} points", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Client backdoor, 3 clients: option A (private top 4, SafeSplit off) vs "
                                             "option B (private top 1 + SafeSplit) vs option C (private top 4, at least 1 server layer "
                                             "shared) over several seeds")
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--options', nargs='+', default=['A', 'B'], choices=sorted(BO.OPTIONS))
    ap.add_argument('--no-clean', action='store_true', help='skip the no-attack runs (clean accuracy)')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--summary', action='store_true', help='only rebuild the summary from saved results')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if not args.summary:
        for ds in args.datasets:
            for m in args.models:
                for c in args.cuts:
                    CC.set_config(ds, m, c)
                    ok = E.is_valid('poison_client')
                    print(f"\n{'#' * 78}\n#   client backdoor options | {m} | cut {c} | {ds} | seeds {args.seeds}"
                          f"\n#   {'run' if ok else 'skipped: attack does not work without a defence here'}"
                          f"\n{'#' * 78}", flush=True)
                    if ok:
                        run_config(args)
    write_summary(args.quick)


if __name__ == '__main__':
    main()
