
import sys, os
_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_root, 'config.py')):     
    if os.path.dirname(_root) == _root:
        raise RuntimeError("config.py not found above this file")
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)

import argparse
import gc
import json
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from config import Config
from util.split_env import get_device, load_raw_datasets, append_rows_csv
from all_attacks.membership_inference_attack import ShokriMembershipInference, PAPER_NUM_SHADOWS
from all_attacks.property_inference_attack import MaoPropertyInference, PROPERTIES
from all_attacks.pcat_attack import PCATAttack

ATTACKS = ['membership', 'property', 'pcat']
MODELS = ['PyramidCNN', 'KAGN']
CUTS = [1, 2, 3, 4]
DATASETS = ['CIFAR10', 'MNIST']

ATTACK_TITLE = {
    'membership': 'Membership inference (Shokri et al., S&P 2017)',
    'property': 'Property inference (Mao et al., Eq. 1)',
    'pcat': 'Model stealing - PCAT (Gao & Zhang, USENIX Security 2023)',
}
CSV_NAME = {'membership': 'membership_inference.csv', 'property': 'property_inference.csv', 'pcat': 'pcat.csv'}
CSV_KEYS = {
    'membership': ['dataset', 'model', 'cut_layer', 'defense'],
    'property': ['dataset', 'model', 'cut_layer', 'property', 'defense'],
    'pcat': ['dataset', 'model', 'cut_layer', 'defense'],
}
# (column in CSV, header in the PDF table)
TABLE_COLS = {
    'membership': [('model', 'Model'), ('cut_layer', 'Cut'), ('num_shadows', 'Shadows'),
                   ('target_train_acc', 'Acc members'), ('target_nonmember_acc', 'Acc non-mem.'),
                   ('generalization_gap', 'Gap'), ('mia_accuracy', 'Attack acc'),
                   ('mia_precision', 'Precision'), ('mia_recall', 'Recall'), ('mia_auc', 'AUC'),
                   ('mia_tpr_at_1fpr', 'TPR@1%FPR')],
    'property': [('model', 'Model'), ('cut_layer', 'Cut'), ('property', 'Property'),
                 ('smashed_dim', 'Smashed dim'), ('victim_test_acc', 'Victim acc'),
                 ('pia_accuracy', 'Attack acc'), ('majority_baseline', 'Chance'),
                 ('advantage_over_chance', 'Advantage'), ('pia_auc', 'AUC')],
    'pcat': [('model', 'Model'), ('cut_layer', 'Cut'), ('aux_records', 'Aux'),
             ('victim_acc', 'Victim acc'), ('pcat_stolen_acc', 'PCAT stolen'), ('pcat_gap', 'Gap'),
             ('vanilla_pcat_stolen_acc', 'Vanilla-PCAT'), ('independent_acc', 'Independent'),
             ('pcat_fidelity_mse', 'Fidelity MSE')],
}


# --------------------------------------------------------------------------- #
#  Bookkeeping                                                                 #
# --------------------------------------------------------------------------- #
class Tee:
    """Write console output to the terminal and to a per-run log file."""

    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def run_key(ds, model, cut, attack):
    return f"{ds}|{model}|cut{cut}|{attack}"


def load_status(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_status(path, status):
    with open(path, 'w') as f:
        json.dump(status, f, indent=2)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
#  One run                                                                     #
# --------------------------------------------------------------------------- #
def run_one(attack, ds, model, cut, raw, device, args):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, model, cut
    if attack == 'membership':
        k = args.num_shadows if args.num_shadows is not None else PAPER_NUM_SHADOWS[ds]
        res = ShokriMembershipInference(model, cut, ds, raw, device, target_size=args.target_size,
                                        num_shadows=k, epochs=args.epochs, seed=args.seed).run()
        return [res]
    if attack == 'property':
        rows = []
        for prop in PROPERTIES[ds]:
            rows.append(MaoPropertyInference(model, cut, ds, raw, device, prop, n_aux=args.n_aux,
                                             n_eval=args.n_eval, arch=args.pia_arch,
                                             victim_epochs=args.epochs, seed=args.seed).run())
        return rows
    if attack == 'pcat':
        res = PCATAttack(model, cut, ds, raw, device, aux_per_class=args.aux_per_class,
                         start_batch=args.start_batch, epochs=args.epochs,
                         vanilla_iters=args.vanilla_iters, seed=args.seed).run()
        return [res]
    raise ValueError(attack)


# --------------------------------------------------------------------------- #
#  PDF report                                                                  #
# --------------------------------------------------------------------------- #
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return '-'
        return f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"
    return str(v)


def _table_page(pdf, title, df, cols, note=None, rows_per_page=22, col_widths=None):
    """Draw a dataframe as one or more table pages."""
    if df.empty:
        return
    df = df.sort_values([c for c in ['model', 'cut_layer', 'property'] if c in df.columns])
    cols = [(c, h) for c, h in cols if c in df.columns]
    for start in range(0, len(df), rows_per_page):
        chunk = df.iloc[start:start + rows_per_page]
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis('off')
        suffix = f" (cont.)" if start else ""
        ax.set_title(title + suffix, fontsize=13, fontweight='bold', loc='left', pad=12)
        cells = [[_fmt(r[c]) for c, _ in cols] for _, r in chunk.iterrows()]
        tbl = ax.table(cellText=cells, colLabels=[h for _, h in cols], loc='upper center',
                       cellLoc='center', colLoc='center', colWidths=col_widths)
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        tbl.scale(1, 1.35)
        for (r, _), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_facecolor('#dfe6ee'); cell.set_text_props(fontweight='bold')
        if note:
            fig.text(0.06, 0.04, note, fontsize=8.5, wrap=True, va='bottom')
        pdf.savefig(fig); plt.close(fig)


def _line_chart(ax, df, metric, ylabel, title, group_cols=('model',), ref=None, ref_label=None):
    if df.empty or metric not in df.columns:
        ax.text(0.5, 0.5, 'no data yet', ha='center', va='center'); ax.set_axis_off(); return
    for key, g in df.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        g = g.sort_values('cut_layer')
        ax.plot(g['cut_layer'], g[metric], marker='o', label=' / '.join(map(str, key)))
    if ref is not None:
        ax.axhline(ref, color='grey', linestyle='--', linewidth=1, label=ref_label)
    ax.set_xticks(CUTS); ax.set_xlabel('Cut layer'); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10); ax.grid(alpha=0.3); ax.legend(fontsize=7)


def build_report(out_dir, status, args):
    path = os.path.join(out_dir, 'new_attacks_report.pdf')
    data = {}
    for a in ATTACKS:
        p = os.path.join(out_dir, CSV_NAME[a])
        data[a] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

    with PdfPages(path) as pdf:
        # ---------- title page
        fig = plt.figure(figsize=(11.69, 8.27)); fig.patch.set_facecolor('white')
        n_done = sum(v['status'] == 'done' for v in status.values())
        n_fail = sum(v['status'] == 'failed' for v in status.values())
        planned = {run_key(d, m, c, a) for d in args.dataset for m in args.model for c in args.cut for a in args.attacks}
        n_total = len(planned | set(status))
        lines = [
            ("New attack categories on the split-learning testbed", 20, 'bold'),
            (f"Generated {datetime.now():%Y-%m-%d %H:%M}", 11, 'normal'),
            ("", 8, 'normal'),
            (f"Runs: {n_done} done, {n_fail} failed, {max(n_total - n_done - n_fail, 0)} pending (of {n_total})", 12, 'normal'),
            (f"Models: {', '.join(args.model)}   Cut layers: {', '.join(map(str, args.cut))}   "
             f"Datasets: {', '.join(args.dataset)}", 11, 'normal'),
            (f"Training: Adam lr {Config.LEARNING_RATE}, batch {Config.BATCH_SIZE}, {args.epochs} epochs, seed {args.seed}", 11, 'normal'),
            ("", 8, 'normal'),
            ("Attacks", 13, 'bold'),
            ("1. " + ATTACK_TITLE['membership'], 11, 'normal'),
            ("    curious server; shadow models + one attack model per class; chance = 50 %", 9.5, 'normal'),
            ("2. " + ATTACK_TITLE['property'], 11, 'normal'),
            ("    curious server; classifier on smashed data; label-independent binary property; chance = 50 %", 9.5, 'normal'),
            ("3. " + ATTACK_TITLE['pcat'], 11, 'normal'),
            ("    semi-honest server trains a pseudo-client during SL; stolen model = server + pseudo-client", 9.5, 'normal'),
            ("", 8, 'normal'),
            ("Settings", 13, 'bold'),
            (f"Membership: target size {args.target_size or 'paper (10,000)'}, shadows "
             f"{args.num_shadows if args.num_shadows is not None else 'paper (100 CIFAR10 / 50 MNIST)'}", 10, 'normal'),
            (f"Property: {args.n_aux} aux records, eval on {args.n_eval} private records, inference model '{args.pia_arch}'", 10, 'normal'),
            (f"PCAT: aux {args.aux_per_class or 'paper (250/class CIFAR10, 5/class MNIST)'}, late start batch "
             f"{args.start_batch}, Vanilla-PCAT/Independent {args.vanilla_iters} iterations", 10, 'normal'),
        ]
        y = 0.92
        for text, size, weight in lines:
            fig.text(0.07, y, text, fontsize=size, fontweight=weight)
            y -= 0.045 if size >= 11 else 0.035
        pdf.savefig(fig); plt.close(fig)

        # ---------- per attack, per dataset: charts + table
        for a in ATTACKS:
            df_all = data[a]
            for ds in args.dataset:
                df = df_all[df_all['dataset'] == ds] if not df_all.empty else df_all
                fig, axes = plt.subplots(1, 3, figsize=(11.69, 4.6))
                fig.suptitle(f"{ATTACK_TITLE[a]} -- {ds}", fontsize=12, fontweight='bold')
                if a == 'membership':
                    _line_chart(axes[0], df, 'mia_accuracy', 'Attack accuracy (%)', 'Attack accuracy', ref=50, ref_label='chance')
                    _line_chart(axes[1], df, 'mia_auc', 'AUC', 'Attack AUC', ref=0.5, ref_label='chance')
                    _line_chart(axes[2], df, 'generalization_gap', 'Train - non-member acc (pts)', 'Target generalization gap')
                elif a == 'property':
                    _line_chart(axes[0], df, 'pia_accuracy', 'Attack accuracy (%)', 'Attack accuracy',
                                group_cols=('model', 'property'), ref=50, ref_label='chance')
                    _line_chart(axes[1], df, 'pia_auc', 'AUC', 'Attack AUC', group_cols=('model', 'property'),
                                ref=0.5, ref_label='chance')
                    _line_chart(axes[2], df, 'victim_test_acc', 'Test accuracy (%)', 'Victim model accuracy')
                else:
                    _line_chart(axes[0], df, 'pcat_stolen_acc', 'Test accuracy (%)', 'Stolen model (PCAT)')
                    _line_chart(axes[1], df, 'pcat_gap', 'Victim - stolen (pts)', 'Accuracy gap (lower = better theft)')
                    _line_chart(axes[2], df, 'pcat_fidelity_mse', 'MSE', 'Smashed-data fidelity MSE')
                fig.tight_layout(rect=(0, 0, 1, 0.92))
                pdf.savefig(fig); plt.close(fig)
                notes = {
                    'membership': "Acc members / non-members = target accuracy on its training records / on unseen records. "
                                  "Precision and recall are for the 'member' class (Shokri). Chance: accuracy 50 %, AUC 0.5.",
                    'property': "Property = pixel statistic above its class median, so every class is 50/50 and the label gives "
                                "no information (chance 50 %). Advantage = attack accuracy minus chance.",
                    'pcat': "Victim = real SL model. PCAT = stolen during training (Alg. 2); Vanilla-PCAT = stolen after "
                            "training (Alg. 1); Independent = model trained on the aux data only. Gap = victim - PCAT.",
                }
                _table_page(pdf, f"{ATTACK_TITLE[a]} -- {ds}: results", df, TABLE_COLS[a], notes[a])

        # ---------- run status
        if status:
            st = pd.DataFrame([{'run': k.replace('|', '  '), **v} for k, v in status.items()])
            st['error'] = st.get('error', pd.Series([''] * len(st))).fillna('').astype(str).str.slice(0, 55)
            st['runtime_min'] = st['runtime_min'].map(lambda x: f"{float(x):.1f}")
            _table_page(pdf, 'Run status', st, [('run', 'Run'), ('status', 'Status'), ('runtime_min', 'Minutes'),
                                                ('finished_at', 'Finished'), ('error', 'Error (full traceback in logs/)')],
                        rows_per_page=26, col_widths=[0.30, 0.08, 0.08, 0.16, 0.38])
    return path


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--attacks', nargs='+', default=ATTACKS, choices=ATTACKS)
    ap.add_argument('--model', nargs='+', default=MODELS, choices=MODELS)
    ap.add_argument('--cut', nargs='+', type=int, default=CUTS, choices=CUTS)
    ap.add_argument('--dataset', nargs='+', default=DATASETS, choices=DATASETS)
    ap.add_argument('--epochs', type=int, default=Config.EPOCHS, help='training epochs for every model')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', action='store_true', help='skip runs marked done in run_status.json')
    ap.add_argument('--report-only', action='store_true', help='only rebuild the PDF from saved CSVs')
    # membership inference
    ap.add_argument('--num-shadows', type=int, default=10,
                    help='shadow models per run (paper: 100 CIFAR10 / 50 MNIST; pass -1 for the paper values)')
    ap.add_argument('--target-size', type=int, default=None, help='paper: 10000')
    # property inference
    ap.add_argument('--n-aux', type=int, default=5000)
    ap.add_argument('--n-eval', type=int, default=10000)
    ap.add_argument('--pia-arch', default='mlp', choices=['mlp', 'linear'])
    # PCAT
    ap.add_argument('--aux-per-class', type=int, default=None, help='paper: 250 CIFAR10 / 5 MNIST')
    ap.add_argument('--start-batch', type=int, default=100)
    ap.add_argument('--vanilla-iters', type=int, default=5000)
    args = ap.parse_args()
    if args.num_shadows is not None and args.num_shadows < 0:
        args.num_shadows = None                                   # use the paper's values

    out_dir = os.path.join(Config.RESULTS_DIR, 'new_attacks')
    log_dir = os.path.join(out_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    status_path = os.path.join(out_dir, 'run_status.json')
    status = load_status(status_path)

    if args.report_only:
        print(f"Report -> {build_report(out_dir, status, args)}")
        return

    device = get_device()
    plan = [(ds, m, c, a) for ds in args.dataset for m in args.model for c in args.cut for a in args.attacks]
    print(f"\n{len(plan)} runs planned on {device}. Report: {out_dir}/new_attacks_report.pdf\n")

    for ds in args.dataset:
        raw = None
        for (d, model, cut, attack) in [p for p in plan if p[0] == ds]:
            key = run_key(d, model, cut, attack)
            if args.resume and status.get(key, {}).get('status') == 'done':
                print(f"[skip] {key} already done")
                continue
            if raw is None:
                raw = load_raw_datasets(ds)
            tee = Tee(os.path.join(log_dir, key.replace('|', '_') + '.log'))
            sys.stdout = tee
            t0 = time.time()
            print(f"\n{'#' * 70}\n#  RUN {key}\n{'#' * 70}")
            try:
                rows = run_one(attack, ds, model, cut, raw, device, args)
                append_rows_csv(os.path.join(out_dir, CSV_NAME[attack]), rows, CSV_KEYS[attack])
                status[key] = {'status': 'done', 'runtime_min': round((time.time() - t0) / 60, 1),
                               'finished_at': f"{datetime.now():%Y-%m-%d %H:%M}", 'error': ''}
            except Exception as e:                                    # keep the batch going
                traceback.print_exc()
                status[key] = {'status': 'failed', 'runtime_min': round((time.time() - t0) / 60, 1),
                               'finished_at': f"{datetime.now():%Y-%m-%d %H:%M}",
                               'error': f"{e.__class__.__name__}: {e}"}
            finally:
                sys.stdout = tee.stdout
                tee.close()
                save_status(status_path, status)
                free_memory()
            report = build_report(out_dir, status, args)
            print(f"[{status[key]['status']}] {key} ({status[key]['runtime_min']} min) -> report updated: {report}")

    n_fail = sum(v['status'] == 'failed' for v in status.values())
    print(f"\nAll runs finished. Failed: {n_fail}. Report: {build_report(out_dir, status, args)}")


if __name__ == '__main__':
    main()