import os
import sys
import time
import glob
import shutil
import argparse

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


def _find_engine(root):
    if os.path.exists(os.path.join(HERE, 'defended_engine.py')):
        return HERE
    skip = {'.venv', 'venv', '.git', 'data', 'results', 'checkpoints', '__pycache__'}
    for d, subs, files in os.walk(root):
        subs[:] = [x for x in subs if x not in skip]
        if 'defended_engine.py' in files:
            return d
    raise RuntimeError(f"defended_engine.py not found under {root}")


ROOT = _find_root(HERE)
for _p in (ROOT, HERE, _find_engine(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
import defended_engine as E
from dataset import DatasetLoader
from all_defences.triguard_defense import BackwardLaplace, GradientNoiseServer
from all_attacks.label_leakage_attack import GradientNormLabelLeakageAttack, build_binary_split_loaders

BASE_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_calibration')
OUT_DIR = BASE_DIR
PASS = ('SUCCESS', 'LENIENT')
COLUMNS = ['run_id', 'step', 'dataset', 'model', 'cut', 'sensitivity', 'c_rule', 'C', 'C_leak', 'epsilon',
           'noise_scale', 'client_opt', 'client_lr', 'epochs', 'test_acc', 'train_acc', 'acc_ref', 'acc_drop',
           'label_leak_auc', 'label_leak_L', 'label_leak_verdict', 'sim_acc', 'sim_L', 'sim_verdict',
           'seconds', 'note']
STAT_Q = (0.5, 0.9, 0.99, 0.999)


def qname(q):
    return f"q{q * 100:g}"


def atomic_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False)
    for _ in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(2)
    print(f"  [warn] could not write {path} (open in another program?); latest copy left at {tmp}", flush=True)


class Recorder:

    def __init__(self, per_batch=20000):
        self.per_batch, self.coords, self.norms = per_batch, [], []

    @torch.no_grad()
    def __call__(self, g):
        f = g.detach().reshape(g.shape[0], -1).float()
        self.norms.append(f.norm(dim=1).cpu())
        a = f.abs().reshape(-1)
        if a.numel() > self.per_batch:
            a = a[torch.randint(a.numel(), (self.per_batch,), device=a.device)]
        self.coords.append(a.cpu())
        return None

    def stats(self, task):
        c, n = torch.cat(self.coords).numpy(), torch.cat(self.norms).numpy()
        row = {'task': task, 'coord_mean': float(c.mean()), 'coord_max': float(c.max()),
               'norm_mean': float(n.mean())}
        for q in STAT_Q:
            row[f'coord_{qname(q)}'] = float(np.quantile(c, q))
            row[f'norm_{qname(q)}'] = float(np.quantile(n, q))
        return row


class RecordServer(nn.Module):

    def __init__(self, server, rec):
        super().__init__()
        self.server, self.rec = server, rec

    def forward(self, z):
        if torch.is_grad_enabled() and z.requires_grad:
            z.register_hook(self.rec)
        return self.server(z)


class NoiseAdapter:

    def __init__(self, noise):
        self.noise = noise

    def wrap_server(self, server):
        return GradientNoiseServer(server, self.noise)


def make_ctx(device, quick):
    dl = DatasetLoader(dataset_name=Config.DATASET)
    train_ds, test_ds = dl.train_loader.dataset, dl.test_loader.dataset
    in_ch = 1 if Config.DATASET == 'MNIST' else 3
    img = 28 if Config.DATASET == 'MNIST' else 32
    S = dict(E.SETTINGS_QUICK if quick else E.SETTINGS_FULL)
    ctx = {'S': S, 'device': device, 'in_ch': in_ch, 'img': img, 'train_ds': train_ds, 'test_ds': test_ds,
           'train_loader': E.make_loader(train_ds, True), 'test_loader': E.make_loader(test_ds, False)}
    probe = E.build_client(in_ch).to(device)
    with torch.no_grad():
        z = probe(next(iter(ctx['test_loader']))[0][:2].to(device))
    ctx['n_features'] = z[0].numel()
    return ctx


def train_eval(ctx, epochs, noise=None, record=None, client_opt='adam', client_lr=None, label=''):
    torch.manual_seed(0)
    device = ctx['device']
    client, server = E.build_split(ctx, Config.NUM_CLASSES)
    if record is not None:
        fwd = RecordServer(server, record)
    elif noise is not None:
        fwd = GradientNoiseServer(server, noise)
    else:
        fwd = server
    lr_c = client_lr or Config.LEARNING_RATE
    opt_s = torch.optim.Adam(server.parameters(), lr=Config.LEARNING_RATE)
    if client_opt == 'sgd':
        opt_c = torch.optim.SGD(client.parameters(), lr=lr_c, momentum=0.9)
    else:
        opt_c = torch.optim.Adam(client.parameters(), lr=lr_c)
    t0, train_acc = time.time(), None
    for ep in range(epochs):
        client.train(); server.train()
        seen = correct = 0
        for x, y in ctx['train_loader']:
            x, y = x.to(device), y.to(device)
            opt_s.zero_grad(); opt_c.zero_grad()
            out = fwd(client(x))
            F.cross_entropy(out, y).backward()
            opt_s.step(); opt_c.step()
            correct += int(out.argmax(1).eq(y).sum()); seen += int(y.numel())
        train_acc = 100.0 * correct / max(seen, 1)
        print(f"    [{label}] epoch {ep + 1}/{epochs}  train acc {train_acc:.2f}%  ({time.time() - t0:.0f}s)", flush=True)
    acc = E.evaluate_split(client, fwd, ctx['test_loader'], device)
    print(f"    [{label}] test acc {acc:.2f}%", flush=True)
    return acc, train_acc, time.time() - t0


def leak_loaders(ctx):
    S = ctx['S']
    return build_binary_split_loaders(ctx['train_ds'], target_class=0, positive_ratio=S['leak_ratio'],
                                      batch_size=S['leak_batch'], seed=0)


def measure(ctx, measure_epochs):
    rec = Recorder()
    train_eval(ctx, measure_epochs, record=rec, label='measure classification gradients')
    cls = rec.stats('classification')
    rec = Recorder()
    btr, bte = leak_loaders(ctx)
    torch.manual_seed(0)
    c, s = E.build_split(ctx, 1)
    atk = GradientNormLabelLeakageAttack(client_model=c, server_model=s, dataset=Config.DATASET, target_class=0,
                                         learning_rate=ctx['S']['leak_lr'])
    atk.server_model = RecordServer(atk.server_model, rec)
    print("    [measure label-leakage task gradients] 1 epoch", flush=True)
    atk.run(btr, bte, epochs=1)
    return [cls, rec.stats('label_leakage')]


def judged(key, value):
    if not E.is_valid(key):
        return value, None, 'N/A'
    b = E.baseline(key)
    v, _, L = E.judge(E.ATTACK_INFO[key][1], b['value'], b['floor'], value)
    return value, L, v


def privacy(ctx, C_cls, C_leak, eps):
    torch.manual_seed(0)
    leak = E.run_label_leakage(ctx, NoiseAdapter(BackwardLaplace(ctx['n_features'], epsilon=eps, C=C_leak,
                                                                 sensitivity='per_coord')))
    torch.manual_seed(0)
    sim = E.run_similarity(ctx, NoiseAdapter(BackwardLaplace(ctx['n_features'], epsilon=eps, C=C_cls,
                                                             sensitivity='per_coord')))
    return judged('label_leakage', leak), judged('similarity_label', sim)


def config_paths():
    name = f"{Config.DATASET}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
    return os.path.join(OUT_DIR, f"calib_{name}.csv"), os.path.join(OUT_DIR, f"grad_stats_{name}.csv")


def calibrate(a, device):
    path, stats_path = config_paths()
    if not a.resume:
        for p in (path, stats_path):
            if os.path.exists(p):
                os.replace(p, p + '.old')
                print(f"  existing {p} moved to {p}.old (use --resume to continue it instead)", flush=True)
    rows = pd.read_csv(path).to_dict('records') if os.path.exists(path) else []
    rows = [r for r in rows if not (r['step'] == 'optimizer' and str(r.get('note', '')).startswith('skipped'))]
    done = {r['run_id'] for r in rows}
    eps_list, q_list = a.eps, a.quantiles
    variants = [(v.split(':')[0], float(v.split(':')[1])) for v in a.opt_variants]
    sweep_ids = [f"sweep_{qname(q)}_eps{e:g}" for q in q_list for e in eps_list]
    priv_ids = [f"priv_{qname(q)}_eps{e:g}" for q in q_list for e in eps_list]
    todo = (['ref_off'] + ([] if a.no_current_ref else ['ref_current']) + sweep_ids + priv_ids
            + [f"opt_{o}{lr:g}" for o, lr in variants])
    remaining = [r for r in todo if r not in done]
    print(f"\n{'#' * 78}\n#   TriGuard calibration | {Config.MODEL_NAME} | cut {Config.CUT_LAYER} | {Config.DATASET}"
          f" | device {device}\n#   done {len(todo) - len(remaining)}/{len(todo)} runs"
          f"\n{'#' * 78}", flush=True)
    if not remaining and os.path.exists(stats_path):
        return rows

    ctx = make_ctx(device, a.quick)
    base_stats = os.path.join(BASE_DIR, os.path.basename(stats_path))
    if not os.path.exists(stats_path) and OUT_DIR != BASE_DIR and os.path.exists(base_stats):
        os.makedirs(OUT_DIR, exist_ok=True)
        shutil.copy2(base_stats, stats_path)
        print(f"  reusing measured gradient sizes from {base_stats}", flush=True)
    if os.path.exists(stats_path):
        stats = pd.read_csv(stats_path).to_dict('records')
    else:
        print("\n  step 1/5: measure real cut-layer gradient sizes (no noise)", flush=True)
        stats = measure(ctx, a.measure_epochs)
        atomic_csv(pd.DataFrame(stats), stats_path)
    st = {s['task']: s for s in stats}
    for s in stats:
        print(f"    {s['task']:15s} |g| per coordinate: median {s['coord_q50']:.2e}  q90 {s['coord_q90']:.2e}  "
              f"q99 {s['coord_q99']:.2e}  q99.9 {s['coord_q99.9']:.2e}   (current C = 10)", flush=True)

    def base(run_id, step, **kw):
        r = {c: None for c in COLUMNS}
        r.update({'run_id': run_id, 'step': step, 'dataset': Config.DATASET, 'model': Config.MODEL_NAME,
                  'cut': Config.CUT_LAYER, 'epochs': a.epochs})
        r.update(kw)
        return r

    def save(r):
        rows.append(r)
        done.add(r['run_id'])
        atomic_csv(pd.DataFrame(rows)[COLUMNS], path)

    def get(run_id):
        return next((r for r in rows if r['run_id'] == run_id), None)

    if 'ref_off' not in done:
        print("\n  step 2/5: references at the same training budget", flush=True)
        acc, tr, sec = train_eval(ctx, a.epochs, label='no backward noise')
        save(base('ref_off', 'reference', sensitivity='none', test_acc=acc, train_acc=tr, seconds=sec,
                  note='TriGuard without backward noise (share view does not change training)'))
    acc_ref = float(get('ref_off')['test_acc'])
    if 'ref_current' not in done and not a.no_current_ref:
        n = BackwardLaplace(ctx['n_features'], epsilon=1.0, C=10.0, sensitivity='global')
        acc, tr, sec = train_eval(ctx, a.epochs, noise=n, label='current: global, C=10, eps=1')
        save(base('ref_current', 'reference', sensitivity='global', c_rule='fixed', C=10.0, epsilon=1.0,
                  noise_scale=n.scale(), test_acc=acc, train_acc=tr, acc_ref=acc_ref, acc_drop=acc_ref - acc,
                  seconds=sec, note='setting used in the benchmark run'))

    print("\n  step 3/5: per-coordinate sensitivity, C from measured gradients, epsilon sweep", flush=True)
    for q in q_list:
        C = st['classification'][f'coord_{qname(q)}']
        for e in eps_list:
            rid = f"sweep_{qname(q)}_eps{e:g}"
            if rid in done:
                continue
            n = BackwardLaplace(ctx['n_features'], epsilon=e, C=C, sensitivity='per_coord')
            acc, tr, sec = train_eval(ctx, a.epochs, noise=n, label=f"C={qname(q)} ({C:.2e}), eps={e:g}")
            save(base(rid, 'sweep', sensitivity='per_coord', c_rule=qname(q), C=C, epsilon=e, noise_scale=n.scale(),
                      client_opt='adam', client_lr=Config.LEARNING_RATE, test_acc=acc, train_acc=tr, acc_ref=acc_ref,
                      acc_drop=acc_ref - acc, seconds=sec))

    print("\n  step 4/5: privacy check (label leakage + similarity label) for every sweep setting", flush=True)
    for q in q_list:
        C, C_leak = st['classification'][f'coord_{qname(q)}'], st['label_leakage'][f'coord_{qname(q)}']
        for e in eps_list:
            rid = f"priv_{qname(q)}_eps{e:g}"
            if rid in done:
                continue
            print(f"    privacy: C={qname(q)}, eps={e:g}", flush=True)
            t0 = time.time()
            (la, lL, lv), (sa, sL, sv) = privacy(ctx, C, C_leak, e)
            print(f"    -> label leakage AUC {la:.3f} ({lv})   similarity label {sa:.3f} ({sv})", flush=True)
            save(base(rid, 'privacy', sensitivity='per_coord', c_rule=qname(q), C=C, C_leak=C_leak, epsilon=e,
                      noise_scale=4.0 * C / e, label_leak_auc=la, label_leak_L=lL, label_leak_verdict=lv,
                      sim_acc=sa, sim_L=sL, sim_verdict=sv, seconds=time.time() - t0))

    print("\n  step 5/5: client optimiser on the best private setting", flush=True)
    cands = []
    for q in q_list:
        for e in eps_list:
            sw, pv = get(f"sweep_{qname(q)}_eps{e:g}"), get(f"priv_{qname(q)}_eps{e:g}")
            if sw and pv and pv['label_leak_verdict'] in PASS + ('N/A',) and pv['sim_verdict'] in PASS + ('N/A',):
                cands.append((float(sw['test_acc']), -e, q, e, sw))
    for o, lr in variants:
        rid = f"opt_{o}{lr:g}"
        if rid in done:
            continue
        if not cands:
            save(base(rid, 'optimizer', client_opt=o, client_lr=lr,
                      note='skipped: no sweep setting passed the privacy check'))
            continue
        _, _, q, e, sw = max(cands, key=lambda t: (t[0], t[1]))
        n = BackwardLaplace(ctx['n_features'], epsilon=e, C=float(sw['C']), sensitivity='per_coord')
        acc, tr, sec = train_eval(ctx, a.epochs, noise=n, client_opt=o, client_lr=lr,
                                  label=f"C={qname(q)}, eps={e:g}, client {o} lr={lr:g}")
        save(base(rid, 'optimizer', sensitivity='per_coord', c_rule=qname(q), C=float(sw['C']), epsilon=e,
                  noise_scale=n.scale(), client_opt=o, client_lr=lr, test_acc=acc, train_acc=tr, acc_ref=acc_ref,
                  acc_drop=acc_ref - acc, seconds=sec,
                  note=f"best private sweep setting: adam lr {Config.LEARNING_RATE:g} gave {float(sw['test_acc']):.2f}%"))
    return rows


def summary(max_drop):
    files = sorted(glob.glob(os.path.join(OUT_DIR, 'calib_*.csv')))
    if not files:
        print(f"no calibration files in {OUT_DIR}")
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    sw = d[d.step == 'sweep'].copy()
    pv = d[d.step == 'privacy'][['dataset', 'model', 'cut', 'c_rule', 'epsilon', 'label_leak_auc',
                                 'label_leak_verdict', 'sim_acc', 'sim_verdict']]
    m = sw.drop(columns=['label_leak_auc', 'label_leak_verdict', 'sim_acc', 'sim_verdict']).merge(
        pv, on=['dataset', 'model', 'cut', 'c_rule', 'epsilon'], how='left')
    ok = lambda s: s.isin(PASS + ('N/A',))
    m['private'] = ok(m.label_leak_verdict) & ok(m.sim_verdict)
    m['usable'] = m.private & (m.acc_drop <= max_drop)
    g = m.groupby(['dataset', 'c_rule', 'epsilon']).agg(
        configs=('cut', 'size'), mean_acc_drop=('acc_drop', 'mean'), worst_acc_drop=('acc_drop', 'max'),
        label_leak_defended=('label_leak_verdict', lambda s: int(s.isin(PASS).sum())),
        sim_defended=('sim_verdict', lambda s: int(s.isin(PASS).sum())),
        usable=('usable', 'sum')).reset_index()
    ref = d[d.step == 'reference'].pivot_table(index=['dataset', 'model', 'cut'], columns='run_id',
                                               values='test_acc').reset_index()
    opt = d[d.step == 'optimizer'][['dataset', 'model', 'cut', 'run_id', 'c_rule', 'epsilon', 'test_acc', 'note']]
    atomic_csv(m, os.path.join(OUT_DIR, 'summary_per_config.csv'))
    atomic_csv(g, os.path.join(OUT_DIR, 'summary_per_setting.csv'))
    pd.set_option('display.width', 200)
    print("\nreference accuracy (same training budget):")
    print(ref.to_string(index=False))
    print(f"\nper setting (usable = private on both label attacks and accuracy drop <= {max_drop} points):")
    print(g.to_string(index=False))
    if len(opt):
        print("\nclient optimiser check:")
        print(opt.to_string(index=False))
    print(f"\nsaved {os.path.join(OUT_DIR, 'summary_per_setting.csv')} and summary_per_config.csv")


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description="TriGuard backward-noise calibration")
    ap.add_argument('--dataset', default='CIFAR10', choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--model', default='both', choices=['KAGN', 'PyramidCNN', 'both'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--measure-epochs', type=int, default=1)
    ap.add_argument('--eps', type=float, nargs='+', default=[0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument('--quantiles', type=float, nargs='+', default=[0.9, 0.99])
    ap.add_argument('--opt-variants', nargs='+', default=['adam:0.0001', 'sgd:0.01'])
    ap.add_argument('--max-drop', type=float, default=5.0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--out-subdir', default='')
    ap.add_argument('--no-current-ref', action='store_true')
    a = ap.parse_args()
    if a.out_subdir:
        OUT_DIR = os.path.join(BASE_DIR, a.out_subdir)
    if a.quick:
        OUT_DIR = OUT_DIR + '_quick'
    if a.summary:
        summary(a.max_drop)
        return
    if a.quick:
        a.epochs, a.measure_epochs = 1, 1
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    models = ['KAGN', 'PyramidCNN'] if a.model == 'both' else [a.model]
    for m in models:
        for c in a.cuts:
            Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = a.dataset, m, c
            calibrate(a, device)
    summary(a.max_drop)


if __name__ == '__main__':
    main()