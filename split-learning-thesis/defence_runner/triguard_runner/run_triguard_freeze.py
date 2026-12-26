import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
_r = HERE
while not os.path.exists(os.path.join(_r, 'config.py')) and os.path.dirname(_r) != _r:
    _r = os.path.dirname(_r)
for _p in (_r, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_triguard as CT

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config

E = CT.E
AE_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_freeze')
OUT_DIR = AE_DIR
ENC_PREFIX = 'ae'
COLUMNS = ['run_id', 'step', 'scheme', 'dataset', 'model', 'cut', 'epochs', 'ae_epochs', 'ae_lr', 'ae_test_mse',
           'pretrain_source', 'pretrain_epochs', 'pretrain_lr', 'pretrain_test_acc',
           'frozen_blocks', 'trainable_client_params', 'c_rule', 'C', 'C_leak', 'epsilon', 'client_lr', 'server_lr',
           'test_acc', 'train_acc', 'acc_ref', 'acc_drop', 'label_leak_auc', 'label_leak_L', 'label_leak_verdict',
           'sim_acc', 'sim_L', 'sim_verdict', 'seconds', 'note']
PASS = ('SUCCESS', 'LENIENT', 'N/A')


def read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[''])


class ZeroGrad:
    enabled = True

    @torch.no_grad()
    def __call__(self, grad):
        return torch.zeros_like(grad)


class ZeroAdapter:

    def wrap_server(self, server):
        return CT.GradientNoiseServer(server, ZeroGrad())


def make_decoder(z_shape, in_ch, img):
    c, h, _ = z_shape
    layers = [nn.Conv2d(c, 64, 1), nn.BatchNorm2d(64), nn.ReLU()]
    size = h
    while size * 2 <= img:
        layers += [nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(64, 64, 3, padding=1),
                   nn.BatchNorm2d(64), nn.ReLU()]
        size *= 2
    layers += [nn.Upsample(size=(img, img), mode='bilinear', align_corners=False), nn.Conv2d(64, in_ch, 3, padding=1)]
    return nn.Sequential(*layers)


def paths():
    name = f"{Config.DATASET}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
    return (os.path.join(OUT_DIR, f"freeze_{name}.csv"), os.path.join(OUT_DIR, 'encoders', f"{ENC_PREFIX}_client_{name}.pt"))


def probe_shape(client, ctx):
    was = client.training
    client.eval()
    with torch.no_grad():
        z = client(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=ctx['device']))
    client.train(was)
    return tuple(z.shape[1:])


def pretrain_ae(ctx, epochs, lr, enc_path):
    torch.manual_seed(0)
    device = ctx['device']
    client = E.build_client(ctx['in_ch']).to(device)
    dec = make_decoder(probe_shape(client, ctx), ctx['in_ch'], ctx['img']).to(device)
    opt = torch.optim.Adam(list(client.parameters()) + list(dec.parameters()), lr=lr)
    t0 = time.time()
    for ep in range(epochs):
        client.train(); dec.train()
        tot = n = 0
        for x, _ in ctx['train_loader']:
            x = x.to(device)
            opt.zero_grad()
            loss = F.mse_loss(dec(client(x)), x)
            loss.backward()
            opt.step()
            tot += float(loss) * x.size(0); n += x.size(0)
        print(f"    [autoencoder pretraining, no labels] epoch {ep + 1}/{epochs}  mse {tot / max(n, 1):.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    client.eval(); dec.eval()
    tot = n = 0
    with torch.no_grad():
        for x, _ in ctx['test_loader']:
            x = x.to(device)
            tot += float(F.mse_loss(dec(client(x)), x, reduction='sum')) / x[0].numel(); n += x.size(0)
    os.makedirs(os.path.dirname(enc_path), exist_ok=True)
    torch.save(client.state_dict(), enc_path)
    return tot / max(n, 1), time.time() - t0


def pretrain_public(ctx, epochs, lr, enc_path):
    from torchvision import datasets
    tr = datasets.CIFAR100(root=Config.DATA_DIR, train=True, download=True, transform=ctx['train_ds'].transform)
    te = datasets.CIFAR100(root=Config.DATA_DIR, train=False, download=True, transform=ctx['test_ds'].transform)
    trl, tel = E.make_loader(tr, True), E.make_loader(te, False)
    torch.manual_seed(0)
    device = ctx['device']
    client = E.build_client(ctx['in_ch']).to(device)
    head = E.build_server(ctx['in_ch'], 100).to(device)
    client.eval(); head.eval()
    with torch.no_grad():
        head(client(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=device)))
    opt = torch.optim.Adam(list(client.parameters()) + list(head.parameters()), lr=lr)
    t0 = time.time()
    for ep in range(epochs):
        client.train(); head.train()
        seen = correct = 0
        for x, y in trl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = head(client(x))
            F.cross_entropy(out, y).backward()
            opt.step()
            correct += int(out.argmax(1).eq(y).sum()); seen += int(y.numel())
        print(f"    [CIFAR-100 pretraining, public labels] epoch {ep + 1}/{epochs}  train acc "
              f"{100.0 * correct / max(seen, 1):.2f}%  ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad():
        acc = E.evaluate_split(client, head, tel, device)
    print(f"    [CIFAR-100 pretraining] test acc {acc:.2f}%", flush=True)
    os.makedirs(os.path.dirname(enc_path), exist_ok=True)
    torch.save(client.state_dict(), enc_path)
    return acc, time.time() - t0


def reuse_from_ae(run_id, epochs):
    name = f"{Config.DATASET}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
    f = os.path.join(AE_DIR, f"freeze_{name}.csv")
    if not os.path.exists(f):
        return None
    d = read(f)
    r = d[d.run_id == run_id]
    if not len(r) or (run_id == 'ref_off' and int(r.iloc[0]['epochs']) != epochs):
        return None
    return r.iloc[0].to_dict()


def load_encoder(ctx, enc_path):
    client = E.build_client(ctx['in_ch']).to(ctx['device'])
    client.load_state_dict(torch.load(enc_path, map_location=ctx['device']))
    return client


def train_frozen(ctx, epochs, enc_path, scheme, noise=None, client_lr=None, label=''):
    torch.manual_seed(0)
    device = ctx['device']
    client = load_encoder(ctx, enc_path)
    server = E.build_server(ctx['in_ch'], Config.NUM_CLASSES).to(device)
    client.eval(); server.eval()
    with torch.no_grad():
        server(client(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=device)))
    blocks = client.client_layers
    frozen = blocks if scheme == 'full' else blocks[:-1]
    for p in frozen.parameters():
        p.requires_grad_(False)
    trainable = [p for p in client.parameters() if p.requires_grad]
    opt_s = torch.optim.Adam(server.parameters(), lr=Config.LEARNING_RATE)
    opt_c = torch.optim.Adam(trainable, lr=client_lr) if trainable else None
    fwd = CT.GradientNoiseServer(server, noise) if (noise is not None and trainable) else server
    t0, train_acc = time.time(), None
    for ep in range(epochs):
        server.train()
        client.eval()
        if trainable:
            blocks[-1].train()
        seen = correct = 0
        for x, y in ctx['train_loader']:
            x, y = x.to(device), y.to(device)
            opt_s.zero_grad()
            if opt_c is not None:
                opt_c.zero_grad()
                out = fwd(client(x))
            else:
                with torch.no_grad():
                    z = client(x)
                out = fwd(z)
            F.cross_entropy(out, y).backward()
            opt_s.step()
            if opt_c is not None:
                opt_c.step()
            correct += int(out.argmax(1).eq(y).sum()); seen += int(y.numel())
        train_acc = 100.0 * correct / max(seen, 1)
        print(f"    [{label}] epoch {ep + 1}/{epochs}  train acc {train_acc:.2f}%  ({time.time() - t0:.0f}s)",
              flush=True)
    with torch.no_grad():
        acc = E.evaluate_split(client, fwd, ctx['test_loader'], device)
    print(f"    [{label}] test acc {acc:.2f}%", flush=True)
    n_frozen = len(frozen)
    return acc, train_acc, time.time() - t0, n_frozen, sum(p.numel() for p in trainable)


def grad_stats(ctx, measure_epochs):
    _, stats_path = CT.config_paths()
    if os.path.exists(stats_path):
        stats = pd.read_csv(stats_path).to_dict('records')
        print(f"  reusing measured gradient sizes from {stats_path}", flush=True)
    else:
        print("  measuring real cut-layer gradient sizes (no noise)", flush=True)
        stats = CT.measure(ctx, measure_epochs)
        CT.atomic_csv(pd.DataFrame(stats), stats_path)
    return {s['task']: s for s in stats}


def reused_privacy(q, eps):
    cal_path, _ = CT.config_paths()
    if not os.path.exists(cal_path):
        return None
    d = read(cal_path)
    r = d[d.run_id == f"priv_{CT.qname(q)}_eps{eps:g}"]
    return r.iloc[0].to_dict() if len(r) else None


def run_config(a, device):
    path, enc_path = paths()
    if not a.resume and os.path.exists(path):
        os.replace(path, path + '.old')
        print(f"  existing {path} moved to {path}.old (use --resume to continue it instead)", flush=True)
    rows = read(path).to_dict('records') if os.path.exists(path) else []
    done = {r['run_id'] for r in rows}
    pre_id = 'ae_pretrain' if a.pretrain == 'autoencoder' else 'public_pretrain'
    todo = [pre_id, 'ref_off'] + [f"train_{s}" for s in a.schemes] + [f"priv_{s}" for s in a.schemes]
    print("\n" + "#" * 78)
    print(f"#   TriGuard freeze test | {Config.MODEL_NAME} | cut {Config.CUT_LAYER} | {Config.DATASET} | "
          f"pretraining: {a.pretrain} | device {device}")
    print(f"#   done {len(done & set(todo))}/{len(todo)} runs")
    print("#" * 78, flush=True)
    if all(t in done for t in todo) and os.path.exists(enc_path):
        return
    ctx = CT.make_ctx(device, a.quick)

    def base(run_id, step, **kw):
        r = {c: None for c in COLUMNS}
        r.update({'run_id': run_id, 'step': step, 'dataset': Config.DATASET, 'model': Config.MODEL_NAME,
                  'cut': Config.CUT_LAYER, 'epochs': a.epochs, 'server_lr': Config.LEARNING_RATE,
                  'pretrain_source': a.pretrain})
        if a.pretrain == 'autoencoder':
            r.update({'ae_epochs': a.ae_epochs, 'ae_lr': a.ae_lr})
        else:
            r.update({'pretrain_epochs': a.pretrain_epochs, 'pretrain_lr': a.pretrain_lr})
        r.update(kw)
        return r

    def save(r):
        rows[:] = [x for x in rows if x['run_id'] != r['run_id']] + [r]
        done.add(r['run_id'])
        CT.atomic_csv(pd.DataFrame(rows)[COLUMNS], path)

    def get(run_id):
        return next((r for r in rows if r['run_id'] == run_id), None)

    if pre_id not in done or not os.path.exists(enc_path):
        if a.pretrain == 'autoencoder':
            print("\n  step 1/4: self-supervised client pretraining (autoencoder on the client's own images, "
                  "no labels)", flush=True)
            mse, sec = pretrain_ae(ctx, a.ae_epochs, a.ae_lr, enc_path)
            save(base(pre_id, 'pretrain', ae_test_mse=mse, seconds=sec,
                      note='client encoder trained with a local decoder; labels and server not used'))
        else:
            print("\n  step 1/4: client pretraining on public CIFAR-100 (own model with a 100-class server part, "
                  "server part discarded afterwards)", flush=True)
            pacc, sec = pretrain_public(ctx, a.pretrain_epochs, a.pretrain_lr, enc_path)
            save(base(pre_id, 'pretrain', pretrain_test_acc=pacc, seconds=sec,
                      note='public CIFAR-100 labels only; no CIFAR-10 labels and no server involved'))

    if 'ref_off' not in done:
        prev = reuse_from_ae('ref_off', a.epochs) if a.pretrain != 'autoencoder' else None
        if prev is not None:
            print("\n  step 2/4: reference reused from the autoencoder run (same budget and seed)", flush=True)
            save(base('ref_off', 'reference', scheme='none', test_acc=prev['test_acc'], train_acc=prev['train_acc'],
                      seconds=0.0, note='reused from results/triguard_freeze (identical reference run)'))
        else:
            print("\n  step 2/4: reference, no defence, nothing frozen, same training budget", flush=True)
            acc, tr, sec = CT.train_eval(ctx, a.epochs, label='reference: no noise, no freezing')
            save(base('ref_off', 'reference', scheme='none', test_acc=acc, train_acc=tr, seconds=sec,
                      note='random init, client trained with clean gradients'))
    acc_ref = float(get('ref_off')['test_acc'])

    st = grad_stats(ctx, a.measure_epochs) if 'partial' in a.schemes else None
    q = a.quantile
    C = float(st['classification'][f'coord_{CT.qname(q)}']) if st else None
    C_leak = float(st['label_leakage'][f'coord_{CT.qname(q)}']) if st else None

    print("\n  step 3/4: split training with the pretrained client", flush=True)
    for s in a.schemes:
        rid = f"train_{s}"
        if rid in done:
            continue
        if s == 'full':
            acc, tr, sec, nf, nt = train_frozen(ctx, a.epochs, enc_path, 'full',
                                                label='full freeze: client never trains, no gradient sent')
            save(base(rid, 'train', scheme='full', frozen_blocks=nf, trainable_client_params=nt, test_acc=acc,
                      train_acc=tr, acc_ref=acc_ref, acc_drop=acc_ref - acc, seconds=sec,
                      note='server receives no gradient path to the client'))
        else:
            n = CT.BackwardLaplace(ctx['n_features'], epsilon=a.eps, C=C, sensitivity='per_coord')
            acc, tr, sec, nf, nt = train_frozen(ctx, a.epochs, enc_path, 'partial', noise=n, client_lr=a.client_lr,
                                                label=f"partial freeze: last block trains, noise eps={a.eps:g} "
                                                      f"C={CT.qname(q)}")
            save(base(rid, 'train', scheme='partial', frozen_blocks=nf, trainable_client_params=nt,
                      c_rule=CT.qname(q), C=C, C_leak=C_leak, epsilon=a.eps, client_lr=a.client_lr, test_acc=acc,
                      train_acc=tr, acc_ref=acc_ref, acc_drop=acc_ref - acc, seconds=sec,
                      note='all client blocks frozen except the last' if nf else 'cut 1: single client block, '
                                                                             'nothing frozen, pretrained start'))

    print("\n  step 4/4: privacy check (label leakage + similarity label)", flush=True)
    for s in a.schemes:
        rid = f"priv_{s}"
        if rid in done:
            continue
        t0 = time.time()
        prev_full = reuse_from_ae('priv_full', a.epochs) if (s == 'full' and a.pretrain != 'autoencoder') else None
        if prev_full is not None:
            la, lL, lv = prev_full['label_leak_auc'], prev_full['label_leak_L'], prev_full['label_leak_verdict']
            sa, sL, sv = prev_full['sim_acc'], prev_full['sim_L'], prev_full['sim_verdict']
            note = 'reused from results/triguard_freeze: no gradient is sent, independent of the pretraining'
        elif s == 'full':
            torch.manual_seed(0)
            leak = E.run_label_leakage(ctx, ZeroAdapter())
            torch.manual_seed(0)
            sim = E.run_similarity(ctx, ZeroAdapter())
            (la, lL, lv), (sa, sL, sv) = CT.judged('label_leakage', leak), CT.judged('similarity_label', sim)
            note = 'no gradient is sent to the client, so the attacks observe zeros'
        else:
            prev = reused_privacy(q, a.eps)
            if prev is not None:
                la, lL, lv = prev['label_leak_auc'], prev['label_leak_L'], prev['label_leak_verdict']
                sa, sL, sv = prev['sim_acc'], prev['sim_L'], prev['sim_verdict']
                note = 'same noise setting already checked in triguard_calibration, reused'
            else:
                (la, lL, lv), (sa, sL, sv) = CT.privacy(ctx, C, C_leak, a.eps)
                note = 'noise on the gradient sent to the last client block'
        print(f"    {s}: label leakage AUC {la:.3f} ({lv})   similarity label {sa:.3f} ({sv})", flush=True)
        save(base(rid, 'privacy', scheme=s, c_rule=CT.qname(q) if s == 'partial' else None,
                  C=C if s == 'partial' else None, C_leak=C_leak if s == 'partial' else None,
                  epsilon=a.eps if s == 'partial' else None, label_leak_auc=la, label_leak_L=lL,
                  label_leak_verdict=lv, sim_acc=sa, sim_L=sL, sim_verdict=sv, seconds=time.time() - t0, note=note))


def summary():
    files = sorted(f for f in os.listdir(OUT_DIR) if f.startswith('freeze_') and f.endswith('.csv')) \
        if os.path.isdir(OUT_DIR) else []
    if not files:
        print(f"no freeze results in {OUT_DIR}")
        return
    d = pd.concat([read(os.path.join(OUT_DIR, f)) for f in files], ignore_index=True)
    out = []
    for (ds, m, c), g in d.groupby(['dataset', 'model', 'cut']):
        row = {'dataset': ds, 'model': m, 'cut': c}
        ref = g[g.run_id == 'ref_off']
        row['ref_acc'] = float(ref.test_acc.iloc[0]) if len(ref) else np.nan
        ae = g[g.run_id == 'ae_pretrain']
        if len(ae):
            row['ae_test_mse'] = float(ae.ae_test_mse.iloc[0])
        pub = g[g.run_id == 'public_pretrain']
        if len(pub):
            row['cifar100_pretrain_acc'] = float(pub.pretrain_test_acc.iloc[0])
        for s in ('full', 'partial'):
            t, p = g[g.run_id == f"train_{s}"], g[g.run_id == f"priv_{s}"]
            row[f'{s}_acc'] = float(t.test_acc.iloc[0]) if len(t) else np.nan
            row[f'{s}_drop'] = float(t.acc_drop.iloc[0]) if len(t) else np.nan
            row[f'{s}_label_leak'] = p.label_leak_verdict.iloc[0] if len(p) else None
            row[f'{s}_similarity'] = p.sim_verdict.iloc[0] if len(p) else None
            ok = len(p) and p.label_leak_verdict.iloc[0] in PASS and p.sim_verdict.iloc[0] in PASS
            row[f'{s}_private'] = bool(ok)
        out.append(row)
    s = pd.DataFrame(out)
    CT.atomic_csv(s, os.path.join(OUT_DIR, 'summary_freeze.csv'))
    pd.set_option('display.width', 220)
    print(s.round(2).to_string(index=False))
    print(f"\nsaved {os.path.join(OUT_DIR, 'summary_freeze.csv')}")


def main():
    global OUT_DIR, AE_DIR, ENC_PREFIX
    ap = argparse.ArgumentParser(description="TriGuard label component: frozen self-supervised client")
    ap.add_argument('--datasets', nargs='+', default=['CIFAR10', 'MNIST'], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--model', default='both', choices=['KAGN', 'PyramidCNN', 'both'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--schemes', nargs='+', default=['full', 'partial'], choices=['full', 'partial'])
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--pretrain', default='autoencoder', choices=['autoencoder', 'cifar100'])
    ap.add_argument('--ae-epochs', type=int)
    ap.add_argument('--ae-lr', type=float)
    ap.add_argument('--pretrain-epochs', type=int)
    ap.add_argument('--pretrain-lr', type=float)
    ap.add_argument('--client-lr', type=float, required=True)
    ap.add_argument('--eps', type=float, required=True)
    ap.add_argument('--quantile', type=float, required=True)
    ap.add_argument('--measure-epochs', type=int, default=1)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--summary', action='store_true')
    if '--summary' in sys.argv:
        a = argparse.Namespace(summary=True, quick='--quick' in sys.argv,
                               pretrain='cifar100' if 'cifar100' in sys.argv else 'autoencoder')
    else:
        a = ap.parse_args()
        if a.pretrain == 'autoencoder' and (a.ae_epochs is None or a.ae_lr is None):
            ap.error("--pretrain autoencoder needs --ae-epochs and --ae-lr")
        if a.pretrain == 'cifar100':
            if a.pretrain_epochs is None or a.pretrain_lr is None:
                ap.error("--pretrain cifar100 needs --pretrain-epochs and --pretrain-lr")
            if a.datasets != ['CIFAR10']:
                ap.error("--pretrain cifar100 only applies to --datasets CIFAR10")
    if a.quick:
        AE_DIR = AE_DIR + '_quick'
    OUT_DIR = os.path.join(AE_DIR, 'public_cifar100') if a.pretrain == 'cifar100' else AE_DIR
    ENC_PREFIX = 'cifar100' if a.pretrain == 'cifar100' else 'ae'
    if a.summary:
        summary()
        return
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    models = ['KAGN', 'PyramidCNN'] if a.model == 'both' else [a.model]
    for ds in a.datasets:
        for m in models:
            for c in a.cuts:
                Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, m, c
                Config.NUM_CLASSES = 10
                run_config(a, device)
    summary()


if __name__ == '__main__':
    main()