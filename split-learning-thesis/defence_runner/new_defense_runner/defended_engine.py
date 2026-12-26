import os
import time
import sys
import math
import argparse
import traceback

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


ROOT = _find_root(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from util.threshold_rule import leakage_score, SUCCESS_MARGIN, LENIENT_MARGIN

RUNNER_VERSION = 2
SUCCESS, LENIENT, FAILED, NOT_APPLICABLE = "SUCCESS", "LENIENT", "FAILED", "N/A"
DETECTED, DETECT_PARTIAL, NOT_DETECTED = "SUCCESS", "PARTIAL", "FAILED"
BASELINE_CSV = os.path.join(ROOT, 'util', 'undefended_baselines.csv')

ATTACK_INFO = {
    "whitebox": ("White-box model inversion", "reconstruction"),
    "ae_decoder": ("AE decoder inversion", "reconstruction"),
    "fsha": ("FSHA feature-space hijacking", "reconstruction"),
    "fora": ("FORA feature-oriented reconstruction", "reconstruction"),
    "label_leakage": ("Label leakage (norm + cosine gradient scoring)", "label_inference"),
    "similarity_label": ("Similarity label inference (gradient clustering)", "label_cluster"),
    "poison_client": ("Backdoor poisoning, client attacker (BadNets patch)", "backdoor"),
    "poison_server": ("Backdoor poisoning, server attacker (Tajalli et al.)", "backdoor"),
    "pcat": ("PCAT pseudo-client functionality stealing", "model_stealing"),
    "property": ("Property inference (Mao et al.)", "property"),
    "membership": ("Membership inference (Shokri et al.)", "membership"),
}
RECON = ('whitebox', 'ae_decoder', 'fsha', 'fora')
KEEP_FROM_V1 = ('ae_decoder', 'label_leakage', 'similarity_label', 'property')
TRAIN_PATH_NOTE = 'victim trained through the defence'
REDO_WITHOUT_NOTE = ('pcat', 'membership')
REDO_IF_TRAINS_THROUGH = ('property',)
METRIC_NAME = {"label_inference": "LeakAUC", "label_cluster": "ClusterAcc", "backdoor": "ASR%",
               "reconstruction": "SSIM", "model_stealing": "StolenAcc", "property": "PropAcc",
               "membership": "AUC", "detection": "Detect@"}

SUMMARY_COLUMNS = ['dataset', 'model', 'cut_layer', 'attack', 'attack_name', 'attack_family', 'defense',
                   'defense_stage', 'metric', 'metric_no_defense', 'metric_with_defense', 'floor', 'leakage_score',
                   'verdict', 'defense_working', 'reason', 'accuracy_no_defense', 'accuracy_with_defense',
                   'delta_accuracy', 'psnr_with_defense', 'note', 'runner_version']

SETTINGS_FULL = dict(wb_images=32, wb_iters=1000, wb_lr=1e-2, ae_epochs=50, ae_train_batches=250, ae_test_batches=32,
                     fsha_eval_images=32, fora_eval_images=32, leak_epochs=5, leak_lr=1e-4, leak_batch=128,
                     leak_ratio=0.1, sim_epochs=1, bd_epochs=10, bd_target=0, bd_rate=0.05, bd_patch=4,
                     bd_value=1.0, pcat_vanilla=5000, prop_aux=5000, prop_eval=10000, prop_epochs=30,
                     mia_shadows=10, mia_target=None, sl_epochs=None, quick=False)
SETTINGS_QUICK = dict(SETTINGS_FULL, wb_images=4, wb_iters=20, ae_epochs=2, ae_train_batches=8, ae_test_batches=2,
                      fsha_eval_images=4, fora_eval_images=4, leak_epochs=1, bd_epochs=1, pcat_vanilla=50,
                      prop_aux=500, prop_eval=1000, prop_epochs=3, mia_shadows=2, mia_target=300, sl_epochs=1,
                      quick=True)
QUICK_ITERS = 30
QUICK_MODE = False


class DefenceAdapter:

    name = 'undefined'
    stage_text = 'inference: defended view of the smashed data'
    attacks = frozenset()
    not_workable = 'this defence does not act on what this attack uses'
    is_detector = False

    def setup(self, n_features, shape, device, in_ch, loader):
        self.n_features, self.shape, self.device, self.in_ch, self.loader = n_features, shape, device, in_ch, loader
        self.build()

    def build(self):
        pass

    def fit(self, client, loader):
        pass

    def view(self, smashed):
        return smashed

    def view_module(self):
        return _ViewModule(self.view)

    def wrap_server(self, server):
        return server

    def client_for_defence(self, client):
        return client

    def custom_attack(self, key, ctx):
        return None

    def stage(self):
        return self.stage_text

    def tag(self):
        return self.name


class _ViewModule(nn.Module):

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        y = self.fn(x)
        return x + (y - x).detach() if torch.is_tensor(y) else x


class _GradPerturb(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, fn):
        ctx.fn = fn
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return (ctx.fn(grad) if ctx.fn is not None else grad), None


class ProtectedServer(nn.Module):

    def __init__(self, server, fwd=None, grad_fn=None, end_iter=None):
        super().__init__()
        self.server_model = server
        self.fwd = fwd
        self.grad_fn = grad_fn
        self.end_iter = end_iter
        self.calls = 0

    def forward(self, smashed):
        x = self.fwd(smashed) if self.fwd is not None else smashed
        if torch.is_grad_enabled() and getattr(smashed, 'requires_grad', False):
            if self.grad_fn is not None:
                x = _GradPerturb.apply(x, self.grad_fn)
            if self.end_iter is not None:
                self.end_iter()
            self.calls += 1
        return self.server_model(x)


def _missing(v):
    try:
        return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() in ('', '-'))
    except Exception:
        return True


def _f(v):
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


_BASE = None


def baselines():
    global _BASE
    if _BASE is None:
        d = pd.read_csv(BASELINE_CSV, keep_default_na=False, na_values=[''])
        _BASE = {(r.attack, r.dataset, r.model, int(r.cut)): r._asdict() for r in d.itertuples(index=False)}
    return _BASE


def baseline(key):
    return baselines().get((key, Config.DATASET, Config.MODEL_NAME, int(Config.CUT_LAYER)))


def is_valid(key):
    b = baseline(key)
    return b is not None and str(b['valid']).strip().lower() in ('true', '1', 'yes')


def judge(family, base, floor, dfd):
    name = METRIC_NAME[family]
    if _f(base) is None or _f(dfd) is None or _f(floor) is None:
        return NOT_APPLICABLE, "metric unavailable", None
    L = leakage_score(dfd, floor, base)
    if L is None:
        return NOT_APPLICABLE, "undefended value does not exceed the floor", None
    fmt = '.1f' if family in ('backdoor', 'model_stealing', 'property') else '.3f'
    change = f"{name} {float(base):{fmt}} -> {float(dfd):{fmt}} (floor {float(floor):{fmt}}), L = {L:.3f}"
    if L <= SUCCESS_MARGIN:
        return SUCCESS, f"{change} <= {SUCCESS_MARGIN}: defended", L
    if L <= LENIENT_MARGIN:
        return LENIENT, f"{change} <= {LENIENT_MARGIN}: defended (lenient)", L
    return FAILED, f"{change} > {LENIENT_MARGIN}: still leaks", L


def base_row(key, tag, stage):
    return {'dataset': Config.DATASET, 'model': Config.MODEL_NAME, 'cut_layer': Config.CUT_LAYER, 'attack': key,
            'attack_name': ATTACK_INFO[key][0], 'attack_family': ATTACK_INFO[key][1], 'defense': tag,
            'defense_stage': stage, 'runner_version': RUNNER_VERSION}


def make_row(key, tag, stage, dfd, acc1, note='', psnr=None):
    b = baseline(key)
    fam = ATTACK_INFO[key][1]
    v, why, L = judge(fam, b['value'], b['floor'], dfd)
    acc0 = _f(b.get('base_acc'))
    row = base_row(key, tag, stage)
    row.update({'metric': METRIC_NAME[fam], 'metric_no_defense': _f(b['value']), 'metric_with_defense': _f(dfd),
                'floor': _f(b['floor']), 'leakage_score': L, 'verdict': v, 'reason': why,
                'defense_working': {SUCCESS: 'YES', LENIENT: 'YES (lenient)', FAILED: 'NO'}.get(v, v),
                'accuracy_no_defense': acc0, 'accuracy_with_defense': _f(acc1),
                'delta_accuracy': (_f(acc1) - acc0) if (_f(acc1) is not None and acc0 is not None) else None,
                'psnr_with_defense': _f(psnr), 'note': note})
    return row


def na_row(key, tag, stage, reason):
    row = base_row(key, tag, stage)
    b = baseline(key)
    row.update({'metric': METRIC_NAME[ATTACK_INFO[key][1]], 'verdict': NOT_APPLICABLE, 'defense_working': NOT_APPLICABLE,
                'reason': reason, 'metric_no_defense': _f(b['value']) if b else None,
                'floor': _f(b['floor']) if b else None})
    return row


def save_results(rows, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    df = pd.DataFrame(rows)
    for c in SUMMARY_COLUMNS:
        if c not in df.columns:
            df[c] = None
    extra = [c for c in df.columns if c not in SUMMARY_COLUMNS]
    tmp = f"{path}.{os.getpid()}.tmp"
    df[SUMMARY_COLUMNS + extra].to_csv(tmp, index=False)
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(2)
    print(f"  [warn] could not write {path} (open in another program?); results kept in memory and "
          f"saved on the next write; latest copy left at {tmp}", flush=True)


def print_table(rows, title):
    print("\n" + "=" * 112 + f"\n  {title}\n" + "=" * 112, flush=True)
    print(f"  {'attack':<18}{'metric':<11}{'undefended':>11}{'defended':>11}{'floor':>9}{'L':>8}  verdict", flush=True)
    for r in rows:
        def s(x, f='.3f'):
            x = _f(x)
            return '-' if x is None else f"{x:{f}}"
        print(f"  {r['attack']:<18}{str(r.get('metric', '')):<11}{s(r.get('metric_no_defense')):>11}"
              f"{s(r.get('metric_with_defense')):>11}{s(r.get('floor')):>9}{s(r.get('leakage_score')):>8}  "
              f"{r.get('verdict')}  {str(r.get('reason', ''))[:70]}", flush=True)


from dataset import DatasetLoader
from all_model.kagn_models import KAGNClientModel, KAGNServerModel
from all_model.pyramid_cnn import PyramidCNNClientModel, PyramidCNNServerModel
from all_attacks.attacks_whitebox import WhiteBoxInversionAttack
from all_attacks.ae_decoder_attack import run_ae_decoder_attack
import all_attacks.fsha_attack as FS
from all_attacks.fora_attack import FORAAttack
from all_attacks.similarity_label_attack import SimilarityLabelInferenceAttack
from all_attacks.label_leakage_attack import GradientNormLabelLeakageAttack, build_binary_split_loaders
from all_attacks.backdoor_poison_attack import BackdoorPoisonAttack
from all_attacks.pcat_attack import PCATAttack
from all_attacks.property_inference_attack import MaoPropertyInference, PROPERTIES
from all_attacks.membership_inference_attack import ShokriMembershipInference
from util.split_env import load_raw_datasets, train_split_model, evaluate_accuracy
from util.split_env import make_loader as env_loader


def build_client(in_ch):
    if Config.MODEL_NAME == "KAGN":
        return KAGNClientModel(cut_layer=Config.CUT_LAYER, in_channels=in_ch, degree=Config.DEGREE)
    return PyramidCNNClientModel(cut_layer=Config.CUT_LAYER, in_channels=in_ch)


def build_server(in_ch, num_classes):
    if Config.MODEL_NAME == "KAGN":
        return KAGNServerModel(cut_layer=Config.CUT_LAYER, num_classes=num_classes,
                               in_channels=in_ch, degree=Config.DEGREE)
    return PyramidCNNServerModel(cut_layer=Config.CUT_LAYER, num_classes=num_classes, in_channels=in_ch)


def build_split(ctx, num_classes):
    c = build_client(ctx['in_ch']).to(ctx['device'])
    s = build_server(ctx['in_ch'], num_classes).to(ctx['device'])
    c.eval(); s.eval()
    with torch.no_grad():
        s(c(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=ctx['device'])))
    c.train(); s.train()
    return c, s


def make_loader(ds, shuffle, drop_last=False, batch_size=None):
    return DataLoader(ds, batch_size=batch_size or Config.BATCH_SIZE, shuffle=shuffle, drop_last=drop_last,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def denorm(x, dataset):
    return FS.denormalize(x, dataset)


class ViewClient(nn.Module):

    def __init__(self, client, view):
        super().__init__()
        self.client = client
        self.view = view

    def forward(self, x):
        with torch.no_grad():
            return self.view(self.client(x))


def victim_path(kind):
    suffix = '_quick' if QUICK_MODE else ''
    return (f"{Config.SAVE_DIR}/victim_{kind}_{Config.MODEL_NAME.lower()}"
            f"_cut{Config.CUT_LAYER}_{Config.DATASET}{suffix}.pth")


@torch.no_grad()
def evaluate_split(client, server, loader, device):
    client.eval()
    if isinstance(server, nn.Module):
        server.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += int(server(client(x)).argmax(1).eq(y).sum())
        total += int(y.numel())
    return 100.0 * correct / max(total, 1)


def train_split(client, server, train_loader, test_loader, device, epochs, wrap=None, label=''):
    import torch.nn.functional as F
    fwd = wrap(server) if wrap is not None else server
    opt = torch.optim.Adam(list(client.parameters()) + list(server.parameters()), lr=Config.LEARNING_RATE)
    for ep in range(epochs):
        client.train(); server.train()
        seen = correct = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = fwd(client(x))
            F.cross_entropy(out, y).backward()
            opt.step()
            correct += int(out.argmax(1).eq(y).sum()); seen += int(y.numel())
        print(f"    [{label}] epoch {ep + 1}/{epochs}  train acc {100.0 * correct / max(seen, 1):.2f}%", flush=True)
    return evaluate_split(client, fwd, test_loader, device)


def load_or_train_victim(client, server, train_loader, test_loader, device, epochs, kind, wrap=None):
    path = victim_path(kind)
    os.makedirs(Config.SAVE_DIR, exist_ok=True)
    if os.path.exists(path):
        try:
            ck = torch.load(path, map_location=device)
            client.load_state_dict(ck['client_state']); server.load_state_dict(ck['server_state'])
            acc = ck.get('accuracy')
            if acc is None:
                acc = evaluate_split(client, wrap(server) if wrap else server, test_loader, device)
            print(f"  loaded {kind} model from {path}  (test acc {acc:.2f}%)", flush=True)
            return float(acc)
        except Exception as exc:
            print(f"  could not load {path} ({type(exc).__name__}: {exc}); retraining", flush=True)
    print(f"  training {kind} model for {epochs} epoch(s) -> {path}", flush=True)
    acc = train_split(client, server, train_loader, test_loader, device, epochs, wrap=wrap, label=kind)
    torch.save({'client_state': client.state_dict(), 'server_state': server.state_dict(), 'accuracy': acc}, path)
    print(f"  {kind} model test acc {acc:.2f}%  (saved)", flush=True)
    return float(acc)


def img_tag(tag):
    suffix = '_quick' if QUICK_MODE else ''
    return f"{tag}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_{Config.DATASET}{suffix}"


def save_grid(originals, recons, attack, tag, n=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if originals is None or recons is None or len(originals) == 0:
        return None
    o = originals[:n].detach().cpu().float().clamp(0, 1)
    r = recons[:n].detach().cpu().float().clamp(0, 1)
    k = min(len(o), len(r))
    if k == 0:
        return None
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(2, k, figsize=(1.6 * k, 3.6))
    ax = np.atleast_2d(ax)
    for i in range(k):
        for row, img in ((0, o[i]), (1, r[i])):
            a = ax[row, i]
            a.imshow(img.permute(1, 2, 0).squeeze(), cmap='gray' if img.shape[0] == 1 else None, vmin=0, vmax=1)
            a.axis('off')
    ax[0, 0].set_title('original', loc='left', fontsize=8)
    ax[1, 0].set_title('reconstructed', loc='left', fontsize=8)
    fig.suptitle(f"{attack} -- {tag.replace('_', ' ')}\n{Config.DATASET} | {Config.MODEL_NAME} | cut {Config.CUT_LAYER}",
                 fontsize=9)
    path = f"{Config.RESULTS_DIR}/{attack}_{img_tag(tag)}.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"     saved {path}", flush=True)
    return path


def run_whitebox(ctx, client, view, tag):
    S, dev, ds = ctx['S'], ctx['device'], Config.DATASET
    client.eval()
    atk = WhiteBoxInversionAttack(client_model=client, dataset=ds, iterations=S['wb_iters'], lr=S['wb_lr'])
    ssim, psnr, keep_o, keep_r, seen = [], [], [], [], 0
    for x, _ in ctx['test_loader']:
        if seen >= S['wb_images']:
            break
        x = x[:S['wb_images'] - seen].to(dev)
        with torch.no_grad():
            z = view(client(x))
        rec = atk.reconstruct(z, x.shape)
        orig = denorm(x, ds)
        for i in range(x.shape[0]):
            ssim.append(float(FS.compute_ssim(orig[i:i + 1], rec[i:i + 1])))
            psnr.append(float(FS.compute_psnr(orig[i], rec[i])))
        keep_o.append(orig.detach().cpu()); keep_r.append(rec.detach().cpu())
        seen += x.shape[0]
    save_grid(torch.cat(keep_o), torch.cat(keep_r), 'whitebox', tag)
    return float(np.mean(ssim)), float(np.mean(psnr))


def run_ae(ctx, client, view, tag):
    S = ctx['S']
    s, ae_o, ae_r = run_ae_decoder_attack(ViewClient(client, view), ctx['train_loader'], ctx['test_loader'],
                                          ctx['device'], Config.DATASET, ae_epochs=S['ae_epochs'],
                                          collect_train_batches=S['ae_train_batches'],
                                          collect_test_batches=S['ae_test_batches'], label=f'AE vs {tag}')
    save_grid(ae_o, ae_r, 'ae_decoder', tag)
    return s['mean_ssim'], s['mean_psnr']


def run_fsha(ctx, view, tag):
    S, dev, in_ch = ctx['S'], ctx['device'], ctx['in_ch']
    b = baseline('fsha')
    iters = QUICK_ITERS if S['quick'] else int(float(b['fsha_iters']))
    clone = str(b['fsha_pilot']).strip() == 'clone'
    FS.PILOT_MODE = 'clone' if clone else 'paper'
    Config.FSHA_ITERATIONS = iters
    atk = FS.FSHAAttack(client_model=build_client(in_ch).to(dev), in_channels=in_ch, dataset=Config.DATASET,
                        pilot_builder=(lambda: build_client(in_ch).to(dev)) if clone else None,
                        view_fn=view, tag=img_tag(tag))
    atk.hijack(make_loader(ctx['train_ds'], True, drop_last=True), make_loader(ctx['test_ds'], True, drop_last=True),
               iterations=iters)
    s = atk.reconstruct(make_loader(ctx['train_ds'], False), num_images=S['fsha_eval_images'], tag=img_tag(tag))
    return s['ssim'], s['psnr'], f"pilot {'clone' if clone else 'paper'}, {iters} iterations"


def run_fora(ctx, client, view, tag):
    S, in_ch = ctx['S'], ctx['in_ch']
    b = baseline('fora')
    iters = QUICK_ITERS if S['quick'] else int(float(b['fora_iters']))
    atk = FORAAttack(victim_client=ViewClient(client, view), substitute_builder=lambda: build_client(in_ch),
                     in_channels=in_ch, dataset=Config.DATASET, tag=img_tag(tag))
    atk.run(make_loader(ctx['train_ds'], True, drop_last=True), make_loader(ctx['test_ds'], True, drop_last=True),
            iterations=iters)
    s = atk.reconstruct(make_loader(ctx['train_ds'], False), num_images=S['fora_eval_images'], tag=img_tag(tag))
    return s['ssim'], s['psnr'], f"{iters} iterations"


def run_label_leakage(ctx, adapter):
    S = ctx['S']
    btr, bte = build_binary_split_loaders(ctx['train_ds'], target_class=0, positive_ratio=S['leak_ratio'],
                                          batch_size=S['leak_batch'], seed=0)
    c, s = build_split(ctx, 1)
    atk = GradientNormLabelLeakageAttack(client_model=c, server_model=s, dataset=Config.DATASET, target_class=0,
                                         learning_rate=S['leak_lr'])
    atk.server_model = adapter.wrap_server(atk.server_model)
    r = atk.run(btr, bte, epochs=S['leak_epochs'])
    return float(np.nanmax([r['q95_norm_leak_auc_cut'], r['q95_cosine_leak_auc_cut']]))


def run_similarity(ctx, adapter):
    c, s = build_split(ctx, Config.NUM_CLASSES)
    atk = SimilarityLabelInferenceAttack(client_model=c, server_model=s, dataset=Config.DATASET,
                                         num_classes=Config.NUM_CLASSES, distance='cosine', victim='gradient')
    atk.server_model = adapter.wrap_server(atk.server_model)
    return float(atk.run(ctx['train_loader'], epochs=ctx['S']['sim_epochs'])['cluster_accuracy'])


def new_backdoor(ctx, mode, model_tag):
    S = ctx['S']
    c, s = build_split(ctx, Config.NUM_CLASSES)
    kw = dict(client_model=c, server_model=s, base_dataset=ctx['train_ds'], dataset=Config.DATASET,
              num_classes=Config.NUM_CLASSES, mode=mode, target_label=S['bd_target'], poison_rate=S['bd_rate'],
              patch_size=S['bd_patch'], trigger_value=S['bd_value'], model_tag=model_tag)
    if mode == 'server':
        kw['surrogate_builder'] = lambda: build_client(ctx['in_ch'])
    atk = BackdoorPoisonAttack(**kw)
    atk._save_checkpoint = lambda *a, **k: None
    if mode == 'server':
        atk.pretrain_server_backdoor(ctx['train_loader'])
    return atk


def run_backdoor(ctx, adapter, mode):
    atk = new_backdoor(ctx, mode, f"def_{Config.MODEL_NAME.lower()}")
    atk.server_model = adapter.wrap_server(atk.server_model)
    atk.train(ctx['train_loader'], ctx['test_loader'], epochs=ctx['S']['bd_epochs'])
    s = atk.summarise()
    return s['asr'], s['cda']


class _TrainPath(nn.Module):

    def forward(self, x):
        return x.view_as(x)


def trains_through(adapter):
    return type(adapter).wrap_server is not DefenceAdapter.wrap_server


def train_hook(adapter):
    h = adapter.wrap_server(_TrainPath())
    return None if isinstance(h, _TrainPath) else h


def run_pcat(ctx, adapter):
    S = ctx['S']
    hook = train_hook(adapter)
    atk = PCATAttack(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                     defense_hook=hook, epochs=S['sl_epochs'] or Config.EPOCHS, vanilla_iters=S['pcat_vanilla'],
                     tag=adapter.tag())
    r = atk.run()
    return r['pcat_stolen_acc'], r['victim_acc'], f"independent {r['independent_acc']:.1f}% | {TRAIN_PATH_NOTE}"


def _use_defended_victim(atk, ctx, adapter):

    def get_victim():
        atk.client, atk.server = ctx['victim'][0], adapter.wrap_server(ctx['victim'][1])
        atk.victim_acc = evaluate_accuracy(atk.client, atk.server, env_loader(atk.raw['test_plain']), atk.device)
        print(f"  Victim (trained through {adapter.tag()}) test accuracy: {atk.victim_acc:.2f}%")
    atk.get_victim = get_victim


def run_property(ctx, adapter):
    S = ctx['S']
    rows = []
    through = trains_through(adapter) and ctx.get('victim') is not None
    for prop in PROPERTIES[Config.DATASET]:
        atk = MaoPropertyInference(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'], prop,
                                   n_aux=S['prop_aux'], n_eval=S['prop_eval'], attack_epochs=S['prop_epochs'],
                                   victim_epochs=S['sl_epochs'] or Config.EPOCHS, tag=adapter.tag())
        if through:
            _use_defended_victim(atk, ctx, adapter)
        atk.client_forward = (lambda a: (lambda x: adapter.view(a.client(x))))(atk)
        rows.append(atk.run())
    r = max(rows, key=lambda v: v['advantage_over_chance'])
    note = f"best property {r['property']}" + (f" | {TRAIN_PATH_NOTE}" if through else '')
    return r['pia_accuracy'], r['victim_test_acc'], note


class _DefendedMIA(ShokriMembershipInference):

    def train_target(self):
        c, s = super().train_target()
        self.target_server = s
        return c, s


def run_membership(ctx, adapter):
    S = ctx['S']
    box = {}

    def tf(client, server, loader, epochs, device, desc):
        srv = adapter.wrap_server(server) if desc == 'target' else server
        return train_split_model(client, srv, loader, None, epochs, device, scheduler_on='train_loss', desc=desc)

    def pf(client, server, x):
        if server is getattr(box.get('atk'), 'target_server', None):
            server = adapter.wrap_server(server)
        return torch.softmax(server(client(x)), dim=1)
    atk = _DefendedMIA(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                       target_size=S['mia_target'], num_shadows=S['mia_shadows'],
                       epochs=S['sl_epochs'] or Config.EPOCHS, train_fn=tf, predict_fn=pf,
                       tag=f"{adapter.tag()}_trainpath")
    box['atk'] = atk
    r = atk.run()
    return r['mia_auc'], r['target_train_acc'], f"attack acc {r['mia_accuracy']:.1f}% | {TRAIN_PATH_NOTE}"


def load_existing(path, adapter):
    if not os.path.exists(path):
        return [], set(), 0
    try:
        d = pd.read_csv(path, keep_default_na=False, na_values=[])
    except Exception:
        return [], set(), 0
    for col in ('cut_layer', 'metric_no_defense', 'metric_with_defense', 'floor', 'leakage_score',
                'accuracy_no_defense', 'accuracy_with_defense', 'delta_accuracy', 'psnr_with_defense',
                'runner_version'):
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors='coerce')
    kept, done, migrated = [], set(), 0
    for r in d.to_dict('records'):
        key = r.get('attack')
        if key not in ATTACK_INFO:
            continue
        version = _f(r.get('runner_version'))
        if version is not None and int(version) >= RUNNER_VERSION:
            if r.get('verdict') == NOT_APPLICABLE and 'run failed' in str(r.get('reason', '')):
                continue
            judged = r.get('verdict') not in (NOT_APPLICABLE, '', None) and not _missing(r.get('verdict'))
            if judged and key not in adapter.attacks:
                continue
            if judged and key in REDO_WITHOUT_NOTE and TRAIN_PATH_NOTE not in str(r.get('note', '')):
                continue
            if (judged and key in REDO_IF_TRAINS_THROUGH and trains_through(adapter)
                    and TRAIN_PATH_NOTE not in str(r.get('note', ''))):
                continue
            kept.append(r); done.add(key)
            continue
        ok = (key in KEEP_FROM_V1 and key in adapter.attacks
              and not (key in REDO_IF_TRAINS_THROUGH and trains_through(adapter)) and not adapter.is_detector and is_valid(key)
              and r.get('verdict') not in (NOT_APPLICABLE, '') and _f(r.get('metric_with_defense')) is not None)
        if not ok:
            continue
        row = make_row(key, r.get('defense') or adapter.tag(), r.get('defense_stage') or adapter.stage(),
                       r.get('metric_with_defense'), r.get('accuracy_with_defense'),
                       (str(r.get('note') or '') + ' | defended run carried over from runner v1 (same settings)').strip(' |'))
        kept.append(row); done.add(key); migrated += 1
    return kept, done, migrated


def run_defence(adapter, quick=False, out_name=None, resume=False):
    global QUICK_MODE
    QUICK_MODE = quick
    S = dict(SETTINGS_QUICK if quick else SETTINGS_FULL)
    if quick:
        Config.EPOCHS = 1
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    tag = adapter.tag()
    stage = adapter.stage()
    suffix = '_quick' if quick else ''
    out = out_name or (f"{Config.RESULTS_DIR}/{tag}_all_attacks_{Config.MODEL_NAME.lower()}"
                       f"_cut{Config.CUT_LAYER}_{Config.DATASET}{suffix}.csv")
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)

    rows, done, migrated = (load_existing(out, adapter) if resume else ([], set(), 0))
    plan = []
    for k in ATTACK_INFO:
        if k in done:
            continue
        if not is_valid(k):
            rows.append(na_row(k, tag, stage, 'attack does not succeed undefended in this config (attack phase)'))
        elif k not in adapter.attacks:
            rows.append(na_row(k, tag, stage, f"not technically workable: {adapter.not_workable}"))
        else:
            plan.append(k)

    print(f"\n{'#' * 78}\n#   {tag}  |  {Config.MODEL_NAME} | cut {Config.CUT_LAYER} | {Config.DATASET} | device {device}"
          f"\n#   undefended values: attack phase (util/undefended_baselines.csv), never re-run"
          + (f"\n#   kept from earlier runs: {', '.join(sorted(done))}" + (f" ({migrated} carried over from v1)" if migrated else '')
             if done else '')
          + f"\n#   to run (defended only): {', '.join(plan) if plan else '(nothing)'}\n{'#' * 78}", flush=True)
    save_results(rows, out)
    if not plan:
        print_table(rows, f"{tag} -- {Config.MODEL_NAME} | cut {Config.CUT_LAYER} | {Config.DATASET}")
        return rows

    dl = DatasetLoader(dataset_name=Config.DATASET)
    train_ds, test_ds = dl.train_loader.dataset, dl.test_loader.dataset
    in_ch = 1 if Config.DATASET == 'MNIST' else 3
    img = 28 if Config.DATASET == 'MNIST' else 32
    ctx = {'S': S, 'device': device, 'in_ch': in_ch, 'img': img, 'train_ds': train_ds, 'test_ds': test_ds,
           'train_loader': make_loader(train_ds, True), 'test_loader': make_loader(test_ds, False), 'raw': None,
           'tag': tag}
    probe = build_client(in_ch).to(device)
    with torch.no_grad():
        z = probe(next(iter(ctx['test_loader']))[0][:2].to(device))
    adapter.setup(n_features=z[0].numel(), shape=tuple(z.shape[1:]), device=device, in_ch=in_ch,
                  loader=ctx['train_loader'])

    dfd_client, dfd_acc = None, None
    if not adapter.is_detector and any(k in plan for k in ('whitebox', 'ae_decoder', 'fora', 'pcat', 'property',
                                                            'membership')):
        dfd_client = build_client(in_ch).to(device)
        dfd_server = build_server(in_ch, Config.NUM_CLASSES).to(device)
        dfd_acc = load_or_train_victim(dfd_client, dfd_server, ctx['train_loader'], ctx['test_loader'], device,
                                       S['sl_epochs'] or Config.EPOCHS, kind=tag, wrap=adapter.wrap_server)
        adapter.fit(dfd_client, ctx['train_loader'])
        ctx['victim'] = (dfd_client, dfd_server)
    if any(k in plan for k in ('pcat', 'property', 'membership')):
        ctx['raw'] = load_raw_datasets(Config.DATASET)

    for key in plan:
        print(f"\n{'-' * 78}\n  {tag} vs {key} -- {ATTACK_INFO[key][0]}\n{'-' * 78}", flush=True)
        try:
            custom = adapter.custom_attack(key, ctx)
            if custom is not None:
                row = custom
            elif key == 'whitebox':
                m, p = run_whitebox(ctx, adapter.client_for_defence(dfd_client), adapter.view, tag)
                row = make_row(key, tag, stage, m, dfd_acc, psnr=p)
            elif key == 'ae_decoder':
                m, p = run_ae(ctx, adapter.client_for_defence(dfd_client), adapter.view, tag)
                row = make_row(key, tag, stage, m, dfd_acc, psnr=p)
            elif key == 'fsha':
                m, p, note = run_fsha(ctx, adapter.view, tag)
                row = make_row(key, tag, stage, m, dfd_acc, note, psnr=p)
            elif key == 'fora':
                m, p, note = run_fora(ctx, adapter.client_for_defence(dfd_client), adapter.view, tag)
                row = make_row(key, tag, stage, m, dfd_acc, note, psnr=p)
            elif key == 'label_leakage':
                row = make_row(key, tag, stage, run_label_leakage(ctx, adapter), None)
            elif key == 'similarity_label':
                row = make_row(key, tag, stage, run_similarity(ctx, adapter), None)
            elif key in ('poison_client', 'poison_server'):
                asr, cda = run_backdoor(ctx, adapter, 'client' if key == 'poison_client' else 'server')
                row = make_row(key, tag, stage, asr, cda, f"{ctx['S']['bd_epochs']} epochs")
            elif key == 'pcat':
                m, a, note = run_pcat(ctx, adapter)
                row = make_row(key, tag, stage, m, a, note)
            elif key == 'property':
                m, a, note = run_property(ctx, adapter)
                row = make_row(key, tag, stage, m, a, note)
            else:
                m, a, note = run_membership(ctx, adapter)
                row = make_row(key, tag, stage, m, a, note)
        except Exception as exc:
            traceback.print_exc()
            row = na_row(key, tag, stage, f"run failed: {type(exc).__name__}: {exc}")
        print(f"  -> {row.get('verdict')}  {row.get('reason')}", flush=True)
        rows.append(row)
        save_results(rows, out)

    order = {a: i for i, a in enumerate(ATTACK_INFO)}
    rows.sort(key=lambda r: order.get(r['attack'], 99))
    save_results(rows, out)
    print_table(rows, f"{tag} -- {Config.MODEL_NAME} | cut {Config.CUT_LAYER} | {Config.DATASET}")
    print(f"\n  Saved -> {out}", flush=True)
    return rows


def cli(adapter_builder, description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--model', default=Config.MODEL_NAME, choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cut', type=int, default=Config.CUT_LAYER, choices=[1, 2, 3, 4])
    ap.add_argument('--dataset', default=Config.DATASET, choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if a.all:
        rows = []
        for ds in ('MNIST', 'CIFAR10'):
            for m in ('KAGN', 'PyramidCNN'):
                for c in (1, 2, 3, 4):
                    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, m, c
                    rows += run_defence(adapter_builder(), quick=a.quick, resume=a.resume)
        return rows
    Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET = a.model, a.cut, a.dataset
    return run_defence(adapter_builder(), quick=a.quick, resume=a.resume)