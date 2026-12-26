import os
import sys
import json
import time
import random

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
for _p in (ROOT, HERE, _engine_dir(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import Config
import defended_engine as E
import all_defences.triguard_frozen_adapter as FA
from util.split_env import load_raw_datasets

OUT_ROOT = os.path.join(Config.RESULTS_DIR, 'component_test_pcat_mia_backdoor')
SUCCESS, LENIENT, FAILED, NA = E.SUCCESS, E.LENIENT, E.FAILED, E.NOT_APPLICABLE
USABLE_DROP = 5.0
PARTIAL_L = 0.2

COLUMNS = ['dataset', 'model', 'cut_layer', 'attack', 'component', 'source', 'level', 'level_value', 'metric',
           'metric_no_defense', 'metric_without_component', 'metric_with_component', 'floor',
           'L_without_component', 'verdict_without_component', 'L_with_component', 'verdict_with_component',
           'L_reduction', 'responsibility', 'accuracy_no_defense', 'accuracy_without_component',
           'accuracy_with_component', 'accuracy_reference', 'accuracy_drop', 'usable', 'shared_layers',
           'private_layers', 'seconds', 'note', 'quick']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    return torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')


def settings(quick):
    E.QUICK_MODE = quick
    return dict(E.SETTINGS_QUICK if quick else E.SETTINGS_FULL)


def set_config(ds, model, cut):
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = ds, model, cut
    Config.NUM_CLASSES = 10


def make_ctx(S, need_raw=False):
    dev = device()
    dl = E.DatasetLoader(dataset_name=Config.DATASET)
    train_ds, test_ds = dl.train_loader.dataset, dl.test_loader.dataset
    in_ch = 1 if Config.DATASET == 'MNIST' else 3
    img = 28 if Config.DATASET == 'MNIST' else 32
    ctx = {'S': S, 'device': dev, 'in_ch': in_ch, 'img': img, 'train_ds': train_ds, 'test_ds': test_ds,
           'train_loader': E.make_loader(train_ds, True), 'test_loader': E.make_loader(test_ds, False), 'raw': None}
    probe = E.build_client(in_ch).to(dev)
    probe.eval()
    with torch.no_grad():
        z = probe(next(iter(ctx['test_loader']))[0][:2].to(dev))
    ctx['n_features'] = int(z[0].numel())
    ctx['z_shape'] = tuple(z.shape[1:])
    if need_raw:
        ctx['raw'] = load_raw_datasets(Config.DATASET)
    return ctx


def encoder_state(dev):
    path = FA.frozen_encoder_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"pretrained client not found: {path} (run run_triguard_freeze.py for this "
                                f"dataset, model and cut first)")
    return torch.load(path, map_location=dev)


def frozen_client(client, state):
    return FA.freeze_in_place(client, state)


class ZeroGrad:
    enabled = True

    @torch.no_grad()
    def __call__(self, grad):
        return torch.zeros_like(grad)


class SmashedFn(nn.Module):

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, z):
        if self.fn is None:
            return z
        y = self.fn(z)
        return z + (y - z).detach()


class SmashedThenServer(nn.Module):

    def __init__(self, server, fn):
        super().__init__()
        self.pre = SmashedFn(fn)
        self.server = server

    def forward(self, z):
        return self.server(self.pre(z))


def triguard_wrap(server, fn=None):
    from all_defences.triguard_defense import GradientNoiseServer
    return GradientNoiseServer(SmashedThenServer(server, fn), ZeroGrad())


def judge(attack, base, floor, value):
    fam = E.ATTACK_INFO[attack][1]
    return E.judge(fam, base, floor, value)


def responsibility(v_without, L_without, v_with, L_with):
    if v_with == NA or L_with is None:
        return 'not measurable'
    if v_without in (SUCCESS, LENIENT):
        return 'already defended without it'
    if v_with in (SUCCESS, LENIENT):
        return 'responsible'
    if L_without is not None and (L_without - L_with) >= PARTIAL_L:
        return 'partially responsible'
    return 'not responsible'


def fnum(v):
    return E._f(v)


class ResultFile:

    def __init__(self, folder, attack_group, quick):
        self.quick = quick
        self.dir = os.path.join(OUT_ROOT, folder)
        os.makedirs(self.dir, exist_ok=True)
        suffix = '_quick' if quick else ''
        self.path = os.path.join(self.dir, f"{attack_group}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_"
                                           f"{Config.DATASET}{suffix}.csv")
        self.rows = []
        if os.path.exists(self.path):
            try:
                self.rows = pd.read_csv(self.path, keep_default_na=False).to_dict('records')
            except Exception:
                self.rows = []

    def done(self, attack, component, level):
        return any(r['attack'] == attack and r['component'] == component and str(r['level']) == str(level)
                   for r in self.rows)

    def get(self, attack, component, level):
        for r in self.rows:
            if r['attack'] == attack and r['component'] == component and str(r['level']) == str(level):
                return r
        return None

    def put(self, row):
        self.rows = [r for r in self.rows if not (r['attack'] == row['attack'] and r['component'] == row['component']
                                                   and str(r['level']) == str(row['level']))]
        self.rows.append(row)
        self.save()

    def save(self):
        df = pd.DataFrame(self.rows)
        for c in COLUMNS:
            if c not in df.columns:
                df[c] = None
        extra = [c for c in df.columns if c not in COLUMNS]
        tmp = f"{self.path}.{os.getpid()}.tmp"
        df[COLUMNS + extra].to_csv(tmp, index=False)
        for _ in range(30):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(2)
        print(f"  [warn] could not write {self.path}; latest copy left at {tmp}", flush=True)


def build_row(attack, component, source, level, level_value, base, floor, without, with_, acc_no_def, acc_without,
              acc_with, acc_reference, note='', shared=None, private=None, seconds=None, quick=False):
    fam = E.ATTACK_INFO[attack][1]
    v_wo, _, L_wo = (judge(attack, base, floor, without) if without is not None else (NA, '', None))
    v_w, _, L_w = judge(attack, base, floor, with_)
    ref = fnum(acc_reference) if acc_reference is not None else None
    a_w = fnum(acc_with)
    drop = (ref - a_w) if (ref is not None and a_w is not None) else None
    return {'dataset': Config.DATASET, 'model': Config.MODEL_NAME, 'cut_layer': Config.CUT_LAYER, 'attack': attack,
            'component': component, 'source': source, 'level': level, 'level_value': level_value,
            'metric': E.METRIC_NAME[fam], 'metric_no_defense': fnum(base), 'metric_without_component': fnum(without),
            'metric_with_component': fnum(with_), 'floor': fnum(floor), 'L_without_component': L_wo,
            'verdict_without_component': v_wo, 'L_with_component': L_w, 'verdict_with_component': v_w,
            'L_reduction': (L_wo - L_w) if (L_wo is not None and L_w is not None) else None,
            'responsibility': responsibility(v_wo, L_wo, v_w, L_w), 'accuracy_no_defense': fnum(acc_no_def),
            'accuracy_without_component': fnum(acc_without), 'accuracy_with_component': a_w,
            'accuracy_reference': 'no defence' if acc_no_def is not None and fnum(acc_no_def) == ref else
            ('TriGuard frozen (no-defence accuracy not available)' if ref is not None else ''),
            'accuracy_drop': drop, 'usable': (None if drop is None else bool(drop <= USABLE_DROP)),
            'shared_layers': shared, 'private_layers': private, 'seconds': seconds, 'note': note, 'quick': quick}


def print_row(r):
    def s(x, f='.3f'):
        x = fnum(x)
        return '-' if x is None else f"{x:{f}}"
    print(f"  -> {r['attack']} | {r['component']} [{r['level']}] | no defence {s(r['metric_no_defense'])} | "
          f"without {s(r['metric_without_component'])} | with {s(r['metric_with_component'])} | "
          f"{r['verdict_with_component']} | {r['responsibility']} | acc {s(r['accuracy_with_component'], '.2f')} "
          f"(drop {s(r['accuracy_drop'], '.2f')}, usable {r['usable']})", flush=True)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None
