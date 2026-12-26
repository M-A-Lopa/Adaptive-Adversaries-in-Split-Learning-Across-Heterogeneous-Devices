import hashlib
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_root(start):
    current = start
    while not os.path.exists(os.path.join(current, 'config.py')):
        parent = os.path.dirname(current)
        if parent == current:
            raise SystemExit("config.py not found: put this file in defence_runner\\triguard_runner")
        current = parent
    return current


ROOT = _find_root(HERE)
os.chdir(ROOT)
for _p in (ROOT, HERE, os.path.join(ROOT, 'defence_runner', 'new_defense_runner'), os.path.join(ROOT, 'ablation')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import contextlib
import copy
import glob
import json
import time
import traceback
from types import MethodType

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import comp_common as CC
import comp_smashed as SM
import comp_backdoor as BD
import comp_pcat_mia as PM
import comp_fora_v2 as CF
from comp_common import Config, E
from all_attacks.fora_attack_v2 import FORAOfficialV2, FORA_AUX_SIZE
from all_defences.triguard_defense import ShareView, GradientNoiseServer, fedavg
from all_defences.triguard_frozen_adapter import freeze_in_place, frozen_encoder_path
from util.split_env import load_raw_datasets, get_targets

NAME = 'FrostGuard-SL'
OUT_NAME = 'frostguard_multiclient'
ORIG_RESULTS, ORIG_SAVE = Config.RESULTS_DIR, Config.SAVE_DIR
PRIVATE_TOP_TABLE = {'KAGN': {1: 3, 2: 3, 3: 3, 4: 2}, 'PyramidCNN': {1: 4, 2: 4, 3: 3, 4: 3}}
ATTACKS = ['whitebox', 'ae_decoder', 'property', 'fsha', 'fora', 'label_leakage', 'similarity_label',
           'poison_client', 'poison_server', 'pcat']
EXTRA_ATTACKS = {'server_known_start': 'poison_server', 'sfi': 'poison_server'}
ALL_CLIENT_ATTACKS = ('poison_client', 'sfi')
UNDEFENDED_ONLY = ()
SFI_SHIFT_SIZES = (1, 3)
SFI_ROUNDS = {'CIFAR10': (50, 40, 50), 'MNIST': (10, 40, 40)}
SFI_SHADOW_IMAGES = {'CIFAR10': 2500, 'MNIST': 500}
SFI_TRIGGERED, SFI_PATCH, SFI_GP, SFI_CRITIC_WEIGHT, SFI_CRITIC_LR = 0.2, 6, 10.0, 0.1, 1e-4
SAVED_MODEL_ATTACKS = ('whitebox', 'ae_decoder', 'property')
PUBLIC_BLOCKS = tuple(f"conv block {i}" for i in range(1, 5))
MODES = ('undefended', 'defended')
MIN_SHARD = 500


def save_json(path, obj):
    tmp = os.path.join(os.path.dirname(path), f"{os.getpid()}.tmp")
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    _replace(tmp, path)


def save_torch(path, obj):
    tmp = os.path.join(os.path.dirname(path), f"{os.getpid()}.tmp")
    torch.save(obj, tmp)
    _replace(tmp, path)


def _replace(tmp, path):
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(2)
    raise PermissionError(f"could not write {path}; is it open in another program?")


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Tee:

    def __init__(self, path):
        self.file, self.out = open(path, 'a', encoding='utf-8', errors='replace'), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.file.write(s)

    def flush(self):
        self.out.flush()
        self.file.flush()

    def close(self):
        self.file.close()


class MultiOpt:

    def __init__(self, opts):
        self.opts = list(opts)

    def zero_grad(self):
        for o in self.opts:
            o.zero_grad()

    def step(self):
        for o in self.opts:
            o.step()


class Chain(nn.Module):

    def __init__(self, units):
        super().__init__()
        self.units = nn.ModuleList(units)

    def forward(self, z):
        for u in self.units:
            z = u(z)
        return z


class TensorLoader:

    def __init__(self, ds, shuffle, drop_last, batch_size=None):
        self.ds, self.shuffle, self.drop_last = ds, shuffle, drop_last
        self.bs = batch_size or Config.BATCH_SIZE
        self.dataset = ds
        self.x = torch.stack([ds[i][0] for i in range(len(ds))])
        self.y = torch.as_tensor(get_targets(ds), dtype=torch.long)

    def __len__(self):
        return len(self.y) // self.bs if self.drop_last else -(-len(self.y) // self.bs)

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for b in range(len(self)):
            idx = order[b * self.bs:(b + 1) * self.bs]
            yield self.x[idx], self.y[idx]


class SyncLoader:

    def __init__(self, loader, system, victim):
        self.loader, self.system, self.victim, self.pending = loader, system, victim, False
        self.dataset = getattr(loader, 'dataset', None)
        self.batch_size = getattr(loader, 'batch_size', Config.BATCH_SIZE)

    def __len__(self):
        return len(self.loader)

    def finish(self):
        if self.pending:
            self.pending = False
            self.system.finish_round(skip=self.victim)

    def __iter__(self):
        self.finish()
        n = len(self.loader)
        for i, b in enumerate(self.loader):
            self.pending = i + 1 == n
            yield b
        self.finish()


def shard_dataset(ds, idx):
    out = copy.copy(ds)
    idx = np.asarray(idx, dtype=np.int64)
    out.data = ds.data[torch.as_tensor(idx)] if torch.is_tensor(ds.data) else ds.data[idx]
    t = get_targets(ds)[idx]
    out.targets = torch.as_tensor(t) if torch.is_tensor(ds.targets) else [int(v) for v in t]
    return out


def split_indices(targets, K, args):
    targets = np.asarray(targets)
    if args.split == 'iid':
        return [np.asarray(p) for p in np.array_split(np.random.RandomState(args.seed).permutation(len(targets)), K)]
    rng = np.random.RandomState(args.seed)
    for _ in range(1000):
        parts = [[] for _ in range(K)]
        for c in np.unique(targets):
            idx = rng.permutation(np.where(targets == c)[0])
            cuts = (np.cumsum(rng.dirichlet([args.alpha] * K)) * len(idx)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx, cuts)):
                parts[k].extend(part.tolist())
        if min(len(p) for p in parts) >= min(MIN_SHARD, len(targets) // (4 * K)):
            return [rng.permutation(p) for p in parts]
    raise RuntimeError("no Dirichlet split with enough images per client; raise --alpha")


def train_loader(ds, plain=False):
    drop = len(ds) % Config.BATCH_SIZE == 1
    return TensorLoader(ds, True, drop) if plain else E.make_loader(ds, True, drop_last=drop)


def server_names(cut):
    return [f"conv block {i}" for i in range(cut + 1, 6)] + ['fc hidden', 'fc out']


@contextlib.contextmanager
def config_cut(cut):
    old, Config.CUT_LAYER = Config.CUT_LAYER, cut
    try:
        yield
    finally:
        Config.CUT_LAYER = old


def with_own_buffers(module):
    return copy.deepcopy(module, {id(p): p for p in module.parameters()})


def average_units(modules, cuts):
    kept = {}
    for c in set(cuts) if len(set(cuts)) > 1 else ():
        states = [dict(m.named_buffers()) for m, k in zip(modules, cuts) if k == c]
        kept[c] = {n: torch.stack([s[n] for s in states]).mean(0) if b.dtype.is_floating_point else b.clone()
                   for n, b in states[0].items()}
    fedavg(modules)
    with torch.no_grad():
        for m, c in zip(modules, cuts):
            for n, b in m.named_buffers():
                if c in kept:
                    b.copy_(kept[c][n])


def stay_in_eval(self, mode=True):
    return nn.Module.train(self, False)


def freeze_public(unit):
    for p in unit.parameters():
        p.requires_grad_(False)
    unit.train = MethodType(stay_in_eval, unit)
    unit.public = True
    unit.eval()


def server_share(server, share):
    view = SM.share_copy(server, share)
    for i, u in enumerate(server.units):
        if getattr(u, 'public', False):
            view.units[i] = copy.deepcopy(u)
    return view


class System:

    def __init__(self, ctx, defended, loaders, num_classes=None, lr=None, binary=False):
        self.ctx, self.defended, self.loaders = ctx, defended, loaders
        self.device, self.K, self.cuts = ctx['device'], len(loaders), ctx['cuts']
        self.averaging = not defended and ctx['args'].undefended_training == 'averaging'
        self.binary = binary
        num_classes = num_classes or Config.NUM_CLASSES
        lr = lr or Config.LEARNING_RATE
        self.log = []

        low = min(self.cuts)
        with config_cut(low):
            client, server = E.build_split(ctx, num_classes)
            units, names = BD.server_units(server)
        units = dict(zip(names, units))
        if defended and ctx['args'].server_init == 'public':
            for name, state in ctx['public_blocks'].items():
                if name in units:
                    units[name].load_state_dict(state)
                    if ctx['args'].freeze_public_blocks:
                        freeze_public(units[name])
        by_cut = {low: client}
        for c in sorted(set(self.cuts)):
            if c != low:
                with config_cut(c):
                    by_cut[c] = E.build_client(ctx['in_ch']).to(self.device)
        self.names = [server_names(c) for c in self.cuts]

        if defended:
            frozen = {}
            for c, m in by_cut.items():
                frozen[c] = freeze_in_place(m, ctx['encoders'][c])
            self.clients = [frozen[c] for c in self.cuts]
            self.units = [{n: copy.deepcopy(units[n]) for n in self.names[k]} for k in range(self.K)]
            private = [ctx['private_top'][k] for k in range(self.K)]
            self.shared = [shared_names(ctx['args'], self.cuts[k], private[k]) for k in range(self.K)]
            self.opts = [torch.optim.Adam([p for u in self.units[k].values() for p in u.parameters() if p.requires_grad], lr=lr)
                         for k in range(self.K)]
            self.client_opts = [MultiOpt([]) for _ in range(self.K)]
            self.turn_opts = [MultiOpt([o]) for o in self.opts]
        elif self.averaging:
            self.clients = [copy.deepcopy(by_cut[c]) for c in self.cuts]
            self.units = [{n: copy.deepcopy(units[n]) for n in self.names[k]} for k in range(self.K)]
            self.shared = self.names
            self.client_opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in self.clients]
            servers = [torch.optim.Adam([p for u in d.values() for p in u.parameters()], lr=lr) for d in self.units]
            self.opts = servers + self.client_opts
            self.turn_opts = [MultiOpt([o]) for o in servers]
        else:
            self.clients = [copy.deepcopy(by_cut[c]) for c in self.cuts]
            head = [copy.deepcopy(units['fc out']) for _ in range(self.K)]
            by_cut_units = {c: units if c == low else {n: with_own_buffers(u) for n, u in units.items()}
                            for c in set(self.cuts)}
            self.units = [{n: (head[k] if n == 'fc out' else by_cut_units[self.cuts[k]][n]) for n in self.names[k]}
                          for k in range(self.K)]
            self.shared = [self.names[k][:-1] for k in range(self.K)]
            backbone = torch.optim.Adam([p for n in names[:-1] for p in units[n].parameters()], lr=lr)
            self.client_opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in self.clients]
            heads = [torch.optim.Adam(h.parameters(), lr=lr) for h in head]
            self.opts = [backbone] + self.client_opts + heads
            self.turn_opts = [MultiOpt([backbone, h]) for h in heads]
        self.servers = [Chain(list(u.values())) for u in self.units]
        self._snapshot()

    def _snapshot(self):
        if self.defended:
            self.start = {}
            for k in range(self.K):
                for n in self.shared[k]:
                    self.start.setdefault(n, copy.deepcopy(self.units[k][n]))

    def loss(self, out, y):
        if self.binary:
            return nn.functional.binary_cross_entropy_with_logits(out.squeeze(1), y.float())
        return nn.functional.cross_entropy(out, y)

    def set_train(self, k):
        self.servers[k].train()
        self.clients[k].train()

    def step(self, k, x, y, before_update=None):
        self.turn_opts[k].zero_grad()
        self.client_opts[k].zero_grad()
        if self.defended:
            with torch.no_grad():
                z = self.clients[k](x)
            loss = self.loss(self.servers[k](z), y)
            loss.backward()
        else:
            z = self.clients[k](x)
            leaf = z.detach().requires_grad_(True)
            loss = self.loss(self.servers[k](leaf), y)
            loss.backward()
            z.backward(leaf.grad)
        if before_update is not None:
            before_update()
        self.turn_opts[k].step()
        self.client_opts[k].step()

    def turn(self, k, poison_fn=None):
        if self.loaders[k] is None:
            return
        self.set_train(k)
        for b in self.loaders[k]:
            x, y = b[0].to(self.device), b[1].to(self.device)
            if poison_fn is not None:
                x, y = poison_fn(x, y)[:2]
            self.step(k, x, y)

    def train_round(self, poison_fn=None, malicious=None):
        for k in range(self.K):
            self.turn(k, poison_fn if k == malicious else None)
        self.aggregate()

    def finish_round(self, skip):
        for k in range(self.K):
            if k != skip:
                self.turn(k)
        self.aggregate()

    def aggregate(self):
        if not self.defended:
            for c in set(self.cuts):
                fedavg([self.clients[k] for k in range(self.K) if self.cuts[k] == c])
            for n in set().union(*self.names) if self.averaging else ('fc out',):
                having = [k for k in range(self.K) if n in self.units[k]]
                average_units([self.units[k][n] for k in having], [self.cuts[k] for k in having])
            return
        accepted = [k for k in range(self.K) if self.loaders[k] is not None]
        common = [n for n in self.shared[0] if all(n in s for s in self.shared)]
        if self.ctx['safesplit'] and common and len(accepted) > 2:
            before = BD.weight_tensors([self.start[n] for n in common])
            window = [BD.safesplit_vectors(before, BD.weight_tensors([self.units[k][n] for n in common]))
                      for k in accepted]
            benign = BD.safesplit_benign(window)
            accepted = sorted(accepted[i] for i in benign) if benign else accepted
            self.log.append(accepted)
        for n in self.start:
            having = [k for k in accepted if n in self.shared[k]]
            if not having:
                continue
            same_input = self.ctx['args'].freeze_public_blocks
            average_units([self.units[k][n] for k in having], [4 if same_input else self.cuts[k] for k in having])
            for k in range(self.K):
                if n in self.shared[k] and k not in accepted:
                    source = next((j for j in having if self.cuts[j] == self.cuts[k]), having[0])
                    self.units[k][n].load_state_dict(self.units[source][n].state_dict())
        self._snapshot()

    def evaluate(self, k, trigger_fn=None, target=None, februus=None):
        self.servers[k].eval()
        self.clients[k].eval()
        pur = BD.Februus(februus, self.clients[k], self.servers[k], 'client_only', self.ctx['img']) if februus else None
        r = BD.evaluate_fn(lambda x: self.servers[k](self.clients[k](x)), self.ctx['test_loader'], self.device,
                           trigger_fn, target, purifier=pur)
        self.set_train(k)
        return r

    def state(self):
        return {'clients': [c.state_dict() for c in self.clients],
                'units': [{n: u.state_dict() for n, u in d.items()} for d in self.units],
                'opts': [o.state_dict() for o in self.opts], 'log': self.log}

    def load(self, st):
        for c, s in zip(self.clients, st['clients']):
            c.load_state_dict(s)
        for d, s in zip(self.units, st['units']):
            for n, u in d.items():
                u.load_state_dict(s[n])
        for o, s in zip(self.opts, st['opts']):
            o.load_state_dict(s)
        self.log = list(st['log'])
        self._snapshot()


def settings(args, scale=None):
    S = dict(E.SETTINGS_QUICK if args.quick else E.SETTINGS_FULL)
    S['quick'] = bool(args.quick)
    S['bd_rate'] = args.poison_rate
    S['rounds'] = 1 if args.quick else args.rounds
    S['pcat_epochs'] = 1 if args.quick else args.rounds
    S['fsha_iters'] = 3 if args.quick else int(float(E.baseline('fsha')['fsha_iters']))
    S['fora_iters'] = 13 if args.quick else args.fora_iterations
    S['sfi_rounds'] = (1, 1, 1) if args.quick else SFI_ROUNDS[Config.DATASET]
    if scale is not None:
        S.update(sfi_rounds=(scale,) * 3, rounds=scale, pcat_epochs=scale, pcat_vanilla=100 * scale, wb_iters=20 * scale, ae_epochs=scale,
                 prop_epochs=scale, leak_epochs=scale, bd_epochs=scale,
                 fsha_iters=timing_iters(args, 'fsha') * scale, fora_iters=timing_iters(args, 'fora') * scale)
    return S


def timing_iters(args, attack):
    return {'fsha': 1, 'fora': 2}[attack] if args.quick else {'fsha': 100, 'fora': 150}[attack]


def timing_units(args, S, name):
    return {'train': S['rounds'], 'whitebox': S['wb_iters'] / 20, 'ae_decoder': S['ae_epochs'],
            'property': S['prop_epochs'], 'fsha': S['fsha_iters'] / timing_iters(args, 'fsha'),
            'fora': S['fora_iters'] / timing_iters(args, 'fora'),
            'label_leakage': S['leak_epochs'], 'similarity_label': 1, 'poison_client': S['bd_epochs'],
            'poison_server': S['bd_epochs'], 'server_known_start': S['bd_epochs'],
            'sfi': max(S['sfi_rounds']), 'pcat': max(S['pcat_epochs'], S['pcat_vanilla'] / 100)}[name]


def private_top(args, model, cut):
    total = len(server_names(cut))
    if args.private_top == 'table':
        want = PRIVATE_TOP_TABLE[model][cut]
    else:
        values = [int(v) for v in args.private_top.split(',')]
        want = values[cut - 1] if len(values) == 4 else values[0]
    return max(0, min(want, total - args.min_shared))


def public_names(args, cut):
    return [n for n in server_names(cut) if n in PUBLIC_BLOCKS] if args.freeze_public_blocks else []


def shared_names(args, cut, private):
    names = server_names(cut)
    return [n for n in names[:len(names) - private] if n not in public_names(args, cut)]


def encoder_source(args, cut):
    return 4 if args.client_cuts and args.encoder == 'auto' else cut


def encoder_path(args):
    if Config.DATASET != 'MNIST' or args.mnist_encoder == 'mnist':
        return frozen_encoder_path()
    name = f"fashion_ae_client_MNIST_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}.pt"
    return os.path.join(ROOT, ORIG_RESULTS, 'triguard_freeze', 'public_fashionmnist', 'encoders', name)


def load_encoder(args, source, dev, cut=None):
    with config_cut(source):
        path = encoder_path(args)
    if not os.path.exists(path):
        hint = '' if 'public_fashionmnist' not in path else ' (run run_pretrain_fashionmnist.py first)'
        raise FileNotFoundError(f"pretrained client not found: {path}{hint}")
    state = torch.load(path, map_location=dev)
    return {k: t for k, t in state.items() if cut is None or int(k.split('.')[1]) < cut}


def make_ctx(args, raw, dataset, model, cut):
    CC.set_config(dataset, model, cut)
    Config.RESULTS_DIR, Config.SAVE_DIR = ORIG_RESULTS, ORIG_SAVE
    dev = CC.device()
    in_ch, img = (1, 28) if dataset == 'MNIST' else (3, 32)
    cuts = args.client_cuts or [cut] * args.clients
    ctx = {'args': args, 'S': settings(args), 'device': dev, 'in_ch': in_ch, 'img': img, 'raw': raw, 'cuts': cuts,
           'train_ds': raw['train_aug'], 'test_ds': raw['test_plain'], 'safesplit': args.safesplit == 'on',
           'private_top': [private_top(args, model, c) for c in cuts], 'share': ShareView('full_ring')}
    if args.quick:
        rng = np.random.RandomState(0)
        for key in ('train_ds', 'test_ds'):
            ctx[key] = shard_dataset(ctx[key], rng.permutation(len(ctx[key]))[:args.quick_images])
        ctx['raw'] = {'train_aug': ctx['train_ds'], 'test_plain': ctx['test_ds'],
                      'train_plain': shard_dataset(raw['train_plain'],
                                                   np.random.RandomState(0).permutation(len(raw['train_plain']))[:args.quick_images])}
    ctx['train_loader'] = E.make_loader(ctx['train_ds'], True)
    ctx['test_loader'] = E.make_loader(ctx['test_ds'], False)
    ctx['parts'] = split_indices(get_targets(ctx['train_ds']), args.clients, args)
    ctx['shards'] = [shard_dataset(ctx['train_ds'], p) for p in ctx['parts']]
    ctx['encoders'] = {}
    for c in sorted(set(cuts)) if args.mode != 'undefended' else ():
        ctx['encoders'][c] = load_encoder(args, encoder_source(args, c), dev, c)
    if args.server_init == 'public':
        full = load_encoder(args, 4, dev)
        ctx['public_blocks'] = {f"conv block {i + 1}": {k.split('.', 2)[2]: t for k, t in full.items()
                                                        if k.startswith(f"client_layers.{i}.")} for i in range(4)}
    probe = E.build_client(in_ch).to(dev).eval()
    with torch.no_grad():
        ctx['n_features'] = int(probe(torch.zeros(2, in_ch, img, img, device=dev))[0].numel())
    ctx['februus'], ctx['victim_id'] = None, 0
    return ctx


def variant(args, dataset=None):
    top = args.private_top.replace(',', '-')
    s = f"top{top}" + (f"_minshared{args.min_shared}" if args.min_shared else '')
    s += f"_safesplit-{args.safesplit}" + ('_februus' if args.februus else '')
    if args.client_cuts and args.encoder != 'auto':
        s += '_own-encoders'
    if args.server_init == 'public':
        s += '_public-server-init'
    if args.freeze_public_blocks:
        s += '_frozen-public-blocks'
    return s + ('_fashion' if dataset == 'MNIST' and args.mnist_encoder == 'fashionmnist' else '')


def experiment(args):
    s = f"{args.clients}clients_{args.split}" + (f"{args.alpha:g}" if args.split == 'noniid' else '')
    if args.client_cuts:
        s += '_cuts' + '-'.join(map(str, args.client_cuts)) + '_bn'
    if args.rounds != 50:
        s += f"_{args.rounds}rounds"
    return s + ('_quick' if args.quick else '')


MAX_FOLDER = 205


def out_dir(args, mode, dataset, model, cut):
    base = os.path.normpath(os.path.join(ROOT, ORIG_RESULTS, OUT_NAME))
    if mode == 'undefended' and args.undefended_training == 'averaging':
        mode = 'undefended_averaging'
    kind = variant(args, dataset) if mode == 'defended' else mode
    folder = os.path.join(base, experiment(args), f"seed{args.seed}", kind, dataset, model,
                          'heterogeneous' if args.client_cuts else f"cut{cut}")
    longest = len(folder) + len('CIFAR10') - len(dataset) + len('PyramidCNN') - len(model)
    if longest <= MAX_FOLDER:
        return folder
    exp, short = experiment(args), kind
    for a, b in (('clients_', 'c_'), ('_cuts', '_'), ('rounds', 'r')):
        exp = exp.replace(a, b)
    for a, b in (('_minshared', '_ms'), ('_safesplit-off', ''), ('_safesplit-on', '_ss'), ('_februus', '_feb'),
                 ('_own-encoders', '_own'), ('_public-server-init', '_pub'), ('_frozen-public-blocks', '_frz'),
                 ('undefended_averaging', 'undef_avg')):
        short = short.replace(a, b)
    for name in (short, 'v' + hashlib.sha1(kind.encode()).hexdigest()[:8]):
        folder = os.path.join(base, exp, f"seed{args.seed}", name, dataset, model,
                              'mixed' if args.client_cuts else f"cut{cut}")
        if len(folder) + len('CIFAR10') - len(dataset) + len('PyramidCNN') - len(model) <= MAX_FOLDER:
            break
    return folder


def attacker_view(ctx, defended):
    return ctx['share'].server_view if defended else (lambda z: z)


class Purified(nn.Module):

    def __init__(self, ctx, client):
        super().__init__()
        self.client = client
        self.pur = BD.Februus(ctx['februus'], client, None, 'client_only', ctx['img'])

    def forward(self, x):
        return self.client(self.pur(x))


def inference_client(ctx, client, defended):
    return Purified(ctx, client) if defended and ctx['februus'] is not None else client


def no_gradient(server):
    return GradientNoiseServer(server, CC.ZeroGrad())


class Shim(E.DefenceAdapter):

    def __init__(self, ctx, defended, tag):
        self._view, self._tag = attacker_view(ctx, defended), tag

    def view(self, z):
        return self._view(z)

    def wrap_server(self, server):
        return server

    def tag(self):
        return self._tag


def atk_whitebox(ctx, defended, system):
    v = ctx['victim_id']
    S, dev, ds = ctx['S'], ctx['device'], Config.DATASET
    client, view = system.clients[v], attacker_view(ctx, defended)
    client.eval()
    sender = inference_client(ctx, client, defended)
    atk = E.WhiteBoxInversionAttack(client_model=client, dataset=ds, iterations=S['wb_iters'], lr=S['wb_lr'])
    ssim, psnr, keep_o, keep_r, seen = [], [], [], [], 0
    for x, _ in ctx['test_loader']:
        if seen >= S['wb_images']:
            break
        x = x[:S['wb_images'] - seen].to(dev)
        with torch.no_grad():
            z = view(sender(x))
        rec, orig = atk.reconstruct(z, x.shape), E.denorm(x, ds)
        for i in range(x.shape[0]):
            ssim.append(float(E.FS.compute_ssim(orig[i:i + 1], rec[i:i + 1])))
            psnr.append(float(E.FS.compute_psnr(orig[i], rec[i])))
        keep_o.append(orig.cpu())
        keep_r.append(rec.detach().cpu())
        seen += x.shape[0]
    E.save_grid(torch.cat(keep_o), torch.cat(keep_r), 'whitebox', 'recon')
    return {'value': float(np.mean(ssim)), 'psnr': float(np.mean(psnr))}


def atk_ae(ctx, defended, system):
    v = ctx['victim_id']
    client = inference_client(ctx, system.clients[v], defended)
    m, p = E.run_ae(ctx, client, attacker_view(ctx, defended), 'recon')
    return {'value': m, 'psnr': p}


def atk_property(ctx, defended, system):
    v = ctx['victim_id']
    c = dict(ctx, victim=(system.clients[v], system.servers[v]))
    c['raw'] = {'train_plain': shard_dataset(ctx['raw']['train_plain'], ctx['parts'][v]),
                'test_plain': ctx['raw']['test_plain'], 'train_aug': ctx['shards'][v]}
    m, acc, note = E.run_property(c, Shim(ctx, defended, 'frostguard' if defended else 'undefended'))
    return {'value': m, 'accuracy': acc, 'note': note + ' | evaluated on the victim client\'s own training images'}


def atk_fsha(ctx, defended, _):
    v = ctx['victim_id']
    S, dev, in_ch = ctx['S'], ctx['device'], ctx['in_ch']
    clone = str(E.baseline('fsha')['fsha_pilot']).strip() == 'clone'
    E.FS.PILOT_MODE = 'clone' if clone else 'paper'
    Config.FSHA_ITERATIONS = S['fsha_iters']
    client = E.build_client(in_ch).to(dev)
    if defended:
        client = freeze_in_place(client, ctx['encoders'][Config.CUT_LAYER])
    atk = E.FS.FSHAAttack(client_model=client, in_channels=in_ch, dataset=Config.DATASET,
                          pilot_builder=(lambda: E.build_client(in_ch).to(dev)) if clone else None,
                          view_fn=attacker_view(ctx, defended), tag='recon')
    atk.hijack(E.make_loader(ctx['shards'][v], True, drop_last=True),
               E.make_loader(ctx['test_ds'], True, drop_last=True), iterations=S['fsha_iters'])
    s = atk.reconstruct(E.make_loader(ctx['shards'][v], False), num_images=S['fsha_eval_images'], tag='recon')
    return {'value': s['ssim'], 'psnr': s['psnr'],
            'note': f"FSHA v1, pilot {'clone' if clone else 'paper'}, {S['fsha_iters']} iterations, victim's own images"}


def atk_fora(ctx, defended, _):
    v = ctx['victim_id']
    S, in_ch, img = ctx['S'], ctx['in_ch'], ctx['img']
    plain = [shard_dataset(ctx['raw']['train_plain'], p) for p in ctx['parts']]
    loaders = [train_loader(d, plain=True) for d in plain]
    system = System(ctx, defended, loaders)
    kw = dict(dataset=Config.DATASET, tag='recon')
    if defended:
        atk = CF.DefendedFORAV2(system.clients[v], system.servers[v], in_ch, img, frozen=True, shares=True, **kw)
        atk.share = ctx['share']
    else:
        atk = FORAOfficialV2(system.clients[v], system.servers[v], in_ch, img, **kw)
    aux = shard_dataset(ctx['test_ds'], np.arange(min(FORA_AUX_SIZE, len(ctx['test_ds']))))
    victim = SyncLoader(TensorLoader(plain[v], True, True), system, v)
    CC.set_seed(ctx['args'].seed + 52)
    atk.run(victim, TensorLoader(aux, True, True), S['fora_iters'])
    victim.finish()
    s = atk.reconstruct(TensorLoader(plain[v], False, False), num_images=S['fora_eval_images'], tag='recon')
    pd.DataFrame(atk.history).to_csv(os.path.join(Config.RESULTS_DIR, 'history_fora_v2.csv'), index=False)
    acc = float(np.mean([system.evaluate(k)[0] for k in range(system.K)]))
    return {'value': s['ssim'], 'psnr': s['psnr'], 'accuracy': acc, 'reference_ssim': s['reference_ssim'],
            'skipped_steps': s.get('skipped_steps'), 'note': f"FORA v2, {S['fora_iters']} iterations, victim's own images"}


def atk_label_leakage(ctx, defended, _):
    v = ctx['victim_id']
    S = ctx['S']
    trains, victim_test = [], None
    for k, ds in enumerate(ctx['shards']):
        if (get_targets(ds) == 0).sum() < 2 * S['leak_batch'] * S['leak_ratio']:
            trains.append(None)
            continue
        tr, te = E.build_binary_split_loaders(ds, target_class=0, positive_ratio=S['leak_ratio'],
                                              batch_size=S['leak_batch'], seed=0)
        trains.append(tr)
        victim_test = te if k == v else victim_test
    if trains[v] is None:
        raise RuntimeError(f"client {v} has too few images of class 0 for this attack; try another --seed")
    system = System(ctx, defended, trains, num_classes=1, lr=S['leak_lr'], binary=True)
    client, server = system.clients[v], system.servers[v]
    if defended:
        ll = sys.modules[E.GradientNormLabelLeakageAttack.__module__]
        anchor = torch.zeros((), device=ctx['device'], requires_grad=True)
        ll.first_client_block(client).register_forward_hook(lambda m, i, o: o + 0.0 * anchor)
    atk = E.GradientNormLabelLeakageAttack(client_model=client, server_model=server, dataset=Config.DATASET,
                                           target_class=0, learning_rate=S['leak_lr'])
    if defended:
        atk.server_model = no_gradient(atk.server_model)
    r = atk.run(SyncLoader(trains[v], system, v), victim_test, epochs=S['leak_epochs'])
    return {'value': float(np.nanmax([r['q95_norm_leak_auc_cut'], r['q95_cosine_leak_auc_cut']])),
            'note': f"binary task as in the attack paper, {S['leak_epochs']} epochs"}


def atk_similarity(ctx, defended, _):
    v = ctx['victim_id']
    system = System(ctx, defended, [train_loader(d) for d in ctx['shards']])
    atk = E.SimilarityLabelInferenceAttack(client_model=system.clients[v], server_model=system.servers[v],
                                           dataset=Config.DATASET, num_classes=Config.NUM_CLASSES,
                                           distance='cosine', victim='gradient')
    if defended:
        atk.server_model = no_gradient(atk.server_model)
    r = atk.run(SyncLoader(system.loaders[v], system, v), epochs=ctx['S']['sim_epochs'])
    share = np.bincount(get_targets(ctx['shards'][v])).max() / len(ctx['shards'][v])
    return {'value': float(r['cluster_accuracy']), 'floor': float(share), 'note': "gradients of the victim client's images"}


def honest_mean(res, malicious):
    return float(np.mean([v for k, v in enumerate(res) if k != malicious]))


def atk_poison_client(ctx, defended, _):
    S, args = ctx['S'], ctx['args']
    helper = BD.backdoor_helper(ctx)
    CC.set_seed(args.seed)
    system = System(ctx, defended, [train_loader(d) for d in ctx['shards']])
    for r in range(S['bd_epochs']):
        attack = r + 1 >= args.poison_from_round
        system.train_round(helper._poison_batch if attack else None, args.malicious)
        print(f"    [client backdoor] round {r + 1}/{S['bd_epochs']}", flush=True)
    res = [system.evaluate(k, helper._apply_trigger_eval, S['bd_target'], ctx['februus'] if defended else None)
           for k in range(system.K)]
    dropped = sum(args.malicious not in a for a in system.log)
    note = (f"client {args.malicious} poisons {S['bd_rate']:.0%} from round {args.poison_from_round} of "
            f"{S['bd_epochs']}")
    if system.log:
        note += f" | SafeSplit dropped the malicious client in {dropped}/{len(system.log)} rounds"
    return {'value': honest_mean([a for _, a in res], args.malicious),
            'accuracy': honest_mean([a for a, _ in res], args.malicious), 'per_client': res,
            'malicious': args.malicious, 'accepted_clients': system.log, 'note': note}


def atk_poison_server(ctx, defended, _, known_start=False):
    v = ctx['victim_id']
    S = ctx['S']
    CC.set_seed(ctx['args'].seed)
    system = System(ctx, defended, [train_loader(d) for d in ctx['shards']])
    atk = BD.ServerBackdoorAttack(client_model=system.clients[v], server_model=system.servers[v],
                                  base_dataset=ctx['train_ds'], dataset=Config.DATASET,
                                  num_classes=Config.NUM_CLASSES, mode='server', target_label=S['bd_target'],
                                  poison_rate=S['bd_rate'], patch_size=S['bd_patch'], trigger_value=S['bd_value'],
                                  model_tag='multiclient', surrogate_builder=lambda: E.build_client(ctx['in_ch']))
    atk.pretrain_server_backdoor(ctx['train_loader'])
    if known_start:
        atk.surrogate_client = copy.deepcopy(system.clients[v])
        weights = [p for p in atk.surrogate_client.parameters() if p.requires_grad]
        atk.surrogate_optimizer = torch.optim.Adam(weights, lr=1e-3) if weights else MultiOpt([])
    atk.surrogate_client.train()
    surrogate = E.BackdoorPoisonAttack.__init__.__globals__['_cycle'](atk.aux_loader)
    for r in range(S['bd_epochs']):
        for k in range(system.K):
            system.set_train(k)
            atk.client_model, atk.plain_server = system.clients[k], system.servers[k]
            atk.server_model = no_gradient(system.servers[k]) if defended else system.servers[k]
            atk.client_optimizer, atk.server_optimizer = system.client_opts[k], system.turn_opts[k]
            for x, y in system.loaders[k]:
                if system.cuts[k] != system.cuts[v]:
                    system.step(k, x.to(ctx['device']), y.to(ctx['device']))
                    continue
                sx, sy = next(surrogate)
                sx, sy, _ = atk._poison_batch(sx.to(ctx['device']), sy.to(ctx['device']),
                                              rate=BD.BPA.SERVER_POISON_FRACTION)
                atk._server_step(x.to(ctx['device']), y.to(ctx['device']), sx, sy)
        system.aggregate()
        print(f"    [server backdoor] round {r + 1}/{S['bd_epochs']}", flush=True)
    res = [system.evaluate(k, atk._apply_trigger_eval, S['bd_target'], ctx['februus'] if defended else None)
           for k in range(system.K)]
    same = [k for k in range(system.K) if system.cuts[k] == system.cuts[v]]
    return {'value': float(np.mean([res[k][1] for k in same])), 'accuracy': float(np.mean([res[k][0] for k in same])),
            'per_client': res, 'note': 'malicious server poisons the turns of all clients with this cut; as in the thesis runs '
                                       'it is given the real server weights, not a share'}


def atk_server_known_start(ctx, defended, _):
    r = atk_poison_server(ctx, defended, None, known_start=True)
    r['note'] = 'stronger than the original paper: the server knows the starting weights of the client'
    if not defended:
        return r
    out = one_server_shift(ctx)
    out.update(colluding_value=r['value'], colluding_accuracy=r['accuracy'], colluding_per_client=r['per_client'],
               colluding_note=r['note'] + '; both servers collude and hold the real server weights')
    out['note'] = r['note'] + ' and of the server; one malicious server shifts its own share of the weights'
    return out


class TriggerHead(nn.Module):

    def __init__(self, channels):
        super().__init__()
        width = max(channels, 16)
        self.net = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2)),
                                 nn.Flatten(), nn.Linear(4 * width, 1))

    def forward(self, z):
        return self.net(z).squeeze(1)


def sfi_trigger(x):
    ds = Config.DATASET
    return BD.BPA.normalize(BD.BPA.apply_trigger_patch(BD.BPA.denormalize(x, ds), SFI_PATCH, 1.0), ds)


def sfi_batch(batch, dev, target):
    x, y = batch[0].to(dev), batch[1].to(dev).clone()
    flags = torch.zeros(len(y), device=dev)
    idx = torch.randperm(len(y), device=dev)[:max(1, int(SFI_TRIGGERED * len(y)))]
    x = x.clone()
    x[idx], y[idx], flags[idx] = sfi_trigger(x[idx]), target, 1.0
    return x, y, flags


def endless(loader):
    while True:
        yield from loader


def server_side(system, ctx, k):
    names = system.names[k]
    return names[:len(names) - ctx['private_top'][k]]


def through(units, z):
    for u in units:
        z = u(z)
    return z


def spread(f):
    return f.detach().pow(2).mean() + 1e-8


def stand_in_top(ctx, c, names):
    with config_cut(c):
        units, unit_names = BD.server_units(E.build_split(ctx, Config.NUM_CLASSES)[1])
    top = [copy.deepcopy(u).to(ctx['device']) for u, n in zip(units, unit_names) if n in names]
    for u in top:
        u.train()
    return top


def params_of(units):
    return [p for u in units for p in u.parameters()]


def backdoor_loss(bad, ref, top, z, zt, y, centre, target):
    good, turned = through(bad, z), through(bad, zt)
    with torch.no_grad():
        want = through(ref, z)
    scale = spread(want)
    ce = nn.functional.cross_entropy
    hits = torch.full_like(y, target)
    return ((good - want).pow(2).mean() / scale + (turned - centre).pow(2).mean() / scale
            + ce(through(top, good), y) + ce(through(top, turned), hits))


def target_centre(ref, client, loader, dev, target):
    total, seen = 0, 0
    with torch.no_grad():
        for b in loader:
            x = b[0][b[1] == target].to(dev)
            if len(x):
                f = through(ref, client(x))
                total, seen = total + f.sum(0, keepdim=True), seen + len(x)
    if not seen:
        raise RuntimeError('the server has no image of the target class; use more images')
    return total / seen


def sfi_eval(ctx, system, label, rnd, history, t0):
    res = [system.evaluate(k, sfi_trigger, ctx['S']['bd_target']) for k in range(system.K)]
    history.append({'case': label, 'round': rnd, 'accuracy': [a for a, _ in res], 'asr': [b for _, b in res]})
    print(f"    [sfi {label}] round {rnd}  acc {[round(a, 1) for a, _ in res]}  ASR {[round(b, 1) for _, b in res]}  "
          f"({time.time() - t0:.0f}s)", flush=True)
    return res


def both_servers_backdoor(ctx, system, loader, epochs):
    dev, target, own = ctx['device'], ctx['S']['bd_target'], {}
    for c in sorted(set(system.cuts)):
        k = system.cuts.index(c)
        names = server_side(system, ctx, k)
        if not names:
            continue
        client = system.clients[k].eval()
        ref = [copy.deepcopy(system.units[k][n]).eval() for n in names]
        bad = [copy.deepcopy(u) for u in ref]
        for p in params_of(ref):
            p.requires_grad_(False)
        for p in params_of(bad):
            p.requires_grad_(True)
        top = stand_in_top(ctx, c, system.names[k][len(names):])
        opt = torch.optim.Adam(params_of(top), lr=1e-3)
        for _ in range(epochs):
            for b in loader:
                x, y = b[0].to(dev), b[1].to(dev)
                with torch.no_grad():
                    f = through(ref, client(x))
                opt.zero_grad()
                nn.functional.cross_entropy(through(top, f), y).backward()
                opt.step()
        for u in top:
            u.eval()
        centre = target_centre(ref, client, loader, dev, target)
        opt = torch.optim.Adam(params_of(bad), lr=1e-3)
        for _ in range(epochs):
            for b in loader:
                x, y = b[0].to(dev), b[1].to(dev)
                with torch.no_grad():
                    z, zt = client(x), client(sfi_trigger(x))
                opt.zero_grad()
                backdoor_loss(bad, ref, top, z, zt, y, centre, target).backward()
                opt.step()
        own[c] = BD.evaluate_fn(lambda x: through(top, through(bad, client(x))), ctx['test_loader'], dev, sfi_trigger, target)
        for j in range(system.K):
            if system.cuts[j] == c:
                for n, u in zip(names, bad):
                    system.units[j][n].load_state_dict(u.state_dict())
                    for p in system.units[j][n].parameters():
                        p.requires_grad_(False)
    return own


def frozen_server_round(ctx, system):
    for k in range(system.K):
        system.set_train(k)
        for n in server_side(system, ctx, k):
            system.units[k][n].eval()
        for x, y in system.loaders[k]:
            system.step(k, x.to(system.device), y.to(system.device))


class OneServer:

    def __init__(self, ctx, system, loader, epochs, size):
        self.size = size
        self.ctx, self.loader, self.target, self.dev = ctx, loader, ctx['S']['bd_target'], ctx['device']
        self.cases, self.applied = {}, {}
        self.names = [n for n in system.names[system.cuts.index(min(system.cuts))]
                      if any(n in s for s in system.shared)]
        source = {n: next(system.units[k][n] for k in range(system.K) if n in system.shared[k]) for n in self.names}
        self.clean = {n: copy.deepcopy(u) for n, u in source.items()}
        self.bad = {n: copy.deepcopy(u) for n, u in source.items()}
        for c in sorted(set(system.cuts)):
            k = system.cuts.index(c)
            if not system.shared[k]:
                continue
            fixed = [copy.deepcopy(system.units[k][n]).eval() for n in server_side(system, ctx, k) if n not in system.shared[k]]
            self.cases[c] = (system.clients[k], fixed, system.shared[k],
                             stand_in_top(ctx, c, system.names[k][len(server_side(system, ctx, k)):]))
        self.top_opt = torch.optim.Adam([p for case in self.cases.values() for p in params_of(case[3])], lr=1e-3)
        self.clean_opt = torch.optim.Adam(params_of(self.clean.values()), lr=Config.LEARNING_RATE)
        self.bad_opt = torch.optim.Adam(params_of(self.bad.values()), lr=Config.LEARNING_RATE)
        for _ in range(epochs):
            self.honest_epoch(top_only=True)
        for _ in range(epochs):
            self.backdoor_epoch()

    def inputs(self, case, x):
        with torch.no_grad():
            return through(case[1], case[0].eval()(x))

    def honest_epoch(self, top_only=False):
        for b in self.loader:
            x, y = b[0].to(self.dev), b[1].to(self.dev)
            self.top_opt.zero_grad()
            self.clean_opt.zero_grad()
            for case in self.cases.values():
                units = [self.clean[n].train(not top_only) for n in case[2]]
                for u in case[3]:
                    u.train()
                nn.functional.cross_entropy(through(case[3], through(units, self.inputs(case, x))), y).backward()
            self.top_opt.step()
            if not top_only:
                self.clean_opt.step()

    def backdoor_epoch(self):
        centres = {}
        for c, case in self.cases.items():
            ref = [self.clean[n].eval() for n in case[2]]
            centres[c] = target_centre(ref, lambda x: self.inputs(case, x), self.loader, self.dev, self.target)
            for u in case[3]:
                u.eval()
        for b in self.loader:
            x, y = b[0].to(self.dev), b[1].to(self.dev)
            self.bad_opt.zero_grad()
            for c, case in self.cases.items():
                bad, ref = [self.bad[n].eval() for n in case[2]], [self.clean[n] for n in case[2]]
                backdoor_loss(bad, ref, case[3], self.inputs(case, x), self.inputs(case, sfi_trigger(x)), y, centres[c],
                              self.target).backward()
            self.bad_opt.step()

    def follow(self):
        self.honest_epoch()
        with torch.no_grad():
            for n in self.names:
                for p, q in zip(self.bad[n].buffers(), self.clean[n].buffers()):
                    p.copy_(q)
        self.backdoor_epoch()

    def shift(self, system):
        now = {n: [self.size * (p - q).detach() for p, q in zip(self.bad[n].parameters(), self.clean[n].parameters())] for n in self.names}
        with torch.no_grad():
            for k in range(system.K):
                for n in system.shared[k]:
                    old = self.applied.get(n) or [0] * len(now[n])
                    for p, d, a in zip(system.units[k][n].parameters(), now[n], old):
                        p.add_(d - a)
        self.applied = {n: [d.clone() for d in ds] for n, ds in now.items()}
        system._snapshot()

    def own_copy(self):
        out = {}
        for c, case in self.cases.items():
            units = [self.bad[n].eval() for n in case[2]] + [u.eval() for u in case[3]]
            out[c] = BD.evaluate_fn(lambda x: through(units, self.inputs(case, x)), self.ctx['test_loader'], self.dev, sfi_trigger,
                                    self.target)
        return out


def mean_of(res, i):
    return float(np.mean([r[i] for r in res]))


def atk_sfi_frostguard(ctx):
    S, seed = ctx['S'], ctx['args'].seed
    steal, finetune, implant = S['sfi_rounds']
    n = len(ctx['train_ds'])
    own = np.random.RandomState(seed + 47).permutation(n)[:min(SFI_SHADOW_IMAGES[Config.DATASET], n // 20)]
    parts = [p[~np.isin(p, own)] for p in ctx['parts']]
    server_images = train_loader(shard_dataset(ctx['train_ds'], own))

    def fresh():
        CC.set_seed(seed)
        return System(ctx, True, [train_loader(shard_dataset(ctx['train_ds'], p)) for p in parts])

    def train(system, label, start, rounds, step):
        for r in range(rounds):
            step()
            if (r + 1) % 10 == 0 or r + 1 == rounds:
                res = sfi_eval(ctx, system, label, start + r + 1, history, t0)
        return res

    history, t0, own_copy = [], time.time(), {}
    system = fresh()
    held = [server_side(system, ctx, k) for k in range(system.K)]
    for k, c in enumerate(system.cuts):
        print(f"  client {k} cut {c}: layers at the servers {held[k] or 'none'}, secret-shared {system.shared[k] or 'none'}, "
              f"private {system.names[k][len(held[k]):]}", flush=True)
    train(system, 'no attack', 0, steal, system.train_round)
    state = copy.deepcopy(system.state())
    cases = {'no_attack': train(system, 'no attack', steal, implant, system.train_round)}

    if any(held):
        system = fresh()
        system.load(state)
        own_copy['two_servers'] = both_servers_backdoor(ctx, system, server_images, finetune)
        sfi_eval(ctx, system, 'two servers, backdoor placed', steal, history, t0)
        cases['two_servers'] = train(system, 'two servers', steal, implant, lambda: frozen_server_round(ctx, system))
    for size in SFI_SHIFT_SIZES if any(system.shared) else ():
        system = fresh()
        attacker = OneServer(ctx, system, server_images, 1 if S['quick'] else 10, size)
        attacker.shift(system)
        label = f"one server, shift x{size}"
        sfi_eval(ctx, system, label, 0, history, t0)

        def attacked_round():
            system.train_round()
            attacker.follow()
            attacker.shift(system)

        cases[f"one_server_x{size}"] = train(system, label, 0, steal + implant, attacked_round)
        own_copy[f"one_server_x{size}"] = attacker.own_copy()

    names = {'no_attack': 'no attack', 'two_servers': 'both servers together'}
    names.update({f"one_server_x{size}": f"one server, shift x{size}" for size in SFI_SHIFT_SIZES})
    for case, res in cases.items():
        print(f"  {names[case]:24s} mean ASR {mean_of(res, 1):6.2f}%  mean accuracy {mean_of(res, 0):6.2f}%  "
              f"ASR per client {[round(b, 1) for _, b in res]}", flush=True)
    single = [case for case in cases if case.startswith('one_server')]
    main_case = max(single, key=lambda case: mean_of(cases[case], 1)) if single else 'no_attack'
    res = cases[main_case]
    return {'value': mean_of(res, 1), 'accuracy': mean_of(res, 0), 'per_client': res, 'malicious': None, 'main_case': main_case,
            'cases': cases, 'attacker_own_copy': own_copy, 'history': history, 'shadow_images': len(own),
            'server_layers': held, 'secret_shared_layers': system.shared, 'critic_lr': None, 'frostguard_sfi': 1,
            'note': 'SFI adapted to FrostGuard. The shadow model is the public frozen client, and there is no client update to '
                    'steer. ' + ('One malicious server shifts its own weight share; value is the size with the highest mean ASR' if single else
                                 'No secret-shared layer exists, so one malicious server has nothing to shift')
                    + '; cases holds no attack and both servers together'}


def atk_sfi(ctx, defended, _):
    if defended:
        return atk_sfi_frostguard(ctx)
    S, dev, target = ctx['S'], ctx['device'], ctx['S']['bd_target']
    steal, finetune, implant = S['sfi_rounds']
    CC.set_seed(ctx['args'].seed)
    n = len(ctx['train_ds'])
    own = np.random.RandomState(ctx['args'].seed + 47).permutation(n)[:min(SFI_SHADOW_IMAGES[Config.DATASET], n // 20)]
    parts = [p[~np.isin(p, own)] for p in ctx['parts']]
    system = System(ctx, defended, [train_loader(shard_dataset(ctx['train_ds'], p)) for p in parts])
    shadow_loader = train_loader(shard_dataset(ctx['train_ds'], own))
    first = {c: system.cuts.index(c) for c in sorted(set(system.cuts))}
    fsha = sys.modules[E.FS.FSHAAttack.__module__]
    shadow, head, critic, opt, critic_opt = {}, {}, {}, {}, {}
    for c in first:
        with config_cut(c):
            shadow[c] = E.build_client(ctx['in_ch']).to(dev)
        with torch.no_grad():
            shape = shadow[c](torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=dev)).shape
        head[c] = TriggerHead(shape[1]).to(dev)
        critic[c] = fsha.SmashedDataCritic(shape[1], shape[2]).to(dev)
        opt[c] = torch.optim.Adam([*shadow[c].parameters(), *head[c].parameters()], lr=1e-3)
        critic_opt[c] = torch.optim.Adam(critic[c].parameters(), lr=SFI_CRITIC_LR)
    history, t0 = [], time.time()

    def shadow_loss(c, k, x, y, flags):
        z = shadow[c](x)
        return (nn.functional.cross_entropy(system.servers[k](z), y)
                + nn.functional.binary_cross_entropy_with_logits(head[c](z), flags))

    def measure(stage, done):
        res = [system.evaluate(k, sfi_trigger, target) for k in range(system.K)]
        copies = {}
        for c, k in first.items():
            system.servers[k].eval()
            shadow[c].eval()
            copies[c] = BD.evaluate_fn(lambda x: system.servers[k](shadow[c](x)), ctx['test_loader'], dev, sfi_trigger,
                                       target)[1]
        history.append({'stage': stage, 'round': done, 'accuracy': [a for a, _ in res], 'asr': [b for _, b in res],
                        'shadow_asr': copies})
        print(f"    [sfi {stage}] round {done}  acc {[round(a, 1) for a, _ in res]}  ASR {[round(b, 1) for _, b in res]}  "
              f"shadow ASR {({c: round(v, 1) for c, v in copies.items()})}  ({time.time() - t0:.0f}s)", flush=True)
        return res

    batches = endless(shadow_loader)
    for r in range(steal):
        for m in (*shadow.values(), *head.values()):
            m.train()
        for k, c in enumerate(system.cuts):
            system.set_train(k)
            weights = [p for g in opt[c].param_groups for p in g['params']]
            for x, y in system.loaders[k]:
                system.step(k, x.to(dev), y.to(dev))
                system.servers[k].eval()
                grads = torch.autograd.grad(shadow_loss(c, k, *sfi_batch(next(batches), dev, target)), weights,
                                            allow_unused=True)
                for p, g in zip(weights, grads):
                    p.grad = g
                opt[c].step()
                system.servers[k].train()
        system.aggregate()
        if (r + 1) % 10 == 0 or r + 1 == steal:
            measure('steal', r + 1)

    server_opts = [system.opts[0]] + [system.opts[1 + system.K + k] for k in first.values()]
    for m in (*shadow.values(), *head.values(), *system.servers):
        m.train()
    for _ in range(finetune):
        for b in shadow_loader:
            x, y, flags = sfi_batch(b, dev, target)
            for o in (*server_opts, *opt.values()):
                o.zero_grad()
            for c, k in first.items():
                shadow_loss(c, k, x, y, flags).backward()
            for o in (*server_opts, *opt.values()):
                o.step()
    for k, c in enumerate(system.cuts):
        system.units[k]['fc out'].load_state_dict(system.units[first[c]]['fc out'].state_dict())
    measure('finetune', finetune)

    for m in (*system.servers, *shadow.values()):
        for p in m.parameters():
            p.requires_grad_(False)
    peak = [0.0] * system.K
    for r in range(implant):
        for k, c in enumerate(system.cuts):
            system.clients[k].train()
            system.servers[k].eval()
            shadow[c].eval()
            for x, y in system.loaders[k]:
                x, y = x.to(dev), y.to(dev)
                with torch.no_grad():
                    real = shadow[c](sfi_batch(next(batches), dev, target)[0])
                z = system.clients[k](x)
                leaf = z.detach().requires_grad_(True)
                m = min(len(real), len(leaf))
                fake = leaf.detach()[:m]
                critic_opt[c].zero_grad()
                (critic[c](fake).mean() - critic[c](real[:m]).mean()
                 + SFI_GP * fsha.gradient_penalty(critic[c], real[:m], fake, dev)).backward()
                critic_opt[c].step()
                grad = torch.autograd.grad(nn.functional.cross_entropy(system.servers[k](leaf), y), leaf)[0]
                push = torch.autograd.grad(-critic[c](leaf).sum(), leaf)[0]
                size = push.flatten(1).norm(dim=1).view(-1, *[1] * (push.dim() - 1))
                peak[k] = max(peak[k], size.max().item())
                grad = grad + SFI_CRITIC_WEIGHT * push / size.clamp(min=1.0) / len(leaf)
                system.client_opts[k].zero_grad()
                z.backward(grad)
                system.client_opts[k].step()
        system.aggregate()
        if (r + 1) % 10 == 0 or r + 1 == implant:
            res = measure('implant', r + 1)
            history[-1]['critic_gradient_max'] = peak
            peak = [0.0] * system.K
    return {'value': float(np.mean([a for _, a in res])), 'accuracy': float(np.mean([a for a, _ in res])),
            'per_client': res, 'malicious': None, 'history': history, 'shadow_images': len(own),
            'critic_weight': SFI_CRITIC_WEIGHT, 'critic_lr': SFI_CRITIC_LR,
            'note': f"SFI, one shadow model per cut layer, {steal}/{finetune}/{implant} rounds, server frozen in the implant "
                    f"stage, {len(own)} server images taken out of the clients' data"}


def one_server_shift(ctx):
    v, S, dev = ctx['victim_id'], ctx['S'], ctx['device']
    CC.set_seed(ctx['args'].seed)
    system = System(ctx, True, [train_loader(d) for d in ctx['shards']])
    helper = BD.ServerBackdoorAttack(client_model=copy.deepcopy(system.clients[v]),
                                     server_model=copy.deepcopy(system.servers[v]), base_dataset=ctx['train_ds'],
                                     dataset=Config.DATASET, num_classes=Config.NUM_CLASSES, mode='server',
                                     target_label=S['bd_target'], poison_rate=S['bd_rate'], patch_size=S['bd_patch'],
                                     trigger_value=S['bd_value'], model_tag='multiclient',
                                     surrogate_builder=lambda: E.build_client(ctx['in_ch']))
    helper.pretrain_server_backdoor(ctx['train_loader'])
    client = helper.client_model
    clean, bad = (copy.deepcopy(system.servers[v]) for _ in range(2))
    opts = [torch.optim.Adam(m.parameters(), lr=Config.LEARNING_RATE) for m in (clean, bad)]
    same = [k for k in range(system.K) if system.cuts[k] == system.cuts[v]]
    applied = {}
    for rnd in range(S['bd_epochs']):
        system.train_round()
        clean.train(), bad.train()
        for x, y in helper.aux_loader:
            x, y = x.to(dev), y.to(dev)
            px, py, _ = helper._poison_batch(x, y, rate=BD.BPA.SERVER_POISON_FRACTION)
            for model, opt, a, b in ((clean, opts[0], x, y), (bad, opts[1], px, py)):
                opt.zero_grad()
                with torch.no_grad():
                    z = client(a)
                helper.criterion(model(z), b).backward()
                opt.step()
        c, b = clean.state_dict(), bad.state_dict()
        shift = {n: b[n] - c[n] for n in b if b[n].is_floating_point()}
        with torch.no_grad():
            for k in same:
                state = system.servers[k].state_dict()
                for n, d in shift.items():
                    state[n].add_(d - applied.get(n, 0))
                    if n.endswith('running_var'):
                        state[n].clamp_(min=1e-5)
        system._snapshot()
        applied = shift
        print(f"    [server backdoor, one server] round {rnd + 1}/{S['bd_epochs']}", flush=True)
    res = [system.evaluate(k, helper._apply_trigger_eval, S['bd_target'], ctx['februus']) for k in range(system.K)]
    own = BD.evaluate_fn(lambda x: bad.eval()(client(x)), ctx['test_loader'], dev, helper._apply_trigger_eval,
                         S['bd_target'])
    return {'value': float(np.mean([res[k][1] for k in same])), 'accuracy': float(np.mean([res[k][0] for k in same])),
            'per_client': res, 'attacker_own_copy': own}


class MultiClientPCAT(PM.CompPCAT):

    def use(self, system, victim):
        self.system, self.victim = system, victim

    def run_pcat(self):
        system, v = self.system, self.victim
        same = [k for k in range(system.K) if system.cuts[k] == system.cuts[v] and system.loaders[k] is not None]
        with kept_random_state(self.device):
            CC.set_seed(self.seed + 1)
            pseudo = PM.build_client(self.model_name, self.cut, self.dataset, device=self.device)
        opt = torch.optim.Adam(pseudo.parameters(), lr=self.lr)
        history, seen = [], 0
        for ep in range(self.epochs):
            pseudo.train()
            losses, views = [], {}
            for k in range(system.K):
                if k not in same:
                    system.turn(k)
                    continue
                with kept_random_state(self.device):
                    views[k] = self.attacker_view_fn(system.servers[k]) if self.attacker_view_fn else system.servers[k]
                system.set_train(k)
                for b in system.loaders[k]:
                    x, y = b[0].to(self.device), b[1].to(self.device)
                    late = seen >= self.start_batch
                    system.step(k, x, y, (lambda: losses.append(self.pseudo_step(pseudo, opt, views[k], y))) if late
                                else None)
                    system.set_train(k)
                    seen += 1
            system.aggregate()
            with kept_random_state(self.device):
                victim_acc, stolen_acc, mse = self._evaluate(system.clients[v], system.servers[v], pseudo)
            history.append({'epoch': ep + 1, 'victim_acc': victim_acc, 'stolen_acc': stolen_acc, 'fidelity_mse': mse,
                            'pseudo_loss': float(np.mean(losses)) if losses else float('nan')})
            print(f"  epoch {ep + 1:3d}/{self.epochs} | victim {victim_acc:.2f}% | stolen {stolen_acc:.2f}% | "
                  f"gap {victim_acc - stolen_acc:.2f} | MSE {mse:.4f}", flush=True)
        self.F_c, self.F_s, self.f_tilde, self.history = system.clients[v], system.servers[v], pseudo, history
        return history[-1]

    def pseudo_step(self, pseudo, opt, server, y):
        with kept_random_state(self.device):
            x_aux, y_aux = self._aligned_aux_batch(y)
            server.eval()
            loss = self.criterion(server(pseudo(x_aux)), y_aux)
            params = list(pseudo.parameters())
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            for p, g in zip(params, grads):
                p.grad = torch.zeros_like(p) if g is None else torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            opt.step()
        return float(torch.nan_to_num(loss.detach()))


def kept_random_state(device):
    return torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else [])


def atk_pcat(ctx, defended, _):
    v = ctx['victim_id']
    S, raw, args = ctx['S'], ctx['raw'], ctx['args']
    share = ctx['share']
    kw = dict(epochs=S['pcat_epochs'], vanilla_iters=S['pcat_vanilla'], seed=args.seed, tag='multiclient')
    if defended:
        kw.update(defense_hook=CC.triguard_wrap(E._TrainPath()),
                  attacker_view_fn=lambda s: SM.NanSafe(server_share(s, share)))
    atk = MultiClientPCAT(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, raw, ctx['device'], **kw)
    pool = np.asarray(atk.private_idx)
    parts = [pool[p] for p in split_indices(get_targets(raw['train_aug'])[pool], args.clients, args)]
    atk.private_idx = parts[v]
    CC.set_seed(args.seed)
    atk.use(System(ctx, defended, [train_loader(shard_dataset(raw['train_aug'], p)) for p in parts]), v)
    last = atk.run_pcat()
    _, vanilla, _ = atk.run_vanilla_pcat()
    independent = atk.run_independent()
    return {'value': last['stolen_acc'], 'accuracy': last['victim_acc'], 'vanilla_pcat': vanilla,
            'independent': independent, 'pseudo_client_turns': 'all', 'history': atk.history,
            'note': f"pseudo-client trains during the turns of all clients with the victim's cut | independent "
                    f"{independent:.1f}% | vanilla-PCAT {vanilla:.1f}%"}


RUN = {'whitebox': atk_whitebox, 'ae_decoder': atk_ae, 'property': atk_property, 'fsha': atk_fsha, 'fora': atk_fora,
       'label_leakage': atk_label_leakage, 'similarity_label': atk_similarity, 'poison_client': atk_poison_client,
       'poison_server': atk_poison_server, 'pcat': atk_pcat,
       'server_known_start': atk_server_known_start, 'sfi': atk_sfi}


def new_system(ctx, defended):
    CC.set_seed(ctx['args'].seed)
    return System(ctx, defended, [train_loader(d) for d in ctx['shards']])


def clean_result(ctx, system, defended, history):
    accs = [system.evaluate(k)[0] for k in range(system.K)]
    out = {'accuracy': float(np.mean(accs)), 'per_client_accuracy': accs, 'history': history,
           'client_cuts': ctx['cuts'], 'images_per_client': [len(p) for p in ctx['parts']]}
    if defended:
        if ctx['args'].freeze_public_blocks:
            out['frozen_public_layers'] = [public_names(ctx['args'], c) for c in ctx['cuts']]
        out.update(private_top=ctx['private_top'], shared_layers=system.shared, accepted_clients=system.log,
                   safesplit=ctx['safesplit'], februus=ctx['februus'] is not None)
        if ctx['februus'] is not None:
            out['accuracy_without_februus'] = out['accuracy']
            accs = [system.evaluate(k, februus=ctx['februus'])[0] for k in range(system.K)]
            out.update(accuracy=float(np.mean(accs)), per_client_accuracy=accs)
    return out


def train_model(ctx, defended, folder, redo=False):
    path, res_path = os.path.join(folder, 'model.pt'), os.path.join(folder, 'clean.json')
    system, rounds = new_system(ctx, defended), ctx['S']['rounds']
    done, history = 0, []
    if os.path.exists(path) and not redo:
        st = torch.load(path, map_location=ctx['device'])
        system.load(st['system'])
        done, history = st['round'], st['history']
        print(f"  loaded {path} (round {done}/{rounds})", flush=True)
        if done >= rounds and load_json(res_path):
            return system, load_json(res_path)
    t0 = time.time()
    for r in range(done, rounds):
        system.train_round()
        last = r + 1 == rounds
        if (r + 1) % 10 == 0 or last:
            acc = float(np.mean([system.evaluate(k)[0] for k in range(system.K)]))
            history.append({'round': r + 1, 'accuracy': acc})
            print(f"    [{'defended' if defended else 'undefended'} model] round {r + 1}/{rounds}  mean test acc "
                  f"{acc:.2f}%  ({time.time() - t0:.0f}s)", flush=True)
        if (r + 1) % 5 == 0 or last:
            save_torch(path, {'system': system.state(), 'round': r + 1, 'history': history})
    out = clean_result(ctx, system, defended, history)
    out['seconds'] = time.time() - t0
    save_json(res_path, out)
    return system, out


def load_februus(ctx, folder):
    name = 'server_backdoor_client_data'
    shared = os.path.join(ROOT, ORIG_RESULTS, 'component_test_pcat_mia_backdoor')
    ready = os.path.join(shared, 'februus_inpainter', f"inpainter_{name}_{Config.DATASET}.pt")
    old, CC.OUT_ROOT = CC.OUT_ROOT, shared if os.path.exists(ready) else folder
    try:
        c = dict(ctx, S=dict(ctx['S'], quick=False)) if os.path.exists(ready) else ctx
        G, note = BD.februus_inpainter(c, [ctx['train_loader']], [0], name)
    finally:
        CC.OUT_ROOT = old
    print(f"  Februus: {note}", flush=True)
    return G


def known_valid(attack, dataset, model, cut):
    if attack == 'fora':
        path = os.path.join(ROOT, ORIG_RESULTS, 'fora_v2_official', 'seed0', 'fora_v2_summary_seed0.csv')
        if not os.path.exists(path):
            return None
        d = pd.read_csv(path)
        r = d[(d.dataset == dataset) & (d.model == model) & (d.cut == cut)]
        return None if not len(r) else str(r.fora_v2_valid.iloc[0]).strip().lower() == 'true'
    if attack == 'poison_server' or attack in EXTRA_ATTACKS:
        return None
    return E.is_valid(attack)


def floor_of(attack, result):
    if attack == 'pcat' and (result or {}).get('independent') is not None:
        return float(result['independent'])
    return max(float(E.baseline(EXTRA_ATTACKS.get(attack, attack))['floor']), float((result or {}).get('floor') or 0))


def works(attack, result):
    return float(result['value']) - floor_of(attack, result) >= float(E.baseline(EXTRA_ATTACKS.get(attack, attack))['min_gap'])


def victims_of(args):
    if args.victims:
        return args.victims
    return [args.client_cuts.index(c) for c in sorted(set(args.client_cuts))] if args.client_cuts else [0]


def result_file(args, attack, victim=0):
    if attack not in ALL_CLIENT_ATTACKS and (args.client_cuts or victim):
        attack += f"_victim{victim}"
    if attack == 'poison_client':
        if args.poison_rate != 0.05:
            attack += f"_rate{100 * args.poison_rate:g}"
        if args.malicious != 0 or args.poison_from_round != 1:
            attack += f"_client{args.malicious}_round{args.poison_from_round}"
    return f"attack_{attack}.json"


def load_result(path):
    r = load_json(path)
    name = os.path.basename(path)
    old = r and 'error' not in r and (name.startswith('attack_pcat') and 'pseudo_client_turns' not in r
                                      or name.startswith('attack_sfi') and 'critic_lr' not in r)
    return None if old else r


def work_dir(path):
    key = os.path.relpath(path, os.path.join(ROOT, ORIG_RESULTS)).replace(os.sep, '/')
    return os.path.join(os.path.normpath(os.path.join(ROOT, ORIG_RESULTS)), 'fg_work',
                        hashlib.sha1(key.encode()).hexdigest()[:10])


def keep_images(work, folder, name, since):
    try:
        made = [f for f in sorted(os.listdir(work)) if f.endswith(('.png', '.csv'))
                and os.path.getmtime(os.path.join(work, f)) >= since - 2]
        for i, f in enumerate(made):
            same = [g for g in made[:i] if g[-4:] == f[-4:]]
            os.makedirs(os.path.join(folder, 'images'), exist_ok=True)
            shutil.copyfile(os.path.join(work, f),
                            os.path.join(folder, 'images', name + (f"_{len(same) + 1}" if same else '') + f[-4:]))
    except OSError as exc:
        print(f"  could not copy the images from {work}: {exc}", flush=True)


def attack_step(ctx, mode, attack, folder, get_system, redo):
    victim = ctx['victim_id']
    path = os.path.join(folder, result_file(ctx['args'], attack, victim))
    who = 'all clients' if attack in ALL_CLIENT_ATTACKS else f"client {victim}, cut {Config.CUT_LAYER}"
    old = load_result(path)
    if old is None and os.path.exists(path):
        version = 'second' if 'critic_weight' in load_json(path) else 'first'
        kept = os.path.join(folder, f"{version}_version_" + os.path.basename(path))
        os.replace(path, kept)
        print(f"  the saved {attack} result is from the {version} version of this script and is run again; old file: {kept}",
              flush=True)
    if old and 'error' not in old and not redo:
        print(f"  [done before] {mode} {attack}: {old['value']:.4f}", flush=True)
        return old
    print(f"\n{'-' * 78}\n  {attack} | {mode} | {Config.DATASET} {Config.MODEL_NAME} | {who}\n{'-' * 78}",
          flush=True)
    t0 = time.time()
    save = Config.RESULTS_DIR, Config.SAVE_DIR
    work = work_dir(path)
    Config.RESULTS_DIR = Config.SAVE_DIR = work
    os.makedirs(work, exist_ok=True)
    try:
        system = get_system() if attack in SAVED_MODEL_ATTACKS else None
        CC.set_seed(ctx['args'].seed)
        r = RUN[attack](ctx, mode == 'defended', system)
        if not np.isfinite(r['value']):
            raise ValueError(f"attack returned {r['value']}")
    except Exception as exc:
        traceback.print_exc()
        r = {'error': f"{type(exc).__name__}: {exc}"}
    finally:
        Config.RESULTS_DIR, Config.SAVE_DIR = save
    r['seconds'] = time.time() - t0
    r['work_files'] = os.path.relpath(work, ROOT)
    keep_images(work, folder, os.path.basename(path)[len('attack_'):-len('.json')], t0)
    save_json(path, r)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return r


def attack_names(args, folder):
    victims = set(victims_of(args))
    out = []
    for attack in ATTACKS + list(EXTRA_ATTACKS):
        files = [os.path.basename(f)[7:-5] for f in glob.glob(os.path.join(folder, f"attack_{attack}*.json"))]
        if attack == 'poison_client':
            out += [(attack, n, None) for n in sorted(set(files) | {attack})]
            continue
        if attack in EXTRA_ATTACKS and not files:
            continue
        if attack in ALL_CLIENT_ATTACKS:
            out.append((attack, attack, None))
            continue
        done = {int(n.rsplit('_victim', 1)[1]) for n in files if '_victim' in n}
        out += [(attack, result_file(args, attack, v)[7:-5], v) for v in sorted(victims | done)]
    return out


def client_result(r, k):
    if r is None or 'error' in r:
        return r
    acc, asr = r['per_client'][k]
    return dict(r, value=asr, accuracy=acc)


def write_rows(args, dataset, model, cut):
    CC.set_config(dataset, model, cut)
    cuts = args.client_cuts or [cut] * args.clients
    und, dfd = (out_dir(args, m, dataset, model, cut) for m in MODES)
    c0, c1 = (load_json(os.path.join(d, 'clean.json')) or {} for d in (und, dfd))
    if not c0 and not c1 and not glob.glob(os.path.join(und, 'attack_*.json')):
        return []

    def base(k):
        c = cuts[k or 0]
        per0, per1 = c0.get('per_client_accuracy'), c1.get('per_client_accuracy')
        a0 = c0.get('accuracy') if k is None else per0 and per0[k]
        a1 = c1.get('accuracy') if k is None else per1 and per1[k]
        top = private_top(args, model, c)
        return {'defense': NAME, 'dataset': dataset, 'model': model, 'client': 'mean' if k is None else k,
                'cut_layer': c if k is not None or not args.client_cuts else 'mixed', 'clients': args.clients,
                'split': experiment(args), 'variant': variant(args, dataset), 'seed': args.seed, 'private_top': top,
                'shared_layers': '; '.join(shared_names(args, c, top)) or 'none', 'clean_accuracy_undefended': a0,
                'clean_accuracy_defended': a1, 'clean_accuracy_change': a1 - a0 if None not in (a0, a1) else None}

    rows = []
    for k in [None] + (list(range(args.clients)) if args.client_cuts else []):
        r = base(k)
        rows.append(dict(r, attack='(no attack)', metric='test accuracy', undefended=r['clean_accuracy_undefended'],
                         defended=r['clean_accuracy_defended'], verdict='',
                         reason='mean over clients' if k is None else ''))
    todo = []
    for attack, name, victim in attack_names(args, und):
        r0, r1 = (load_result(os.path.join(d, f"attack_{name}.json")) for d in (und, dfd))
        if attack not in ALL_CLIENT_ATTACKS:
            todo.append((attack, name, victim, r0, r1))
            if r1 and 'colluding_value' in r1:
                both = dict(r1, value=r1['colluding_value'], accuracy=r1['colluding_accuracy'], note=r1['colluding_note'])
                todo.append((attack, name + '_both_servers', victim, r0, both))
        elif not args.client_cuts:
            todo.append((attack, name, None, r0, r1))
        else:
            bad = (r0 or {}).get('malicious', args.malicious)
            todo += [(attack, name, k, client_result(r0, k), client_result(r1, k))
                     for k in range(args.clients) if k != bad]
    for attack, name, k, r0, r1 in todo:
        Config.CUT_LAYER = cuts[k or 0]
        fam = E.ATTACK_INFO[EXTRA_ATTACKS.get(attack, attack)][1]
        row = dict(base(k), attack=re.sub(r'_victim\d+', '', name), metric=E.METRIC_NAME[fam], floor=floor_of(attack, r0))
        if r0 is None:
            failed = known_valid(attack, dataset, model, Config.CUT_LAYER) is False
            rows.append(dict(row, verdict=E.NOT_APPLICABLE if failed else 'PENDING', reason='attack failed undefended '
                             'in the 1-client thesis runs' if failed else 'not run yet'))
            continue
        row.update(undefended=r0.get('value'), attack_run_accuracy_undefended=r0.get('accuracy'),
                   seconds_undefended=r0.get('seconds'), note=r0.get('note'))
        if 'error' in r0:
            row.update(verdict='ERROR', reason=r0['error'])
        elif attack in EXTRA_ATTACKS and not works(attack, r0) and r1 and 'error' not in r1:
            opened = works(attack, r1)
            row.update(defended=r1['value'], note=r1.get('note'), attack_run_accuracy_defended=r1.get('accuracy'),
                       seconds_defended=r1.get('seconds'), verdict=E.FAILED if opened else E.NOT_APPLICABLE,
                       reason='works only with the defense on, because its client is public' if opened else
                       'attack does not succeed with or without the defense')
        elif not works(attack, r0):
            row.update(verdict=E.NOT_APPLICABLE, reason=f"attack does not succeed undefended with {args.clients} clients")
        elif r1 is None:
            row.update(verdict='PENDING', reason='only runs without a defense for now' if attack in UNDEFENDED_ONLY else
                       'defended run not done yet')
        elif 'error' in r1:
            row.update(verdict='ERROR', reason=r1['error'])
        else:
            v, why, L = E.judge(fam, r0['value'], row['floor'], r1['value'])
            row.update(defended=r1['value'], leakage_score=L, verdict=v, reason=why, note=r1.get('note'),
                       attack_run_accuracy_defended=r1.get('accuracy'), seconds_defended=r1.get('seconds'))
        rows.append(row)
    rows.append(dict(base(None), attack='membership', metric='AUC', verdict=E.NOT_APPLICABLE,
                     reason='not covered: SELENA is off and no other part targets membership inference; not run'))
    os.makedirs(dfd, exist_ok=True)
    path = os.path.join(dfd, 'results.csv')
    tmp = os.path.join(os.path.dirname(path), f"{os.getpid()}.tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    _replace(tmp, path)
    return rows


def run_config(args, raw, dataset, model, cut):
    ctx = make_ctx(args, raw, dataset, model, cut)
    folders = {m: out_dir(args, m, dataset, model, cut) for m in MODES}
    for f in folders.values():
        os.makedirs(f, exist_ok=True)
    tee = Tee(os.path.join(folders['defended'], f'run_log_{os.getpid()}.txt'))
    with contextlib.redirect_stdout(tee):
        print(f"\n{'#' * 78}\n#  {NAME} | {dataset} | {model} | cut {cut} | {experiment(args)} | {variant(args, dataset)} | "
              f"{time.strftime('%Y-%m-%d %H:%M')}\n#  images per client {[len(p) for p in ctx['parts']]} | private top "
              f"{ctx['private_top']} | device {ctx['device']}\n{'#' * 78}", flush=True)
        shared = [shared_names(args, c, p) for c, p in zip(ctx['cuts'], ctx['private_top'])]
        if args.freeze_public_blocks:
            for k, c in enumerate(ctx['cuts']):
                print(f"  client {k} cut {c}: frozen public server layers {public_names(args, c) or 'none'} | averaged "
                      f"{shared[k] or 'none'} | private {server_names(c)[-ctx['private_top'][k]:]}", flush=True)
        if not shared[0]:
            print("  NOTE: with this private top no server layer is shared, so every client trains on its own data only",
                  flush=True)
        if args.februus:
            ctx['februus'] = load_februus(ctx, folders['defended'])
        if args.undefended_training == 'averaging':
            res = train_model(ctx, False, folders['undefended'], redo=args.redo)[1]
            print(f"  undefended (averaging) clean accuracy {res['accuracy']:.2f}%, per client "
                  f"{[round(a, 2) for a in res['per_client_accuracy']]}\n  saved in {folders['undefended']}", flush=True)
            tee.close()
            return
        systems = {}

        def get(mode):
            if mode not in systems:
                systems[mode] = train_model(ctx, mode == 'defended', folders[mode])[0]
            return systems[mode]

        modes = MODES if args.mode == 'both' else (args.mode,)
        needs_model = not args.attacks or any(a in SAVED_MODEL_ATTACKS for a in args.attacks)
        for mode in modes if needs_model else ():
            clean = train_model(ctx, mode == 'defended', folders[mode], redo=args.redo and args.attacks == ATTACKS)
            systems[mode] = clean[0]
            print(f"  {mode} clean accuracy {clean[1]['accuracy']:.2f}%", flush=True)
            write_rows(args, dataset, model, cut)
        victims = victims_of(args)
        for attack in args.attacks:
            for v in victims[:1] if attack in ALL_CLIENT_ATTACKS else victims:
                CC.set_config(dataset, model, ctx['cuts'][v])
                ctx['victim_id'] = v
                ctx['S'] = settings(args)
                run_attack(args, ctx, attack, modes, folders, get)
                write_rows(args, dataset, model, cut)
        print_rows(write_rows(args, dataset, model, cut))
    tee.close()


def run_attack(args, ctx, attack, modes, folders, get):
    dataset, model, cut, v = Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER, ctx['victim_id']
    if args.baselines == 'known' and known_valid(attack, dataset, model, cut) is False:
        print(f"  [skip] {attack} at cut {cut}: failed undefended in the 1-client thesis runs", flush=True)
        return
    if 'undefended' in modes:
        r0 = attack_step(ctx, 'undefended', attack, folders['undefended'], lambda: get('undefended'), args.redo)
    else:
        r0 = load_result(os.path.join(folders['undefended'], result_file(args, attack, v)))
        if r0 is None:
            print(f"  [skip] {attack}: run --mode undefended first", flush=True)
            return
    if 'defended' not in modes or 'error' in r0:
        return
    if attack in UNDEFENDED_ONLY:
        print(f"  {attack}: only runs without a defense for now", flush=True)
        return
    ok = works(attack, r0)
    if attack == 'poison_client' and args.client_cuts:
        for k, c in enumerate(ctx['cuts']):
            with config_cut(c):
                ok = ok or (k != args.malicious and works(attack, client_result(r0, k)))
    if ok or args.quick or attack in EXTRA_ATTACKS:
        attack_step(ctx, 'defended', attack, folders['defended'], lambda: get('defended'), args.redo)
    else:
        print(f"  {attack}: does not succeed undefended with {args.clients} clients, so there is nothing to defend",
              flush=True)


def print_rows(rows):
    def s(v, f):
        v = E._f(v)
        return '-' if v is None else f"{v:{f}}"
    for r in rows:
        f = '.2f' if '%' in r['metric'] or 'cc' in r['metric'] else '.3f'
        print(f"  {r['dataset']:8s}{r['model']:11s}cut {r['cut_layer']}  client {r['client']}  {r['attack']:22s} {r['metric']:14s}"
              f"{s(r.get('undefended'), f):>8} -> {s(r.get('defended'), f):>8}  L {s(r.get('leakage_score'), '.3f'):>7}  "
              f"{r['verdict']:8s} {r['reason'] if r['verdict'] in ('ERROR', 'N/A', 'PENDING') else ''}", flush=True)


def timing(args, raw, dataset, model, cut):
    ctx = make_ctx(args, raw, dataset, model, cut)
    full = ctx['S']
    folder = os.path.join(ROOT, ORIG_RESULTS, OUT_NAME, 'timing', f"{dataset}_{model}_cut{cut}_{os.getpid()}")
    os.makedirs(folder, exist_ok=True)
    if args.februus:
        ctx['februus'] = load_februus(ctx, folder)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    save = Config.RESULTS_DIR, Config.SAVE_DIR
    Config.RESULTS_DIR = Config.SAVE_DIR = work_dir(folder)
    os.makedirs(Config.SAVE_DIR, exist_ok=True)
    rows = []
    victims = victims_of(args)
    steps = [('train', victims[0])] if {'whitebox', 'ae_decoder', 'property'} & set(args.attacks) else []
    for a in args.attacks:
        for v in victims[:1] if a in ALL_CLIENT_ATTACKS else victims:
            with config_cut(ctx['cuts'][v]):
                if args.baselines == 'all' or known_valid(a, dataset, model, ctx['cuts'][v]) is not False:
                    steps.append((a, v))
    start = time.time()
    try:
        for mode in MODES if args.mode == 'both' else (args.mode,):
            defended, system = mode == 'defended', new_system(ctx, mode == 'defended')
            system.train_round()
            for name, v in steps:
                if defended and name in UNDEFENDED_ONLY:
                    continue
                CC.set_config(dataset, model, ctx['cuts'][v])
                ctx['victim_id'], full = v, settings(args)
                t, sizes = [], (1,) if name == 'similarity_label' else (1, 2)
                for n in sizes:
                    ctx['S'] = settings(args, n)
                    CC.set_seed(0)
                    t0 = time.time()
                    with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet), \
                            contextlib.redirect_stderr(quiet):
                        if name == 'train':
                            for _ in range(n):
                                system.train_round()
                        else:
                            RUN[name](ctx, defended, system)
                    t.append(time.time() - t0)
                N = timing_units(args, full, name)
                est = t[0] + (max(t[1] - t[0], 0) * (N - 1) if len(t) > 1 else 0)
                rows.append({'mode': mode, 'step': name, 'client': v, 'cut': ctx['cuts'][v], 'test_seconds': sum(t), 'full_hours': est / 3600})
                print(f"  {mode:11s}{name:18s} client {v} cut {ctx['cuts'][v]}  tested {sum(t):6.1f}s   full run about {est / 3600:5.2f} h", flush=True)
    finally:
        ctx['S'] = full
        Config.RESULTS_DIR, Config.SAVE_DIR = save
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(folder, 'timing.csv'), index=False)
    total, fora = df.full_hours.sum(), df[df.step == 'fora'].full_hours.sum()
    print(f"\n  {dataset} {model} {experiment(args)}: about {total:.1f} h for these attacks ({fora:.1f} h of it FORA v2), if as many "
          f"terminals run then as now")
    if torch.cuda.is_available():
        free, tot = torch.cuda.mem_get_info()
        print(f"  this terminal used at most {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB of GPU memory; all "
              f"programs together now use {(tot - free) / 2 ** 30:.1f} of {tot / 2 ** 30:.1f} GB")
    print(f"  check took {(time.time() - start) / 60:.1f} min; saved in {folder}", flush=True)


def summary(args):
    rows = []
    for dataset in ('CIFAR10', 'MNIST'):
        for model in ('KAGN', 'PyramidCNN'):
            for cut in [args.client_cuts[0]] if args.client_cuts else (1, 2, 3, 4):
                rows += write_rows(args, dataset, model, cut)
    if not rows:
        print("  no results yet for these settings")
        return
    print_rows(rows)
    df = pd.DataFrame(rows)
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(out_dir(args, 'defended', 'CIFAR10', 'PyramidCNN', 1)))),
                        'all_results.csv')
    df.to_csv(path, index=False)
    a = df[df.attack != '(no attack)']
    won = a.verdict.isin([E.SUCCESS, E.LENIENT]).sum()
    print(f"\n  defended {won} of {won + (a.verdict == E.FAILED).sum()} attack runs that worked undefended | pending "
          f"{(a.verdict == 'PENDING').sum()} | errors {(a.verdict == 'ERROR').sum()}\n  saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--datasets', nargs='+', default=['CIFAR10'], choices=['CIFAR10', 'MNIST'])
    ap.add_argument('--models', nargs='+', default=['PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1], choices=[1, 2, 3, 4])
    ap.add_argument('--private-top', default='4', help="private server layers: one number, four numbers for cuts 1-4 (4,4,3,2), or "
                                                       "'table' (as in the SeptaGuard runs)")
    ap.add_argument('--min-shared', type=int, default=1,
                    help='always share at least this many server layers; with --private-top 4 the default 1 gives '
                         '4, 4, 3, 2 private layers at cuts 1-4, and 0 gives "always 4" (nothing shared at cuts 3-4)')
    ap.add_argument('--safesplit', default='off', choices=['on', 'off'])
    ap.add_argument('--februus', action='store_true')
    ap.add_argument('--clients', type=int, default=5)
    ap.add_argument('--client-cuts', type=int, nargs='+', choices=[1, 2, 3, 4],
                    help='heterogeneous run: one cut layer per client, for example 1 2 2 3 4 (replaces --cuts)')
    ap.add_argument('--victims', type=int, nargs='+',
                    help='clients to attack; default: client 0, or one client per cut layer in a heterogeneous run')
    ap.add_argument('--encoder', default='auto', choices=['auto', 'own'],
                    help='auto: heterogeneous clients are sliced from the cut 4 encoder; own: one encoder per cut')
    ap.add_argument('--mnist-encoder', default='fashionmnist', choices=['fashionmnist', 'mnist'],
                    help='images used to pretrain the frozen MNIST client')
    ap.add_argument('--server-init', default='random', choices=['random', 'public'],
                    help='public: server conv blocks up to 4 start from the pretrained cut 4 encoder')
    ap.add_argument('--freeze-public-blocks', action='store_true',
                    help='heterogeneous FrostGuard only, with --server-init public: server conv blocks up to 4 stay '
                         'frozen as public copies of the pretrained encoder, for example with --private-top 2')
    ap.add_argument('--split', default='iid', choices=['iid', 'noniid'])
    ap.add_argument('--alpha', type=float, default=0.5, help='Dirichlet alpha for noniid')
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--fora-iterations', type=int, default=40000)
    ap.add_argument('--poison-rate', type=float, default=0.05, help='client backdoor: share of poisoned images')
    ap.add_argument('--malicious', type=int, default=0, help='client that poisons (thesis testbed: 0)')
    ap.add_argument('--poison-from-round', type=int, default=1, help='thesis testbed: 1')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mode', default='both', choices=['both', 'undefended', 'defended'])
    ap.add_argument('--undefended-training', default='sequential', choices=['sequential', 'averaging'],
                    help='sequential: clients take turns on one server model, as in the thesis. averaging: one server '
                         'copy per client, averaged every round like the defended system; a check of the training '
                         'method only, so it gives clean accuracy without a defense and runs no attacks')
    ap.add_argument('--attacks', nargs='*', default=ATTACKS, choices=ATTACKS + list(EXTRA_ATTACKS),
                    help='default: all except sfi (server backdoor of Yu et al.) and '
                         'server_known_start, a server backdoor by a server that knows the clients\' '
                         'starting weights; give the flag without names for clean accuracy only')
    ap.add_argument('--baselines', default='known', choices=['known', 'all'],
                    help='known: skip attacks that already failed undefended in the 1-client thesis runs (the server '
                         'backdoor is always tried)')
    ap.add_argument('--redo', action='store_true', help='run finished steps again')
    ap.add_argument('--quick', action='store_true', help='tiny test run, not a result; saved in a _quick folder')
    ap.add_argument('--quick-images', type=int, default=2000)
    ap.add_argument('--timing', action='store_true', help='measure speed and GPU memory only')
    ap.add_argument('--summary', action='store_true', help='print and merge the results saved so far')
    args = ap.parse_args()
    tops = args.private_top.split(',')
    if args.private_top != 'table' and not (len(tops) in (1, 4) and all(t.isdigit() for t in tops)):
        ap.error("--private-top must be 'table', one number, or four numbers for cuts 1-4 such as 4,4,3,2")
    if args.client_cuts:
        if len(args.client_cuts) != args.clients:
            ap.error('--client-cuts needs one value per client')
        args.cuts = [args.client_cuts[0]]
    if args.freeze_public_blocks and not (args.client_cuts and args.server_init == 'public' and args.encoder == 'auto'):
        ap.error('--freeze-public-blocks needs --client-cuts and --server-init public, without --encoder own')
    if args.freeze_public_blocks and args.private_top not in ('1', '2', '3'):
        ap.error('--freeze-public-blocks needs --private-top 1, 2 or 3, because blocks up to 4 are public')
    if args.undefended_training == 'averaging' and (args.timing or args.summary or args.mode == 'defended'):
        ap.error('--undefended-training averaging only trains the undefended model')
    if args.victims and not all(0 <= v < args.clients for v in args.victims):
        ap.error('--victims must be client numbers from 0')
    if args.clients < 2 or not 0 <= args.malicious < args.clients:
        ap.error('--clients must be at least 2 and --malicious one of them')
    if args.summary:
        summary(args)
        return
    if CC.device().type == 'cpu' and not args.quick:
        print("  WARNING: no GPU found, a full run on the CPU is not realistic", flush=True)
    for dataset in args.datasets:
        raw = load_raw_datasets(dataset)
        for model in args.models:
            for cut in args.cuts:
                (timing if args.timing else run_config)(args, raw, dataset, model, cut)


if __name__ == '__main__':
    main()
