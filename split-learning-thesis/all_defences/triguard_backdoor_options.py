import os
import re
import sys
import time

import numpy as np


def _ablation_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.exists(os.path.join(d, 'config.py')):
            return os.path.join(d, 'ablation')
        parent = os.path.dirname(d)
        if parent == d:
            raise ImportError("project folder (with config.py) not found")
        d = parent


if _ablation_dir() not in sys.path:
    sys.path.insert(0, _ablation_dir())

import comp_common as CC
import comp_backdoor as BD
from comp_common import Config, E
from all_defences.triguard_defense import TriGuardSL, TriGuardTrainer
from util import threshold_rule as TR

K, MALICIOUS = 3, 0

OPTIONS = {
    'A': dict(name='Private top 4, SafeSplit off', private_top=4, safesplit=False,
              source='SplitML private-layer idea (per-round averaged middle + private top), no detection step'),
    'B': dict(name='Private top 1 + SafeSplit', private_top=1, safesplit=True,
              source='SplitML private-layer idea + SafeSplit filtering of the averaged middle (TriGuard v2 setting)'),
    'C': dict(name='Private top 4, at least 1 server layer shared, SafeSplit off', private_top=4, min_shared=1,
              safesplit=False,
              source='SplitML private-layer idea (per-round averaged middle + private top), private top capped so '
                     'the lowest server layer is always shared, no detection step'),
}


def server_layer_names():
    return [f"conv block {Config.CUT_LAYER + 1 + i}" for i in range(5 - Config.CUT_LAYER)] + ['fc hidden', 'fc out']


def effective_private_top(requested, min_shared=0):
    return max(0, min(int(requested), len(server_layer_names()) - int(min_shared)))


def layer_split(p):
    names = server_layer_names()
    p = min(int(p), len(names))
    shared, private = names[:len(names) - p], names[len(names) - p:]
    return ('; '.join(shared) if shared else 'none'), ('; '.join(private) if private else 'none')


def _summarise(results):
    honest = [r for k, r in enumerate(results) if k != MALICIOUS]
    return {'asr_honest': float(np.mean([a for _, a in honest])),
            'acc_honest': float(np.mean([c for c, _ in honest])),
            'asr_malicious_own': float(results[MALICIOUS][1]),
            'acc_malicious_own': float(results[MALICIOUS][0])}


def _excluded_rounds(log):
    lists = re.findall(r'accepted clients \[([^\]]*)\]', log or '')
    excl = sum(1 for a in lists if str(MALICIOUS) not in [x.strip() for x in a.split(',') if x.strip()])
    return excl, len(lists)


class BackdoorContext:

    def __init__(self, ctx):
        self.ctx = ctx
        self.state = CC.encoder_state(ctx['device'])
        self.loaders, _ = BD.shard_loaders(ctx, K, seed=0)
        self.helper = BD.backdoor_helper(ctx)
        self.target = ctx['S']['bd_target']
        self.rounds = ctx['S']['bd_epochs']

    def _train(self, tr, attacked, label):
        for r in range(self.rounds):
            tr.train_round(poison_fn=self.helper._poison_batch if attacked else None, malicious=MALICIOUS)
            print(f"    [{label}] round {r + 1}/{self.rounds}", flush=True)

    def run_no_defence(self, seed, attacked):
        CC.set_seed(seed)
        c, s = E.build_split(self.ctx, Config.NUM_CLASSES)
        d = TriGuardSL(self.ctx['n_features'], num_clients=K, share_mode='plain', backward_noise=False,
                       private_heads=False)
        tr = TriGuardTrainer(d, c, s, self.loaders, self.ctx['device'], Config.LEARNING_RATE)
        label = f"seed {seed} | no defence | {'attack' if attacked else 'no attack'}"
        self._train(tr, attacked, label)
        res = [BD.eval_base(tr, k, self.ctx['test_loader'], self.helper._apply_trigger_eval, self.target)
               for k in range(K)]
        out = _summarise(res)
        print(f"    [{label}] honest ASR {out['asr_honest']:.2f}%  honest acc {out['acc_honest']:.2f}%", flush=True)
        return out

    def run_option(self, option, seed, attacked):
        spec = OPTIONS[option]
        p = effective_private_top(spec['private_top'], spec.get('min_shared', 0))
        CC.set_seed(seed)
        c, s = E.build_split(self.ctx, Config.NUM_CLASSES)
        tr = BD.MultiTrainer(CC.frozen_client(c, self.state), s, self.loaders, self.ctx['device'],
                             Config.LEARNING_RATE, p, trainable_client=False, safesplit=spec['safesplit'])
        label = f"seed {seed} | option {option} ({spec['name']}) | {'attack' if attacked else 'no attack'}"
        self._train(tr, attacked, label)
        res = [tr.evaluate(k, self.ctx['test_loader'], self.helper._apply_trigger_eval, self.target) for k in range(K)]
        out = _summarise(res)
        log = ' ; '.join(tr.log)
        out['safesplit_log'] = log
        out['safesplit_excluded_rounds'], out['safesplit_logged_rounds'] = _excluded_rounds(log)
        print(f"    [{label}] honest ASR {out['asr_honest']:.2f}%  honest acc {out['acc_honest']:.2f}%  "
              f"malicious own ASR {out['asr_malicious_own']:.2f}%", flush=True)
        return out


def judge(no_def_asr, value):
    b = E.baseline('poison_client')
    floor = CC.fnum(b['floor'])
    nd = CC.fnum(no_def_asr)
    gap = TR.MIN_GAP['asr']
    if nd is None or floor is None or nd - floor < gap:
        why = (f"attack did not work without a defence for this seed: honest ASR {nd:.1f}% is less than {gap:g} "
               f"points above the floor {floor:.1f}%, so there is nothing to defend") if nd is not None and floor is not None \
            else "no-defence ASR or floor unavailable"
        return E.NOT_APPLICABLE, why, None, floor
    v, why, L = E.judge('backdoor', nd, floor, value)
    return v, why, L, floor
