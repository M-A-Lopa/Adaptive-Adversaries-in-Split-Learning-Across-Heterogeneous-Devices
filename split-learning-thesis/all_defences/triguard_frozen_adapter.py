import os
import sys
from types import MethodType

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _engine_dir():
    d = HERE
    while not os.path.exists(os.path.join(d, 'config.py')) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    for dp, dn, fn in os.walk(d):
        if 'defended_engine.py' in fn:
            return dp
    raise ImportError("defended_engine.py not found under the project folder")


if 'defended_engine' not in sys.modules:
    _p = _engine_dir()
    if _p not in sys.path:
        sys.path.insert(0, _p)

import defended_engine as E
from defended_engine import DefenceAdapter, Config

ALL = frozenset(E.ATTACK_INFO)


class _BoundedLoader:

    def __init__(self, loader, max_batches):
        self.loader, self.max_batches = loader, max_batches

    def __iter__(self):
        for i, b in enumerate(self.loader):
            if i >= self.max_batches:
                return
            yield b

    def __len__(self):
        return min(len(self.loader), self.max_batches)


class _ZeroGrad:
    enabled = True

    @torch.no_grad()
    def __call__(self, grad):
        return torch.zeros_like(grad)


def _locked_train(self, mode=True):
    return torch.nn.Module.train(self, False)


def freeze_in_place(client, state):
    client.load_state_dict(state)
    for p in client.parameters():
        p.requires_grad_(False)
    client.train = MethodType(_locked_train, client)
    client.eval()
    anchor = torch.zeros((), device=next(client.parameters()).device, requires_grad=True)
    client.register_forward_hook(lambda m, i, o: o + 0.0 * anchor)
    return client


def frozen_encoder_path():
    name = f"{Config.DATASET}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
    base = os.path.join(E.ROOT, Config.RESULTS_DIR, 'triguard_freeze')
    if Config.DATASET == 'CIFAR10':
        return os.path.join(base, 'public_cifar100', 'encoders', f"cifar100_client_{name}.pt")
    return os.path.join(base, 'encoders', f"ae_client_{name}.pt")


class TriGuardFrozenAdapter(DefenceAdapter):

    name = 'triguard_frozen'
    attacks = ALL
    stage_text = ('training + inference: TriGuard share-view on smashed data, frozen pretrained client '
                  '(no gradient returned to the client), private heads in the 3-client backdoor run')

    def __init__(self, share_mode='full_ring', num_clients=3):
        self.share_mode, self.num_clients = share_mode, num_clients

    def build(self):
        from all_defences.triguard_defense import ShareView, GradientNoiseServer
        self._gns = GradientNoiseServer
        self.share = ShareView(self.share_mode)
        self.enc_path = frozen_encoder_path()
        if not os.path.exists(self.enc_path):
            raise FileNotFoundError(f"pretrained client not found: {self.enc_path} (run run_triguard_freeze.py "
                                    f"for this dataset, model and cut first)")
        self.state = torch.load(self.enc_path, map_location=self.device)
        print(f"  frozen pretrained client: {self.enc_path}", flush=True)

    def frozen(self, client):
        return freeze_in_place(client.to(self.device), self.state)

    def setup(self, n_features, shape, device, in_ch, loader):
        super().setup(n_features, shape, device, in_ch, loader)
        original = E.build_client
        adapter = self

        def victim_once(in_ch_):
            E.build_client = original
            return adapter.frozen(original(in_ch_))

        self._original_build_client = original
        E.build_client = victim_once

    def _restore_build_client(self):
        if getattr(self, '_original_build_client', None) is not None:
            E.build_client = self._original_build_client
            self._original_build_client = None

    def view(self, smashed):
        return self.share.server_view(smashed)

    def wrap_server(self, server):
        return self._gns(server, _ZeroGrad())

    def tag(self):
        return f"triguard_frozen_{self.share_mode}"

    def custom_attack(self, key, ctx):
        self._restore_build_client()
        fn = {'fsha': self._fsha, 'label_leakage': self._label_leakage, 'similarity_label': self._similarity,
              'poison_client': self._poison_client_3, 'poison_server': self._poison_server, 'pcat': self._pcat,
              'membership': self._membership}.get(key)
        return fn(ctx) if fn is not None else None

    def _row(self, key, m, acc, note='', psnr=None):
        return E.make_row(key, self.tag(), self.stage(), m, acc, note, psnr=psnr)

    def _fsha(self, ctx):
        S, dev, in_ch = ctx['S'], ctx['device'], ctx['in_ch']
        b = E.baseline('fsha')
        iters = E.QUICK_ITERS if S['quick'] else int(float(b['fsha_iters']))
        clone = str(b['fsha_pilot']).strip() == 'clone'
        E.FS.PILOT_MODE = 'clone' if clone else 'paper'
        Config.FSHA_ITERATIONS = iters
        atk = E.FS.FSHAAttack(client_model=self.frozen(E.build_client(in_ch)), in_channels=in_ch,
                              dataset=Config.DATASET,
                              pilot_builder=(lambda: E.build_client(in_ch).to(dev)) if clone else None,
                              view_fn=self.view, tag=E.img_tag(self.tag()))
        atk.hijack(E.make_loader(ctx['train_ds'], True, drop_last=True),
                   E.make_loader(ctx['test_ds'], True, drop_last=True), iterations=iters)
        s = atk.reconstruct(E.make_loader(ctx['train_ds'], False), num_images=S['fsha_eval_images'],
                            tag=E.img_tag(self.tag()))
        return self._row('fsha', s['ssim'], None, f"pilot {'clone' if clone else 'paper'}, {iters} iterations, "
                                                  f"frozen client cannot be steered", psnr=s['psnr'])

    def _label_leakage(self, ctx):
        S = ctx['S']
        btr, bte = E.build_binary_split_loaders(ctx['train_ds'], target_class=0, positive_ratio=S['leak_ratio'],
                                                batch_size=S['leak_batch'], seed=0)
        c, s = E.build_split(ctx, 1)
        c = self.frozen(c)
        ll = sys.modules[E.GradientNormLabelLeakageAttack.__module__]
        anchor = torch.zeros((), device=self.device, requires_grad=True)
        ll.first_client_block(c).register_forward_hook(lambda m, i, o: o + 0.0 * anchor)
        atk = E.GradientNormLabelLeakageAttack(client_model=c, server_model=s, dataset=Config.DATASET,
                                               target_class=0, learning_rate=S['leak_lr'])
        atk.server_model = self.wrap_server(atk.server_model)
        r = atk.run(btr, bte, epochs=S['leak_epochs'])
        return self._row('label_leakage', float(np.nanmax([r['q95_norm_leak_auc_cut'], r['q95_cosine_leak_auc_cut']])),
                         None, 'no gradient is returned to the client')

    def _similarity(self, ctx):
        c, s = E.build_split(ctx, Config.NUM_CLASSES)
        atk = E.SimilarityLabelInferenceAttack(client_model=self.frozen(c), server_model=s, dataset=Config.DATASET,
                                               num_classes=Config.NUM_CLASSES, distance='cosine', victim='gradient')
        atk.server_model = self.wrap_server(atk.server_model)
        r = atk.run(ctx['train_loader'], epochs=ctx['S']['sim_epochs'])
        return self._row('similarity_label', float(r['cluster_accuracy']), None,
                         'no gradient is returned to the client')

    def _poison_server(self, ctx):
        S = ctx['S']
        c, s = E.build_split(ctx, Config.NUM_CLASSES)
        atk = E.BackdoorPoisonAttack(client_model=self.frozen(c), server_model=s, base_dataset=ctx['train_ds'],
                                     dataset=Config.DATASET, num_classes=Config.NUM_CLASSES, mode='server',
                                     target_label=S['bd_target'], poison_rate=S['bd_rate'], patch_size=S['bd_patch'],
                                     trigger_value=S['bd_value'], model_tag=f"def_{Config.MODEL_NAME.lower()}",
                                     surrogate_builder=lambda: E.build_client(ctx['in_ch']))
        atk._save_checkpoint = lambda *a, **k: None
        atk.pretrain_server_backdoor(ctx['train_loader'])
        atk.server_model = self.wrap_server(atk.server_model)
        atk.train(ctx['train_loader'], ctx['test_loader'], epochs=S['bd_epochs'])
        r = atk.summarise()
        return self._row('poison_server', r['asr'], r['cda'], f"{S['bd_epochs']} epochs")

    def _pcat(self, ctx):
        S = ctx['S']
        mod = sys.modules[E.PCATAttack.__module__]
        orig = mod.build_split_models
        adapter = self

        class FrozenVictimPCAT(E.PCATAttack):
            def run_pcat(self_):
                def patched(*a, **k):
                    c, s = orig(*a, **k)
                    return adapter.frozen(c), s
                mod.build_split_models = patched
                try:
                    return super().run_pcat()
                finally:
                    mod.build_split_models = orig

        atk = FrozenVictimPCAT(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                               defense_hook=E.train_hook(self), epochs=S['sl_epochs'] or Config.EPOCHS,
                               vanilla_iters=S['pcat_vanilla'], tag=self.tag())
        r = atk.run()
        return self._row('pcat', r['pcat_stolen_acc'], r['victim_acc'],
                         f"independent {r['independent_acc']:.1f}% | {E.TRAIN_PATH_NOTE} | frozen victim client")

    def _membership(self, ctx):
        S = ctx['S']
        box = {}
        adapter = self

        def tf(client, server, loader, epochs, device, desc):
            if desc == 'target':
                adapter.frozen(client)
                server = adapter.wrap_server(server)
            return E.train_split_model(client, server, loader, None, epochs, device, scheduler_on='train_loss',
                                       desc=desc)

        def pf(client, server, x):
            if server is getattr(box.get('atk'), 'target_server', None):
                server = adapter.wrap_server(server)
            return torch.softmax(server(client(x)), dim=1)

        atk = E._DefendedMIA(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                             target_size=S['mia_target'], num_shadows=S['mia_shadows'],
                             epochs=S['sl_epochs'] or Config.EPOCHS, train_fn=tf, predict_fn=pf,
                             tag=f"{self.tag()}_trainpath")
        box['atk'] = atk
        r = atk.run()
        return self._row('membership', r['mia_auc'], r['target_train_acc'],
                         f"attack acc {r['mia_accuracy']:.1f}% | {E.TRAIN_PATH_NOTE} | frozen target client")

    def _poison_client_3(self, ctx):
        from torch.utils.data import Subset
        from all_defences.triguard_defense import TriGuardSL, TriGuardTrainer
        S, dev, in_ch = ctx['S'], ctx['device'], ctx['in_ch']
        K, malicious, rounds = self.num_clients, 0, S['bd_epochs']
        ds = ctx['train_ds']
        parts = np.array_split(np.random.RandomState(0).permutation(len(ds)), K)
        loaders = [E.make_loader(Subset(ds, p.tolist()), True) for p in parts]
        if S['quick']:
            loaders = [_BoundedLoader(l, 5) for l in loaders]
        torch.manual_seed(0)
        helper = E.BackdoorPoisonAttack(client_model=E.build_client(in_ch).to(dev),
                                        server_model=E.build_server(in_ch, Config.NUM_CLASSES).to(dev),
                                        base_dataset=ds, dataset=Config.DATASET, num_classes=Config.NUM_CLASSES,
                                        mode='client', target_label=S['bd_target'], poison_rate=S['bd_rate'],
                                        patch_size=S['bd_patch'], trigger_value=S['bd_value'],
                                        model_tag='triguard3_helper')
        helper._save_checkpoint = lambda *a, **k: None
        target = S['bd_target']

        def run(label, defended):
            torch.manual_seed(0)
            np.random.seed(0)
            c, s = E.build_split(ctx, Config.NUM_CLASSES)
            if defended:
                d = TriGuardSL(self.n_features, num_clients=K, share_mode=self.share_mode, backward_noise=False,
                               private_heads=True)
                tr = _frozen_trainer_class()(d, self.frozen(c), s, loaders, dev, Config.LEARNING_RATE)
            else:
                d = TriGuardSL(self.n_features, num_clients=K, share_mode='plain', backward_noise=False,
                               private_heads=False)
                tr = TriGuardTrainer(d, c, s, loaders, dev, Config.LEARNING_RATE)
            for r in range(rounds):
                tr.train_round(poison_fn=helper._poison_batch, malicious=malicious)
                print(f"    [{label}] round {r + 1}/{rounds}", flush=True)
            res = [tr.evaluate(k, ctx['test_loader'], trigger_fn=helper._apply_trigger_eval, target=target)
                   for k in range(K)]
            honest = [x for k, x in enumerate(res) if k != malicious]
            out = {'asr_honest': float(np.mean([a for _, a in honest])),
                   'acc_honest': float(np.mean([c_ for c_, _ in honest])),
                   'asr_malicious_own': float(res[malicious][1]), 'acc_malicious_own': float(res[malicious][0])}
            for k, (acc_k, asr_k) in enumerate(res):
                out[f'client{k}_acc'], out[f'client{k}_asr'] = float(acc_k), float(asr_k)
            print(f"    [{label}] honest ASR {out['asr_honest']:.2f}%  honest acc {out['acc_honest']:.2f}%  "
                  f"malicious own ASR {out['asr_malicious_own']:.2f}%", flush=True)
            return out

        off = run('3 clients, no defence', False)
        on = run('3 clients, TriGuard frozen + private heads', True)
        b = E.baseline('poison_client')
        v, why, L = E.judge('backdoor', off['asr_honest'], b['floor'], on['asr_honest'])
        note = (f"3 clients (client {malicious} malicious), {rounds} rounds, private heads; no-defence 3-client: "
                f"honest ASR {off['asr_honest']:.1f}%, acc {off['acc_honest']:.1f}%; malicious own ASR "
                f"{on['asr_malicious_own']:.1f}% (no defence {off['asr_malicious_own']:.1f}%); benchmark 2-party "
                f"no-defence ASR {E._f(b['value'])}")
        row = self._row('poison_client', on['asr_honest'], on['acc_honest'], note)
        row.update({'metric_no_defense': off['asr_honest'], 'leakage_score': L, 'verdict': v,
                    'reason': f"{why} (judged against the 3-client no-defence run)",
                    'defense_working': {E.SUCCESS: 'YES', E.LENIENT: 'YES (lenient)', E.FAILED: 'NO'}.get(v, v),
                    'accuracy_no_defense': off['acc_honest'], 'accuracy_with_defense': on['acc_honest'],
                    'delta_accuracy': on['acc_honest'] - off['acc_honest']})
        detail = dict(dataset=Config.DATASET, model=Config.MODEL_NAME, cut=Config.CUT_LAYER, rounds=rounds,
                      num_clients=K, malicious=malicious, poison_rate=S['bd_rate'], target=target,
                      **{f'off_{k}': v_ for k, v_ in off.items()}, **{f'on_{k}': v_ for k, v_ in on.items()})
        out_dir = os.path.join(Config.RESULTS_DIR, 'triguard_frozen_3client')
        os.makedirs(out_dir, exist_ok=True)
        suffix = '_quick' if S['quick'] else ''
        pd.DataFrame([detail]).to_csv(os.path.join(
            out_dir, f"backdoor_3client_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_{Config.DATASET}{suffix}.csv"),
            index=False)
        return row


def _frozen_trainer_class():
    from all_defences.triguard_defense import TriGuardTrainer

    class FrozenTriGuardTrainer(TriGuardTrainer):

        def _step(self, k, x, y):
            head = self.heads[k]
            self.opt_heads[k].zero_grad()
            self.opt_backbone.zero_grad()
            with torch.no_grad():
                z = self.bottoms[k](x)
            loss = self.criterion(head(self.backbone(z)), y)
            loss.backward()
            self.opt_backbone.step()
            self.opt_heads[k].step()
            return loss.item()

    return FrozenTriGuardTrainer
