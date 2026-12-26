import os
import sys

import numpy as np
import pandas as pd
import torch

from all_defences.triguard_frozen_adapter import TriGuardFrozenAdapter, _ZeroGrad, E, Config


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
import comp_smashed as SM
import comp_backdoor as BD
import comp_pcat_mia as PM


class TriGuardV2Adapter(TriGuardFrozenAdapter):

    name = 'triguard_v2'
    stage_text = ('training + inference: secret-shared smashed data (two non-colluding servers), frozen pretrained '
                  'client (no gradient returned), server weights kept as secret shares (P1), 3-client run with '
                  'per-round averaging of the shared server part filtered by SafeSplit and a private top, '
                  'Februus F2 input purification in the server-backdoor test')

    def __init__(self, share_mode='full_ring', num_clients=3, private_top=1, server_seeds=(0, 1, 2), out_dir=None):
        super().__init__(share_mode=share_mode, num_clients=num_clients)
        self.private_top = int(private_top)
        self.server_seeds = tuple(int(s) for s in server_seeds)
        self.out_dir = out_dir or os.path.join(Config.RESULTS_DIR, 'triguard_v2_all_attacks')

    def tag(self):
        return f"triguard_v2_{self.share_mode}"

    def custom_attack(self, key, ctx):
        self._restore_build_client()
        fn = {'pcat': self._pcat_v2, 'poison_client': self._poison_client_v2,
              'poison_server': self._poison_server_v2}.get(key)
        if fn is not None:
            return fn(ctx)
        return super().custom_attack(key, ctx)

    def _detail_path(self, folder, stem, S):
        d = os.path.join(self.out_dir, folder)
        os.makedirs(d, exist_ok=True)
        suffix = '_quick' if S['quick'] else ''
        return os.path.join(d, f"{stem}_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_{Config.DATASET}{suffix}.csv")

    def _pcat_v2(self, ctx):
        S = ctx['S']
        share = self.share
        atk = PM.CompPCAT(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                          defense_hook=E.train_hook(self), epochs=S['sl_epochs'] or Config.EPOCHS,
                          vanilla_iters=S['pcat_vanilla'], tag=self.tag(),
                          victim_client_fn=lambda c: self.frozen(c),
                          attacker_view_fn=lambda s: SM.NanSafe(SM.share_copy(s, share)))
        r = atk.run()
        return self._row('pcat', r['pcat_stolen_acc'], r['victim_acc'],
                         f"attacking server holds only its secret share of the server weights | independent "
                         f"{r['independent_acc']:.1f}% | vanilla-PCAT {r['vanilla_pcat_stolen_acc']:.1f}% | "
                         f"{E.TRAIN_PATH_NOTE}")

    def _poison_client_v2(self, ctx):
        from all_defences.triguard_defense import TriGuardSL, TriGuardTrainer
        S, dev = ctx['S'], ctx['device']
        K, malicious, rounds, target = self.num_clients, 0, S['bd_epochs'], S['bd_target']
        loaders, _ = BD.shard_loaders(ctx, K, seed=0)
        helper = BD.backdoor_helper(ctx)

        def run(label, defended, attacked):
            CC.set_seed(0)
            c, s = E.build_split(ctx, Config.NUM_CLASSES)
            if defended:
                tr = BD.MultiTrainer(self.frozen(c), s, loaders, dev, Config.LEARNING_RATE, self.private_top,
                                     trainable_client=False, safesplit=True)
                ev = lambda k: tr.evaluate(k, ctx['test_loader'], helper._apply_trigger_eval, target)
            else:
                d = TriGuardSL(self.n_features, num_clients=K, share_mode='plain', backward_noise=False,
                               private_heads=False)
                tr = TriGuardTrainer(d, c, s, loaders, dev, Config.LEARNING_RATE)
                ev = lambda k: BD.eval_base(tr, k, ctx['test_loader'], helper._apply_trigger_eval, target)
            for r in range(rounds):
                tr.train_round(poison_fn=helper._poison_batch if attacked else None, malicious=malicious)
                print(f"    [{label}] round {r + 1}/{rounds}", flush=True)
            res = [ev(k) for k in range(K)]
            honest = [x for k, x in enumerate(res) if k != malicious]
            out = {'asr_honest': float(np.mean([a for _, a in honest])),
                   'acc_honest': float(np.mean([a for a, _ in honest])),
                   'asr_malicious_own': float(res[malicious][1]), 'acc_malicious_own': float(res[malicious][0]),
                   'acc_all_clients': float(np.mean([a for a, _ in res]))}
            for k, (acc_k, asr_k) in enumerate(res):
                out[f'client{k}_acc'], out[f'client{k}_asr'] = float(acc_k), float(asr_k)
            if defended:
                out['safesplit_log'] = ' ; '.join(tr.log)
            print(f"    [{label}] honest ASR {out['asr_honest']:.2f}%  honest acc {out['acc_honest']:.2f}%  "
                  f"malicious own ASR {out['asr_malicious_own']:.2f}%", flush=True)
            return out

        off = run('3 clients, no defence, attack', False, True)
        on = run('3 clients, TriGuard v2, attack', True, True)
        clean_off = run('3 clients, no defence, no attack', False, False)
        clean_on = run('3 clients, TriGuard v2, no attack', True, False)
        shared, private = BD.layer_split(self.private_top)
        b = E.baseline('poison_client')
        v, why, L = E.judge('backdoor', off['asr_honest'], b['floor'], on['asr_honest'])
        rejected_mal = on['safesplit_log'].count('accepted clients [1, 2]')
        note = (f"3 clients (client {malicious} malicious), {rounds} rounds | shared (averaged once per round, "
                f"SafeSplit-filtered): {shared} | private per client: {private} | SafeSplit kept clients 1 and 2 "
                f"(dropped the malicious one) in {rejected_mal}/{rounds} rounds | malicious own ASR "
                f"{on['asr_malicious_own']:.1f}% | no attack: honest acc {clean_on['acc_honest']:.2f}% with "
                f"TriGuard v2 vs {clean_off['acc_honest']:.2f}% without")
        row = self._row('poison_client', on['asr_honest'], on['acc_honest'], note)
        row.update({'metric_no_defense': off['asr_honest'], 'leakage_score': L, 'verdict': v,
                    'reason': f"{why} (judged against the 3-client no-defence run)",
                    'defense_working': {E.SUCCESS: 'YES', E.LENIENT: 'YES (lenient)', E.FAILED: 'NO'}.get(v, v),
                    'accuracy_no_defense': off['acc_honest'], 'accuracy_with_defense': on['acc_honest'],
                    'delta_accuracy': on['acc_honest'] - off['acc_honest']})
        detail = dict(dataset=Config.DATASET, model=Config.MODEL_NAME, cut=Config.CUT_LAYER, rounds=rounds,
                      num_clients=K, malicious=malicious, poison_rate=S['bd_rate'], target=target,
                      private_top=self.private_top, shared_layers=shared, private_layers=private,
                      **{f'attack_off_{k}': v_ for k, v_ in off.items()},
                      **{f'attack_on_{k}': v_ for k, v_ in on.items()},
                      **{f'clean_off_{k}': v_ for k, v_ in clean_off.items()},
                      **{f'clean_on_{k}': v_ for k, v_ in clean_on.items()})
        pd.DataFrame([detail]).to_csv(self._detail_path('client_backdoor_3clients', 'backdoor_3client', S), index=False)
        return row

    def _poison_server_v2(self, ctx):
        S, dev = ctx['S'], ctx['device']
        target = S['bd_target']
        G, glog = BD.februus_inpainter(ctx, [ctx['train_loader']], [0], 'server_backdoor_client_data')
        per = []
        for seed in self.server_seeds:
            out = {'seed': seed}
            for label, defended in (('no defence', False), ('TriGuard v2', True)):
                CC.set_seed(seed)
                atk = BD.new_server_backdoor(ctx, f"triguard_v2_sb_seed{seed}_{'on' if defended else 'off'}")
                plain = atk.server_model
                if defended:
                    self.frozen(atk.client_model)
                    atk.server_model = self._gns(plain, _ZeroGrad())
                atk.plain_server = plain
                print(f"\n  server backdoor | seed {seed} | {label}", flush=True)
                atk.train(ctx['train_loader'], ctx['test_loader'], epochs=S['bd_epochs'])
                r = atk.summarise()
                key = 'on' if defended else 'off'
                out[f'{key}_asr'], out[f'{key}_cda'] = float(r['asr']), float(r['cda'])
                if defended:
                    pur = BD.Februus(G, atk.client_model, plain, 'client_only', ctx['img'])
                    plain.eval()
                    acc, asr = BD.evaluate_fn(lambda x: plain(atk.client_model(x)), ctx['test_loader'], dev,
                                              atk._apply_trigger_eval, target, purifier=pur)
                    plain.train()
                    out['on_februus_asr'], out['on_februus_cda'] = float(asr), float(acc)
            print(f"  seed {seed}: no defence ASR {out['off_asr']:.1f}% | TriGuard v2 without Februus "
                  f"{out['on_asr']:.1f}% | with Februus F2 {out['on_februus_asr']:.1f}% "
                  f"(clean acc {out['on_cda']:.2f}% -> {out['on_februus_cda']:.2f}%)", flush=True)
            per.append(out)
        df = pd.DataFrame(per)
        df.to_csv(self._detail_path('server_backdoor_seeds', 'server_backdoor', S), index=False)
        m = lambda c: float(df[c].mean())
        b = E.baseline('poison_server')
        seeds_txt = '; '.join(f"seed {int(r.seed)}: no defence {r.off_asr:.1f}%, frozen client {r.on_asr:.1f}%, "
                              f"+ Februus F2 {r.on_februus_asr:.1f}%" for r in df.itertuples())
        note = (f"mean over seeds {list(self.server_seeds)}, {S['bd_epochs']} epochs, defence acts only on the real "
                f"client's path (attacker's surrogate trains normally) | {seeds_txt} | clean acc with Februus "
                f"{m('on_februus_cda'):.2f}% vs without {m('on_cda'):.2f}% | same-seed no-defence mean ASR "
                f"{m('off_asr'):.1f}% (benchmark value {E._f(b['value'])}) | {glog}")
        return self._row('poison_server', m('on_februus_asr'), m('on_februus_cda'), note)
