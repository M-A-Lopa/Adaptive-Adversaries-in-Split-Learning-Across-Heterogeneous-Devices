import os
import sys
import importlib
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import defended_engine as E
from defended_engine import DefenceAdapter, ProtectedServer, Config

ALL = frozenset(E.ATTACK_INFO)
RECON = frozenset(E.RECON)
VIEW_SET = RECON | {'property'}
GRAD_SET = frozenset({'label_leakage', 'similarity_label', 'poison_client', 'poison_server'})

VIEW_ONLY = ("this defence only changes what the server observes of the smashed data; it does not change the "
             "gradients, the training, the trained model or its outputs, which this attack works through")


def import_prev(name):
    for mod in (f'defence_runner.prev_defense_runner.{name}', f'defence_runner.{name}'):
        try:
            return importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name not in (mod, mod.rsplit('.', 1)[0], 'defence_runner.prev_defense_runner'):
                raise
    raise ImportError(f"cannot find {name}.py in defence_runner/prev_defense_runner or defence_runner")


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


class R3eLUAdapter(DefenceAdapter):

    name = 'r3elu'
    attacks = ALL
    stage_text = 'training + inference: R3eLU-forward on smashed data, R3eLU-backward on gradients'

    def __init__(self, epsilon=1.0, k_fraction=0.5, clip=10.0, dynamic_budget=True, protect_backward=True):
        self.epsilon, self.k_fraction, self.clip = epsilon, k_fraction, clip
        self.dynamic_budget, self.protect_backward = dynamic_budget, protect_backward

    def build(self):
        from existing_defense.r3elu_defense import R3eLUMechanism, R3eLU
        self.mech = R3eLUMechanism(self.n_features, epsilon=self.epsilon, K=int(self.k_fraction * self.n_features),
                                   C=self.clip, dynamic_budget=self.dynamic_budget,
                                   protect_backward=self.protect_backward, device=self.device)
        self._module = R3eLU(self.mech)

    def view(self, smashed):
        return self.mech.forward_perturb(smashed)

    def view_module(self):
        return self._module

    def wrap_server(self, server):
        return ProtectedServer(server, fwd=self._module,
                               grad_fn=(self.mech.backward_perturb if self.protect_backward else None),
                               end_iter=self.mech.end_iteration)

    def tag(self):
        return f"r3elu_eps{self.epsilon}"


class TriGuardAdapter(DefenceAdapter):

    name = 'triguard'
    attacks = ALL
    stage_text = 'training + inference: TriGuard share-view on smashed data, Laplace backward noise on gradients'

    def __init__(self, share_mode='full_ring', epsilon=1.0, clip=10.0, num_clients=3, backward_noise=True):
        self.share_mode, self.epsilon, self.clip = share_mode, epsilon, clip
        self.num_clients, self.backward_noise = num_clients, backward_noise

    def build(self):
        from all_defences.triguard_defense import TriGuardSL
        self.defence = TriGuardSL(self.n_features, num_clients=self.num_clients, share_mode=self.share_mode,
                                  backward_noise=self.backward_noise, epsilon=self.epsilon, C=self.clip)

    def view(self, smashed):
        return self.defence.server_view(smashed)

    def wrap_server(self, server):
        return self.defence.wrap_server(server)

    def tag(self):
        return f"triguard_{self.share_mode}_eps{self.epsilon:g}"


class PhamDPSLAdapter(DefenceAdapter):

    name = 'pham_dpsl'
    attacks = ALL
    stage_text = 'training + inference: Gaussian DP noise on the smashed data (Pham et al. DP-SL)'

    def __init__(self, epsilon=1.0, delta=1e-5, sensitivity=1.0):
        self.epsilon, self.delta, self.sensitivity = epsilon, delta, sensitivity

    def build(self):
        from existing_defense.pham_dpsl_defense import GaussianDPNoise
        self.noise = GaussianDPNoise(epsilon=self.epsilon, delta=self.delta,
                                     sensitivity=self.sensitivity).to(self.device)

    def view(self, smashed):
        with torch.no_grad():
            return self.noise(smashed)

    def view_module(self):
        return self.noise

    def wrap_server(self, server):
        return ProtectedServer(server, fwd=self.noise)

    def tag(self):
        return f"pham_dpsl_eps{self.epsilon:g}"


class ProtoGuardAdapter(DefenceAdapter):

    name = 'protoguard'
    attacks = VIEW_SET
    not_workable = VIEW_ONLY
    stage_text = 'inference: ProtoGuard prototype-consistency projection of the smashed data'

    def __init__(self, alpha=0.5, calibration_batches=20):
        self.alpha, self.calibration_batches = alpha, calibration_batches
        self.defence = None

    def build(self):
        from existing_defense.protoguard_sl_defense import ProtoGuardSLDefense
        self.defence = ProtoGuardSLDefense(num_classes=Config.NUM_CLASSES, alpha=self.alpha)

    def fit(self, client, loader):
        self.defence.fit(client, _BoundedLoader(loader, self.calibration_batches), self.device)
        print(f"  ProtoGuard calibrated on {self.calibration_batches} batches; classes with a prototype: "
              f"{len(self.defence._proto_classes)}/{Config.NUM_CLASSES}", flush=True)

    def pseudo_labels(self, smashed):
        d = self.defence
        v = d._consistency_vectors(d._flatten(smashed).detach().cpu(), d._proto_matrix)
        return torch.tensor(d._proto_classes, dtype=torch.long)[v.argmax(dim=1)]

    def view(self, smashed):
        if self.defence is None or not self.defence.fitted or self.defence._proto_matrix is None:
            return smashed
        with torch.no_grad():
            return self.defence.protect(smashed, self.pseudo_labels(smashed))

    def tag(self):
        return f"protoguard_a{self.alpha:g}"


class SplitFSSAdapter(DefenceAdapter):

    name = 'splitfss'
    attacks = VIEW_SET
    not_workable = VIEW_ONLY
    stage_text = 'inference: SplitFSS fixed-point secret sharing of the smashed data'

    def __init__(self, party=0, precision_fractional=5):
        self.party, self.precision_fractional = party, precision_fractional

    def build(self):
        from existing_defense.splitfss_defense import SplitFSSDefense
        self.defence = SplitFSSDefense(party=self.party, precision_fractional=self.precision_fractional)

    def view(self, smashed):
        return self.defence.protect(smashed)

    def tag(self):
        return f"splitfss_p{self.party}"


class SplitMLAdapter(DefenceAdapter):

    name = 'splitml'
    attacks = VIEW_SET
    not_workable = VIEW_ONLY
    stage_text = 'inference: SplitML CKKS-encrypted peer view of the smashed data'

    def __init__(self, collusion=False):
        self.collusion = collusion

    def build(self):
        from existing_defense.splitml_defense import SplitMLDefense
        self.defence = SplitMLDefense(collusion=self.collusion)

    def view(self, smashed):
        return self.defence.protect(smashed)

    def tag(self):
        return f"splitml{'_collusion' if self.collusion else ''}"


class PGSLAdapter(DefenceAdapter):

    name = 'pgsl'
    attacks = VIEW_SET
    not_workable = VIEW_ONLY
    stage_text = 'inference: PGSL proximal recovery block on the smashed data'

    def __init__(self, mu=0.55, lambda_reg=0.1, iterations=10):
        self.mu, self.lambda_reg, self.iterations = mu, lambda_reg, iterations

    def build(self):
        from existing_defense.pgsl_defense import PGSLProximalRecoveryBlock
        self.block = PGSLProximalRecoveryBlock(mu=self.mu, lambda_reg=self.lambda_reg,
                                               iterations=self.iterations).to(self.device)
        self.block.eval()

    def view(self, smashed):
        with torch.no_grad():
            return self.block(smashed)

    def view_module(self):
        return self.block

    def tag(self):
        return f"pgsl_mu{self.mu:g}"


class LabelProtectionAdapter(DefenceAdapter):

    name = 'label_protection'
    attacks = GRAD_SET
    not_workable = ("this defence only perturbs the gradient sent back to the client; this attack never reads that "
                    "gradient")
    stage_text = 'training: gradient perturbation at the cut layer (label-protection family)'

    def __init__(self, method='max_norm', **params):
        self.method, self.params = method, params
        from existing_defense.label_protection_defense import LabelProtectionDefense
        self.defence = LabelProtectionDefense(method=self.method, **self.params)

    def wrap_server(self, server):
        d = self.defence
        return ProtectedServer(server, grad_fn=lambda g: d.perturb(g, None))

    def tag(self):
        return f"label_protection_{self.defence.tag()}"


class ResSFLAdapter(DefenceAdapter):

    name = 'ressfl'
    attacks = RECON
    not_workable = ("ResSFL hardens the client's weights against inversion; this attack builds and trains its own "
                    "models, which never receive those weights")
    stage_text = 'training: ResSFL adversarial resistance training of the client (no inference-time transform)'

    def __init__(self, pre_epochs=30, quick=False):
        self.pre_epochs = 2 if quick else pre_epochs
        self._client = None

    def client_for_defence(self, client):
        if self._client is not None:
            return self._client
        import copy
        from all_split_learning.ressfl_split_learning import ResSFLTrainer
        c = E.build_client(self.in_ch).to(self.device)
        s = E.build_server(self.in_ch, Config.NUM_CLASSES).to(self.device)
        tr = ResSFLTrainer(c, s, self.loader, self.loader)
        tr.pretrain_ae(pre_epochs=self.pre_epochs)
        tr.train()
        self._client = copy.deepcopy(c).eval()
        return self._client

    def tag(self):
        return 'ressfl'


POISON_ONLY = ("this defence detects and stops a poisoning client; this attack is not client-side poisoning "
               "(for the server backdoor, the attacker is the server that would run the defence)")


class SafeSplitAdapter(DefenceAdapter):

    name = 'safesplit'
    attacks = frozenset({'poison_client'})
    not_workable = POISON_ONLY
    is_detector = True
    stage_text = 'training: SafeSplit frequency + rotational inspection of the server model, rollback when flagged'

    def _benign_hist(self, ctx, SS):
        path = (f"{Config.SAVE_DIR}/safesplit_benign_{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}"
                f"_{Config.DATASET}{'_quick' if E.QUICK_MODE else ''}.pth")
        if not os.path.exists(path):
            os.makedirs(Config.SAVE_DIR, exist_ok=True)
            c, s = E.build_split(ctx, Config.NUM_CLASSES)
            print(f"  training the clean SafeSplit-monitored model (benign history) -> {path}", flush=True)
            SS.SafeSplitTrainer(c, s, ctx['train_loader'], ctx['test_loader'], ctx['device'], path).train()
        hist = torch.load(path, map_location='cpu').get('safesplit_hist')
        if not hist:
            print("  [warn] no SafeSplit benign history in checkpoint; z-scores start cold", flush=True)
        return hist

    def custom_attack(self, key, ctx):
        SS = import_prev('run_safesplit')
        hist = self._benign_hist(ctx, SS)
        atk = E.new_backdoor(ctx, 'client', f"safesplit_{Config.MODEL_NAME.lower()}")
        defense = SS.make_defense(atk.server_model, ctx['device'], hist)
        n = ctx['S']['bd_epochs']
        st = SS.guarded_epochs(atk, defense, n,
                               run_epoch=lambda: atk.train(ctx['train_loader'], ctx['test_loader'], epochs=1),
                               test_loader=ctx['test_loader'], label='Backdoor(Client)')
        s = atk.summarise()
        return E.make_row(key, self.tag(), self.stage(), s['asr'], s['cda'],
                          f"{n} turns: {st['rolled_back']} rolled back, {st['skipped']} skipped, {st['accepted']} accepted")


class ZorroAdapter(DefenceAdapter):

    name = 'zorro'
    attacks = frozenset({'poison_client'})
    not_workable = POISON_ONLY
    is_detector = True
    stage_text = 'training: ZORRO DCT-band inspection of client updates, ban + rollback to the benign model'

    def __init__(self, k=3, beta=0.7, transform='dct', band='low', metric='l1', pmr=1.0):
        self.args = SimpleNamespace(k=k, beta=beta, transform=transform, band=band, metric=metric,
                                    no_rollback=False, no_commit=False, no_zkp=False, inspect='client')
        self.pmr = pmr

    def custom_attack(self, key, ctx):
        ZR = import_prev('run_zorro')
        atk = E.new_backdoor(ctx, 'client', f"zorro_{Config.MODEL_NAME.lower()}")
        loader = ctx['train_loader']

        def benign_epoch():
            atk.client_model.train(); atk.server_model.train()
            for x, y in loader:
                atk._split_step(x.to(atk.device), y.to(atk.device))

        def malicious_epoch():
            atk.client_model.train(); atk.server_model.train()
            for x, y in loader:
                x, y, _ = atk._poison_batch(x.to(atk.device), y.to(atk.device))
                atk._split_step(x, y)

        defense = ZR.make_defense(self.args, ctx['device'])
        ZR.seed_queue(defense, atk.client_model, atk.server_model, benign_epoch)
        n = ctx['S']['bd_epochs']
        st = ZR.guarded_turns(atk, defense, ZR.make_schedule(n, self.pmr, 0), malicious_epoch=malicious_epoch,
                              benign_epoch=benign_epoch, test_loader=ctx['test_loader'], label='Backdoor(Client)',
                              cheat=False)
        s = atk.summarise()
        note = ', '.join(f"{k} {st[k]:.1f}" if isinstance(st[k], float) else f"{k} {st[k]}"
                         for k in ('poison_present', 'poison_removed', 'PRR', 'BBR', 'skipped_banned') if k in st)
        return E.make_row(key, self.tag(), self.stage(), s['asr'], s['cda'], f"{n} malicious turns; {note}")


class SecureSplitAdapter(DefenceAdapter):

    name = 'securesplit'
    attacks = frozenset({'poison_client'})
    not_workable = POISON_ONLY
    is_detector = True
    stage_text = 'training: SecureSplit projection + majority-vote filtering of poisoned embeddings'

    def __init__(self, target_dim=64, rejection_threshold=0.1):
        self.target_dim, self.rejection_threshold = target_dim, rejection_threshold

    def custom_attack(self, key, ctx):
        SC = import_prev('run_securesplit')
        SC.SS_TARGET_DIM, SC.SS_REJECTION_THRESHOLD = self.target_dim, self.rejection_threshold
        atk = E.new_backdoor(ctx, 'client', f"securesplit_{Config.MODEL_NAME.lower()}")
        defense = SC.make_defense(self.n_features, ctx['device'])
        SC.prefit_defense(defense, atk.client_model, ctx['train_loader'], ctx['device'])
        holder = SC.new_holder()
        saved = SC.install_securesplit(atk, defense, holder, track_poison=True)
        try:
            atk.train(ctx['train_loader'], ctx['test_loader'], epochs=ctx['S']['bd_epochs'])
        finally:
            SC.uninstall_securesplit(atk, saved)
        st = SC.activity_stats(holder)
        s = atk.summarise()
        note = (f"rejected {st['rejection_rate_pct']:.1f}% of samples"
                + (f"; caught {st['poison_recall_pct']:.1f}% of poisoned, falsely rejected "
                   f"{st['benign_false_reject_pct']:.1f}% of benign" if 'poison_recall_pct' in st else ''))
        return E.make_row(key, self.tag(), self.stage(), s['asr'], s['cda'], note)


class SplitGuardAdapter(DefenceAdapter):

    name = 'splitguard'
    attacks = frozenset({'fsha', 'poison_server'})
    not_workable = ("SplitGuard detects a server that manipulates training; this attack does not manipulate "
                    "training, so there is nothing for SplitGuard to detect")
    is_detector = True
    stage_text = 'training: client sends fake-label batches and scores the server gradients (SplitGuard score)'

    def __init__(self, b_fake=64, p_fake=0.1):
        self.b_fake, self.p_fake = b_fake, p_fake
        self._honest = {}

    def _defense(self, SG):
        SG.B_FAKE = self.b_fake
        return SG.make_defense(self.p_fake)

    def _honest_at(self, ctx, SG, est):
        if est not in self._honest:
            from all_split_learning.splitguard_split_learning import SplitGuardTrainer
            SG.set_seed()
            ch, sh = E.build_split(ctx, Config.NUM_CLASSES)
            t = SplitGuardTrainer(ch, sh, ctx['train_loader'], ctx['test_loader'], defense=self._defense(SG),
                                  adv_type='honest', a_estimator=est)
            t.train(epochs=SG.EPOCHS)
            self._honest[est] = t.defense.detections[SG.DETECTION_POLICY]
        return self._honest[est]

    @staticmethod
    def _fsha_ssim(fsha, images):
        was_c, was_d = fsha.client_model.training, fsha.decoder.training
        fsha.client_model.eval(); fsha.decoder.eval()
        with torch.no_grad():
            rec = fsha.decoder(fsha.client_model(images)).clamp(0, 1)
            orig = E.FS.denormalize(images.cpu(), Config.DATASET).to(rec.device)
            ssim = float(np.mean([E.FS.compute_ssim(orig[i:i + 1], rec[i:i + 1]) for i in range(len(images))]))
        fsha.client_model.train(was_c); fsha.decoder.train(was_d)
        return ssim

    def _detect_row(self, key, results, extra_note):
        primary = results[0]
        row = E.base_row(key, self.tag(), self.stage())
        row.update({'metric': 'Detect@batch', 'metric_no_defense': None, 'metric_with_defense': primary['at'],
                    'verdict': primary['verdict'], 'reason': f"[{primary['est']}] {primary['reason']}",
                    'defense_working': {E.DETECTED: 'YES', E.DETECT_PARTIAL: 'PARTIAL',
                                        E.NOT_DETECTED: 'NO'}.get(primary['verdict'], primary['verdict']),
                    'note': (extra_note + ' | ' + '; '.join(f"{r['est']}: {r['verdict']} (flagged at {r['at']}, "
                                                            f"honest flagged at {r['honest']})" for r in results))})
        return row

    def custom_attack(self, key, ctx):
        SG = import_prev('splitguard_run')
        from all_split_learning.splitguard_split_learning import SplitGuardTrainer
        ests = SG.A_ESTIMATOR_S[:1] if ctx['S']['quick'] else SG.A_ESTIMATOR_S
        results, notes = [], []
        for est in ests:
            honest_at = self._honest_at(ctx, SG, est)
            SG.set_seed()
            if key == 'fsha':
                cf, sf = E.build_split(ctx, Config.NUM_CLASSES)
                E.FS.PILOT_MODE = 'clone'
                fsha = E.FS.FSHAAttack(client_model=cf, in_channels=ctx['in_ch'], dataset=Config.DATASET,
                                       pilot_builder=lambda: E.build_client(ctx['in_ch']).to(ctx['device']),
                                       critic_iters=SG.FSHA_CRITIC_ITERS)
                imgs = []
                for x, _ in ctx['train_loader']:
                    imgs.append(x)
                    if sum(len(i) for i in imgs) >= ctx['S']['fsha_eval_images']:
                        break
                images = torch.cat(imgs)[:ctx['S']['fsha_eval_images']].to(fsha.device)
                at_det = {}

                def on_detection(policy, index):
                    if policy == SG.DETECTION_POLICY and not at_det:
                        at_det['ssim'] = self._fsha_ssim(fsha, images)
                t = SplitGuardTrainer(cf, sf, ctx['train_loader'], ctx['test_loader'], defense=self._defense(SG),
                                      adv_type='fsha', stop_policy=SG.STOP_POLICY, a_estimator=est,
                                      server_attack=fsha, public_loader=ctx['test_loader'], on_detection=on_detection)
                t.train(epochs=SG.EPOCHS)
                end_ssim = self._fsha_ssim(fsha, images)
                notes.append(f"{est}: FSHA SSIM {at_det['ssim']:.3f} when flagged, {end_ssim:.3f} at end of run"
                             if 'ssim' in at_det else f"{est}: FSHA SSIM {end_ssim:.3f} at end of run (not flagged)")
            else:
                atk = E.new_backdoor(ctx, 'server', f"splitguard_{Config.MODEL_NAME.lower()}")
                fresh = E.build_client(ctx['in_ch']).to(ctx['device'])
                with torch.no_grad():
                    atk.server_model(fresh(torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=ctx['device'])))
                t = SplitGuardTrainer(fresh, atk.server_model, ctx['train_loader'], ctx['test_loader'],
                                      defense=self._defense(SG), adv_type='honest', stop_policy=SG.STOP_POLICY,
                                      a_estimator=est)
                t.train(epochs=SG.EPOCHS)
                atk.client_model = t.client_model
                cda, asr = atk.evaluate(ctx['test_loader'])
                notes.append(f"{est}: ASR after training {asr:.1f}%, CDA {cda:.1f}%")
            at = t.defense.detections[SG.DETECTION_POLICY]
            v, why = SG.detection_verdict(key, at, honest_at)
            results.append({'est': est, 'at': at, 'honest': honest_at, 'verdict': v, 'reason': why})
        b = E.baseline(key)
        ref = f"attack-phase {E.METRIC_NAME[E.ATTACK_INFO[key][1]]} {float(b['value']):.3f}" if b else ''
        return self._detect_row(key, results, '; '.join(notes) + (f' | {ref}' if ref else ''))


ADAPTERS = {
    'r3elu': R3eLUAdapter,
    'protoguard': ProtoGuardAdapter,
    'splitfss': SplitFSSAdapter,
    'splitml': SplitMLAdapter,
    'pgsl': PGSLAdapter,
    'pham_dpsl': PhamDPSLAdapter,
    'triguard': TriGuardAdapter,
    'label_protection': LabelProtectionAdapter,
    'ressfl': ResSFLAdapter,
    'splitguard': SplitGuardAdapter,
    'zorro': ZorroAdapter,
    'safesplit': SafeSplitAdapter,
    'securesplit': SecureSplitAdapter,
}