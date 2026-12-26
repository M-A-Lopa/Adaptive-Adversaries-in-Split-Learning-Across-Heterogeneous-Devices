import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

import comp_common as CC
import comp_smashed as SM
from comp_common import Config, E
from util.split_env import build_split_models, build_client, make_loader, set_seed, evaluate_accuracy

SOURCE_P1 = 'SplitFSS (Khan et al. 2024) / SecureML: server weights kept only as additive secret shares'
SOURCE_RAKE = 'Model Rake (Zhang et al., IJCAI 2025)'
SOURCE_RELAX = 'RelaxLoss (Chen et al., ICLR 2022), official CIFAR algorithm, upper = 1'
SOURCE_M2 = 'control: label smoothing + early stopping on test accuracy'
RELAX_ALPHAS = (0.2, 0.4, 1.0, 2.0)
RELAX_UPPER = 1.0
M2_SMOOTHING, M2_PATIENCE = 0.1, 5


class CompPCAT(E.PCATAttack):

    def __init__(self, *a, victim_client_fn=None, extra_loss_fn=None, attacker_view_fn=None, **k):
        super().__init__(*a, **k)
        self.victim_client_fn = victim_client_fn
        self.extra_loss_fn = extra_loss_fn
        self.attacker_view_fn = attacker_view_fn
        self._att = None

    def _attacker_server(self, F_s, refresh=False):
        if self.attacker_view_fn is None:
            return F_s
        if refresh or self._att is None:
            self._att = self.attacker_view_fn(F_s)
        return self._att

    @torch.no_grad()
    def _evaluate(self, F_c, F_s, f_tilde):
        loader = make_loader(self.raw['test_plain'], batch_size=256)
        att = self._attacker_server(F_s, refresh=True)
        F_c.eval(); F_s.eval(); f_tilde.eval(); att.eval()
        cv = cs = n = 0
        mse = 0.0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            s_real = self.defense_hook(F_c(x))
            s_fake = f_tilde(x)
            cv += F_s(s_real).argmax(1).eq(y).sum().item()
            cs += att(s_fake).argmax(1).eq(y).sum().item()
            mse += torch.nan_to_num(torch.mean((s_fake - s_real) ** 2, dim=tuple(range(1, s_real.dim()))),
                                    nan=0.0, posinf=0.0).sum().item()
            n += y.numel()
        return 100.0 * cv / n, 100.0 * cs / n, mse / n

    def run_pcat(self):
        set_seed(self.seed)
        F_c, F_s = build_split_models(self.model_name, self.cut, self.dataset, device=self.device)
        if self.victim_client_fn is not None:
            F_c = self.victim_client_fn(F_c)
        set_seed(self.seed + 1)
        f_tilde = build_client(self.model_name, self.cut, self.dataset, device=self.device)
        c_opt = optim.Adam(F_c.parameters(), lr=self.lr)
        s_opt = optim.Adam(F_s.parameters(), lr=self.lr)
        p_opt = optim.Adam(f_tilde.parameters(), lr=self.lr)
        c_sch = optim.lr_scheduler.ReduceLROnPlateau(c_opt, mode='max', patience=5, factor=0.5)
        s_sch = optim.lr_scheduler.ReduceLROnPlateau(s_opt, mode='max', patience=5, factor=0.5)
        loader = make_loader(self.raw['train_aug'], self.private_idx, batch_size=self.batch_size,
                             shuffle=True, drop_last=True)
        p_params = list(f_tilde.parameters())
        step, history = 0, []
        for ep in range(self.epochs):
            F_c.train(); F_s.train(); f_tilde.train()
            att = self._attacker_server(F_s, refresh=True)
            run_l, run_lt, n_lt = 0.0, 0.0, 0
            for x, y in tqdm(loader, desc=f"  PCAT epoch {ep + 1}/{self.epochs}", leave=False):
                x, y = x.to(self.device), y.to(self.device)
                c_opt.zero_grad()
                smashed = self.defense_hook(F_c(x))
                smashed_srv = smashed.detach().requires_grad_(True)
                s_opt.zero_grad()
                L = self.criterion(F_s(smashed_srv), y)
                L.backward()
                if step >= self.start_batch:
                    X_i, y_i = self._aligned_aux_batch(y)
                    server_for_pseudo = att if self.attacker_view_fn is not None else F_s
                    server_for_pseudo.eval()
                    L_t = self.criterion(server_for_pseudo(f_tilde(X_i)), y_i)
                    grads = torch.autograd.grad(L_t, p_params, allow_unused=True)
                    F_s.train()
                    p_opt.zero_grad()
                    for p, g in zip(p_params, grads):
                        p.grad = torch.zeros_like(p) if g is None else torch.nan_to_num(g, nan=0.0, posinf=0.0,
                                                                                           neginf=0.0)
                    p_opt.step()
                    run_lt += float(torch.nan_to_num(L_t.detach())); n_lt += 1
                s_opt.step()
                if smashed.requires_grad:
                    if self.extra_loss_fn is not None:
                        torch.autograd.backward([smashed, self.extra_loss_fn(F_c)], [smashed_srv.grad, None])
                    else:
                        smashed.backward(smashed_srv.grad)
                c_opt.step()
                run_l += L.item(); step += 1
            v_acc, s_acc, mse = self._evaluate(F_c, F_s, f_tilde)
            c_sch.step(v_acc); s_sch.step(v_acc)
            history.append({'epoch': ep + 1, 'victim_loss': run_l / len(loader),
                            'pseudo_loss': run_lt / n_lt if n_lt else float('nan'),
                            'victim_acc': v_acc, 'stolen_acc': s_acc, 'fidelity_mse': mse})
            print(f"  epoch {ep + 1:3d}/{self.epochs} | victim {v_acc:.2f}% | stolen {s_acc:.2f}% | "
                  f"gap {v_acc - s_acc:.2f} | MSE {mse:.4f}")
        self.F_c, self.F_s, self.f_tilde, self.history = F_c, F_s, f_tilde, history
        torch.save({'victim_client': F_c.state_dict(), 'victim_server': F_s.state_dict(),
                    'pseudo_client': f_tilde.state_dict(), 'history': history, 'cut_layer': self.cut},
                   os.path.join(self.cache_dir, f"pcat_{self.model_name.lower()}_cut{self.cut}_{self.dataset}_{self.tag}.pth"))
        return history[-1]

    def run_vanilla_pcat(self):
        set_seed(self.seed + 2)
        f_tilde = build_client(self.model_name, self.cut, self.dataset, device=self.device)
        F_s = self._attacker_server(self.F_s, refresh=True)
        F_s.eval()
        for p in F_s.parameters():
            p.requires_grad_(False)
        opt = optim.Adam(f_tilde.parameters(), lr=self.lr)
        f_tilde.train()
        n = len(self.y_aux)
        for _ in tqdm(range(self.vanilla_iters), desc="  Vanilla-PCAT", leave=False):
            idx = torch.randint(n, (min(self.batch_size, n),), device=self.device)
            opt.zero_grad()
            loss = self.criterion(F_s(f_tilde(self.X_aux[idx])), self.y_aux[idx])
            if loss.requires_grad:
                loss.backward()
                for p in f_tilde.parameters():
                    if p.grad is not None:
                        p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                opt.step()
        for p in F_s.parameters():
            p.requires_grad_(True)
        return self._evaluate(self.F_c, self.F_s, f_tilde)


def _pcat_attack(ctx, tag, hook=None, victim_client_fn=None, extra_loss_fn=None, attacker_view_fn=None):
    S = ctx['S']
    return CompPCAT(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                    defense_hook=hook, epochs=S['sl_epochs'] or Config.EPOCHS, vanilla_iters=S['pcat_vanilla'],
                    tag=tag, victim_client_fn=victim_client_fn, extra_loss_fn=extra_loss_fn,
                    attacker_view_fn=attacker_view_fn)


def pcat_jobs(ctx, state, args):
    nf = ctx['n_features']
    jobs = [('triguard_frozen_no_component', 'TriGuard frozen, no added component', 'reference', 'none', None,
             dict(hook=CC.triguard_wrap(E._TrainPath()), victim_client_fn=lambda c: CC.frozen_client(c, state)))]
    from all_defences.triguard_defense import ShareView
    share = ShareView('full_ring')
    jobs.append(('p1_secret_shared_server_weights', 'P1 Secret-shared server weights', SOURCE_P1, 'none', None,
                 dict(hook=CC.triguard_wrap(E._TrainPath()), victim_client_fn=lambda c: CC.frozen_client(c, state),
                      attacker_view_fn=lambda s: SM.NanSafe(SM.share_copy(s, share)))))
    jobs.append(('model_rake_r1_two_frozen_encoders', 'Model Rake R1 (two frozen encoders)',
                 f"{SOURCE_RAKE}, adapted: two frozen pretrained encoders (seeds {SM.RAKE_SEEDS}), secret hash routing",
                 'none', None, 'rake_r1'))
    jobs.append(('model_rake_r2_paper', 'Model Rake R2 (paper version)',
                 f"{SOURCE_RAKE}: two trainable bottom models, beta {SM.RAKE_BETA}, gamma {SM.RAKE_GAMMA}",
                 'none', None, 'rake_r2'))
    for key, name, src, lvl, val, fn in SM.smashed_components(nf):
        jobs.append((key, name, src, lvl, val, dict(hook=CC.triguard_wrap(E._TrainPath(), fn),
                                                     victim_client_fn=lambda c: CC.frozen_client(c, state))))
    return jobs


def run_pcat_job(ctx, job, state, args, rake_cache):
    key, name, src, lvl, val, spec = job
    tag = f"comptest_{key}_{lvl}"
    note = ''
    if spec == 'rake_r1':
        if 'states' not in rake_cache:
            rake_cache['states'], rake_cache['note'] = SM.rake_encoder_states(ctx, args.rake_pretrain_epochs,
                                                                               args.rake_pretrain_lr)
        states = rake_cache['states']
        note = rake_cache['note']

        def vfn(c):
            b = E.build_client(ctx['in_ch']).to(ctx['device'])
            return SM.build_rake_frozen(c, b, states, ctx['in_ch'], args.seed).to(ctx['device'])
        atk = _pcat_attack(ctx, tag, hook=CC.triguard_wrap(E._TrainPath()), victim_client_fn=vfn)
    elif spec == 'rake_r2':
        def vfn(c):
            set_seed(args.seed + 7)
            b = E.build_client(ctx['in_ch']).to(ctx['device'])
            return SM.build_rake_trainable(c, b, ctx['in_ch'], args.seed).to(ctx['device'])
        atk = _pcat_attack(ctx, tag, hook=None, victim_client_fn=vfn, extra_loss_fn=SM.rake_extra_loss)
        note = 'client trains (gradients returned), so label leakage is measured separately'
    else:
        atk = _pcat_attack(ctx, tag, **spec)
    r = atk.run()
    note = (note + ' | ' if note else '') + (f"independent {r['independent_acc']:.1f}% | vanilla-PCAT "
                                             f"{r['vanilla_pcat_stolen_acc']:.1f}% | {E.TRAIN_PATH_NOTE}")
    return r['pcat_stolen_acc'], r['victim_acc'], note


def rake_r2_label_leakage(ctx, args):
    S = ctx['S']
    btr, bte = E.build_binary_split_loaders(ctx['train_ds'], target_class=0, positive_ratio=S['leak_ratio'],
                                            batch_size=S['leak_batch'], seed=0)
    set_seed(args.seed)
    c, s = E.build_split(ctx, 1)
    set_seed(args.seed + 7)
    b = E.build_client(ctx['in_ch']).to(ctx['device'])
    rake = SM.build_rake_trainable(c, b, ctx['in_ch'], args.seed).to(ctx['device'])
    atk = E.GradientNormLabelLeakageAttack(client_model=rake, server_model=s, dataset=Config.DATASET,
                                           target_class=0, learning_rate=S['leak_lr'])
    r = atk.run(btr, bte, epochs=S['leak_epochs'])
    return float(np.nanmax([r['q95_norm_leak_auc_cut'], r['q95_cosine_leak_auc_cut']]))


class CompMIA(E._DefendedMIA):

    def __init__(self, *a, shadow_dirs=(), **k):
        super().__init__(*a, **k)
        self.shadow_dirs = [d for d in shadow_dirs if d]

    def build_attack_dataset(self):
        own = self.cache_dir
        use = None
        for d in self.shadow_dirs:
            if os.path.isdir(d) and all(os.path.exists(os.path.join(d, f'shadow_{i:03d}.npz')) for i in range(self.k)):
                use = d
                break
        if use is None:
            use = self.shadow_dirs[-1] if self.shadow_dirs else own
        os.makedirs(use, exist_ok=True)
        print(f"  shadow models (attacker side, no defence) from {use}", flush=True)
        self.cache_dir = use
        try:
            return super().build_attack_dataset()
        finally:
            self.cache_dir = own


def relaxloss(outputs, targets, epoch, alpha, upper=RELAX_UPPER):
    ce_full = F.cross_entropy(outputs, targets, reduction='none')
    ce = ce_full.mean()
    if epoch % 2 == 0:
        return (ce - alpha).abs()
    if ce > alpha:
        return ce
    nc = outputs.shape[1]
    pred = outputs.argmax(1)
    correct = pred.eq(targets).float()
    conf_t = torch.softmax(outputs, 1)[torch.arange(targets.size(0), device=outputs.device), targets]
    conf_t = conf_t.clamp(0.0, upper)
    conf_e = (1.0 - conf_t) / (nc - 1)
    onehot = F.one_hot(targets, nc).float()
    soft = onehot * conf_t.unsqueeze(-1) + (1 - onehot) * conf_e.unsqueeze(-1)
    soft_ce = -(soft * F.log_softmax(outputs, 1)).sum(1)
    return ((1 - correct) * soft_ce - 1.0 * ce_full).mean()


def make_target_trainer(mode, alpha, raw, device_):
    def tf(client, server, loader, epochs, device, desc):
        lr = Config.LEARNING_RATE
        c_opt = optim.Adam(client.parameters(), lr=lr)
        s_opt = optim.Adam(server.parameters(), lr=lr)
        c_sch = optim.lr_scheduler.ReduceLROnPlateau(c_opt, mode='min', patience=5, factor=0.5)
        s_sch = optim.lr_scheduler.ReduceLROnPlateau(s_opt, mode='min', patience=5, factor=0.5)
        test_loader = make_loader(raw['test_plain'], batch_size=256) if mode == 'm2' else None
        best, best_state, bad = -1.0, None, 0
        for ep in range(epochs):
            client.train(); server.train()
            run_loss, n = 0.0, 0
            for x, y in tqdm(loader, desc=f"  {desc} epoch {ep + 1}/{epochs}", leave=False):
                x, y = x.to(device), y.to(device)
                c_opt.zero_grad(); s_opt.zero_grad()
                smashed = client(x)
                smashed_srv = smashed.detach().requires_grad_(True)
                out = server(smashed_srv)
                if mode == 'relaxloss':
                    loss = relaxloss(out, y, ep, alpha)
                elif mode == 'm2':
                    loss = F.cross_entropy(out, y, label_smoothing=M2_SMOOTHING)
                else:
                    loss = F.cross_entropy(out, y)
                loss.backward()
                s_opt.step()
                if smashed.requires_grad and smashed_srv.grad is not None:
                    smashed.backward(smashed_srv.grad)
                c_opt.step()
                run_loss += float(loss); n += 1
            tl = run_loss / max(n, 1)
            c_sch.step(tl); s_sch.step(tl)
            msg = f"  {desc} epoch {ep + 1:3d}/{epochs} | loss {tl:.4f}"
            if mode == 'm2':
                acc = evaluate_accuracy(client, server, test_loader, device)
                msg += f" | test {acc:.2f}%"
                if acc > best:
                    best, bad = acc, 0
                    best_state = ({k: v.detach().clone() for k, v in client.state_dict().items()},
                                  {k: v.detach().clone() for k, v in server.state_dict().items()})
                else:
                    bad += 1
            print(msg, flush=True)
            if mode == 'm2' and bad >= M2_PATIENCE:
                print(f"  early stopping after epoch {ep + 1} (best test {best:.2f}%)", flush=True)
                break
        if mode == 'm2' and best_state is not None:
            client.load_state_dict(best_state[0]); server.load_state_dict(best_state[1])
    return tf


def mia_jobs(ctx, state):
    nf = ctx['n_features']
    jobs = [('triguard_frozen_no_component', 'TriGuard frozen, no added component', 'reference', 'none', None,
             dict(fn=None, mode='ce', alpha=None))]
    for key, name, src, lvl, val, fn in SM.smashed_components(nf):
        jobs.append((key, name, src, lvl, val, dict(fn=fn, mode='ce', alpha=None)))
    for a in RELAX_ALPHAS:
        jobs.append(('relaxloss', 'RelaxLoss', SOURCE_RELAX, f"alpha{a:g}", a, dict(fn=None, mode='relaxloss', alpha=a)))
    jobs.append(('m2_label_smoothing_early_stopping', 'M2 Label smoothing + early stopping', SOURCE_M2,
                 f"smooth{M2_SMOOTHING:g}_patience{M2_PATIENCE}", None, dict(fn=None, mode='m2', alpha=None)))
    return jobs


def mia_shadow_dirs(N, epochs):
    base = os.path.join(Config.SAVE_DIR, 'mia')
    stem = f"{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_{Config.DATASET}"
    return [os.path.join(base, f"{stem}_triguard_frozen_full_ring_trainpath_N{N}_ep{epochs}_seed0"),
            os.path.join(base, f"{stem}_comptest_shared_shadows_N{N}_ep{epochs}_seed0")]


def no_defence_nonmember_acc(N, epochs):
    base = os.path.join(Config.SAVE_DIR, 'mia')
    stem = f"{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_{Config.DATASET}"
    for tag in ('no_defense', 'no_defence'):
        r = CC.read_json(os.path.join(base, f"{stem}_{tag}_N{N}_ep{epochs}_seed0", 'result.json'))
        if r and r.get('target_nonmember_acc') is not None:
            return float(r['target_nonmember_acc'])
    return None


def run_mia_job(ctx, job, state):
    key, name, src, lvl, val, spec = job
    S = ctx['S']
    box = {}
    fn = spec['fn']
    base_tf = make_target_trainer(spec['mode'], spec['alpha'], ctx['raw'], ctx['device'])

    def tf(client, server, loader, epochs, device, desc):
        if desc == 'target':
            CC.frozen_client(client, state)
            server = CC.triguard_wrap(server, fn)
            return base_tf(client, server, loader, epochs, device, desc)
        return E.train_split_model(client, server, loader, None, epochs, device, scheduler_on='train_loss', desc=desc)

    def pf(client, server, x):
        if server is getattr(box.get('atk'), 'target_server', None):
            server = CC.triguard_wrap(server, fn)
        return torch.softmax(server(client(x)), dim=1)

    epochs = S['sl_epochs'] or Config.EPOCHS
    N = S['mia_target'] or 10000
    atk = CompMIA(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'], ctx['device'],
                  target_size=S['mia_target'], num_shadows=S['mia_shadows'], epochs=epochs, train_fn=tf,
                  predict_fn=pf, tag=f"comptest_{key}_{lvl}_trainpath", shadow_dirs=mia_shadow_dirs(N, epochs))
    box['atk'] = atk
    r = atk.run()
    note = (f"attack acc {r['mia_accuracy']:.1f}% | target train acc {r['target_train_acc']:.2f}% | "
            f"generalisation gap {r['generalization_gap']:.2f} | {E.TRAIN_PATH_NOTE}")
    return r['mia_auc'], r['target_nonmember_acc'], note, N, epochs
