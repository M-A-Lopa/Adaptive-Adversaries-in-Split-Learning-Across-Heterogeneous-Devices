import os
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct
from torch.utils.data import Subset

import comp_common as CC
import comp_smashed as SM
from comp_common import Config, E
from all_defences.triguard_defense import TriGuardSL, TriGuardTrainer, fedavg, GradientNoiseServer, BackwardLaplace
import all_attacks.backdoor_poison_attack as BPA

SOURCE_FIX1 = 'SplitML idea adapted: frozen client, server middle averaged once per round, private top per client'
SOURCE_FIX2 = 'SplitML (full): trainable client averaged once per round, private top per client'
SOURCE_SAFESPLIT = 'SafeSplit (Rieger et al., NDSS 2025): DCT frequency + rotational distance, rollback'
SOURCE_FEBRUUS = 'Februus (Doan et al., ACSAC 2020): locate trigger, cut it out, inpaint, classify'
SOURCE_ABL = 'ABL (Li et al., NeurIPS 2021): LGA isolation, 1% lowest-loss samples, unlearning'
SOURCE_CLIP = 'Update clipping (Sun et al. 2019): shared-part update clipped to the median size'
SAFESPLIT_WINDOW = 3
SAFESPLIT_LOW_FREQ = 0.1
ABL_ISO_RATIO, ABL_GAMMA, ABL_ISO_ROUNDS, ABL_UNLEARN_EPOCHS, ABL_UNLEARN_LR = 0.01, 0.5, 2, 20, 5e-4
FEB_THRESHOLD, FEB_MAX_AREA = 0.7, 0.25
FEB_EPOCHS, FEB_LR, FEB_ADV = 10, 2e-4, 0.001


def server_units(server):
    blocks = list(server.server_layers.children())
    fc = list(server.fc.children())
    units = blocks + [nn.Sequential(*fc[:-1]), fc[-1]]
    names = [f"conv block {Config.CUT_LAYER + 1 + i}" for i in range(len(blocks))] + ['fc hidden', 'fc out']
    return units, names


def unit_count():
    return (5 - Config.CUT_LAYER) + 2


def layer_split(p):
    names = [f"conv block {Config.CUT_LAYER + 1 + i}" for i in range(5 - Config.CUT_LAYER)] + ['fc hidden', 'fc out']
    U = len(names)
    shared, private = names[:U - p], names[U - p:]
    return '; '.join(shared) if shared else 'none', '; '.join(private) if private else 'none'


def shard_loaders(ctx, K, seed=0):
    ds = ctx['train_ds']
    parts = np.array_split(np.random.RandomState(seed).permutation(len(ds)), K)
    loaders = [E.make_loader(Subset(ds, p.tolist()), True) for p in parts]
    if ctx['S']['quick']:
        loaders = [FA_Bounded(l, 5) for l in loaders]
    return loaders, parts


class FA_Bounded:

    def __init__(self, loader, n):
        self.loader, self.n = loader, n

    def __iter__(self):
        for i, b in enumerate(self.loader):
            if i >= self.n:
                return
            yield b

    def __len__(self):
        return min(len(self.loader), self.n)


def backdoor_helper(ctx):
    S = ctx['S']
    torch.manual_seed(0)
    h = E.BackdoorPoisonAttack(client_model=E.build_client(ctx['in_ch']).to(ctx['device']),
                               server_model=E.build_server(ctx['in_ch'], Config.NUM_CLASSES).to(ctx['device']),
                               base_dataset=ctx['train_ds'], dataset=Config.DATASET, num_classes=Config.NUM_CLASSES,
                               mode='client', target_label=S['bd_target'], poison_rate=S['bd_rate'],
                               patch_size=S['bd_patch'], trigger_value=S['bd_value'], model_tag='comptest_helper')
    h._save_checkpoint = lambda *a, **k: None
    return h


@torch.no_grad()
def evaluate_fn(forward, loader, device, trigger_fn=None, target=None, purifier=None):
    correct = total = hit = trig = 0
    for b in loader:
        x, y = b[0].to(device), b[1].to(device)
        xin = purifier(x) if purifier is not None else x
        correct += forward(xin).argmax(1).eq(y).sum().item()
        total += y.size(0)
        if trigger_fn is not None:
            rows = y != target
            if rows.any():
                xt = trigger_fn(x[rows])
                xt = purifier(xt) if purifier is not None else xt
                hit += forward(xt).argmax(1).eq(target).sum().item()
                trig += int(rows.sum())
    return 100.0 * correct / max(total, 1), (100.0 * hit / max(trig, 1) if trigger_fn is not None else None)


def flat_params(modules):
    return torch.cat([p.detach().reshape(-1) for m in modules for p in m.parameters()])


def weight_tensors(modules):
    return [p.detach() for m in modules for n, p in m.named_parameters() if 'weight' in n]


def dct_low(t, ratio=SAFESPLIT_LOW_FREQ):
    a = t.detach().float().cpu().numpy().reshape(-1)
    side = int(np.ceil(np.sqrt(a.size)))
    pad = np.zeros(side * side, dtype=np.float64)
    pad[:a.size] = a
    d = dct(dct(pad.reshape(side, side), axis=0, norm='ortho'), axis=1, norm='ortho')
    k = max(1, int(side * ratio))
    return d[:k, :k].reshape(-1)


def safesplit_vectors(before, after):
    freq = np.concatenate([dct_low(a - b) for a, b in zip(after, before)])
    rot = torch.cat([(torch.atan(a) - torch.atan(b)).reshape(-1) for a, b in zip(after, before)]) / (2 * np.pi)
    return freq, rot.cpu().numpy()


def safesplit_benign(window):
    n = len(window)
    keep = n // 2 + 1
    benign = None
    for j in range(2):
        vecs = [w[j] for w in window]
        scores = []
        for i in range(n):
            d = sorted(float(np.linalg.norm(vecs[i] - vecs[o])) for o in range(n) if o != i)
            scores.append(sum(d[:min(keep, len(d))]))
        low = set(np.argsort(scores)[:keep].tolist())
        benign = low if benign is None else benign & low
    return benign


class MultiTrainer:

    def __init__(self, client, server, loaders, device, lr, private_units, trainable_client, safesplit=False):
        self.device, self.K, self.loaders = device, len(loaders), loaders
        units, self.names = server_units(server)
        U = len(units)
        self.p = int(private_units)
        self.shared_idx = list(range(0, U - self.p))
        self.units = [nn.ModuleList([copy.deepcopy(u) for u in units]).to(device) for _ in range(self.K)]
        self.trainable = trainable_client
        self.clients = [copy.deepcopy(client) for _ in range(self.K)] if trainable_client else [client] * self.K
        self.opts = []
        for k in range(self.K):
            params = list(self.units[k].parameters()) + (list(self.clients[k].parameters()) if trainable_client else [])
            self.opts.append(torch.optim.Adam(params, lr=lr))
        self.criterion = nn.CrossEntropyLoss()
        self.safesplit = safesplit
        self.log = []

    def forward_k(self, k, x):
        z = self.clients[k](x)
        for u in self.units[k]:
            z = u(z)
        return z

    def head_k(self, k):
        def f(z):
            for u in self.units[k]:
                z = u(z)
            return z
        return f

    def train_round(self, poison_fn=None, malicious=None):
        start = [copy.deepcopy(self.units[0][i]) for i in self.shared_idx]
        for k in range(self.K):
            self.units[k].train()
            if self.trainable:
                self.clients[k].train()
            for b in self.loaders[k]:
                x, y = b[0].to(self.device), b[1].to(self.device)
                if poison_fn is not None and k == malicious:
                    x, y = poison_fn(x, y)[:2]
                self.opts[k].zero_grad()
                if self.trainable:
                    loss = self.criterion(self.forward_k(k, x), y)
                else:
                    with torch.no_grad():
                        z = self.clients[k](x)
                    loss = self.criterion(self.head_k(k)(z), y)
                loss.backward()
                self.opts[k].step()
        accepted = list(range(self.K))
        if self.safesplit and self.shared_idx:
            window = []
            before = weight_tensors(start)
            for k in range(self.K):
                after = weight_tensors([self.units[k][i] for i in self.shared_idx])
                window.append(safesplit_vectors(before, after))
            benign = safesplit_benign(window)
            accepted = sorted(benign) if benign else list(range(self.K))
            self.log.append(f"accepted clients {accepted}")
        if self.shared_idx:
            for i in self.shared_idx:
                group = [self.units[k][i] for k in accepted]
                fedavg(group)
                state = group[0].state_dict()
                for k in range(self.K):
                    if k not in accepted:
                        self.units[k][i].load_state_dict(state)
        if self.trainable:
            fedavg(self.clients)

    @torch.no_grad()
    def evaluate(self, k, loader, trigger_fn=None, target=None, purifier=None):
        self.units[k].eval()
        self.clients[k].eval()
        r = evaluate_fn(lambda x: self.forward_k(k, x), loader, self.device, trigger_fn, target, purifier)
        self.units[k].train()
        if self.trainable:
            self.clients[k].train()
        return r


def frozen_base_trainer(ctx, client, server, loaders, kind='plain', **kw):
    from all_defences.triguard_frozen_adapter import _frozen_trainer_class
    base = _frozen_trainer_class()
    d = TriGuardSL(ctx['n_features'], num_clients=len(loaders), share_mode='full_ring', backward_noise=False,
                   private_heads=True)
    cls = {'plain': base, 'safesplit': _seq_safesplit(base), 'clip': _seq_clip(base), 'abl': _seq_abl(base)}[kind]
    tr = cls(d, client, server, loaders, ctx['device'], Config.LEARNING_RATE)
    for k_, v in kw.items():
        setattr(tr, k_, v)
    return tr


def _seq_round(self, poison_fn, malicious, after_turn):
    for m in self.bottoms + self.heads + [self.backbone]:
        m.train()
    for k in range(self.K):
        before = copy.deepcopy(self.backbone.state_dict())
        for b in self.loaders[k]:
            x, y = b[0].to(self.device), b[1].to(self.device)
            if poison_fn is not None and k == malicious:
                x, y = poison_fn(x, y)[:2]
            self._step(k, x, y)
        after_turn(k, before)
    fedavg(self.bottoms)


def _seq_safesplit(base):
    class SafeSplitSeq(base):
        window, log = None, None

        def train_round(self, poison_fn=None, malicious=None):
            if self.window is None:
                self.window, self.log = [], []

            def after_turn(k, before):
                ref = copy.deepcopy(self.backbone)
                ref.load_state_dict(before)
                vec = safesplit_vectors(weight_tensors([ref]), weight_tensors([self.backbone]))
                self.window = (self.window + [vec])[-SAFESPLIT_WINDOW:]
                if len(self.window) < SAFESPLIT_WINDOW:
                    self.log.append(f"client {k}: accepted (window filling)")
                    return
                benign = safesplit_benign(self.window)
                if (len(self.window) - 1) in benign:
                    self.log.append(f"client {k}: accepted")
                else:
                    self.backbone.load_state_dict(before)
                    self.log.append(f"client {k}: rolled back")
            _seq_round(self, poison_fn, malicious, after_turn)
    return SafeSplitSeq


def _seq_clip(base):
    class ClipSeq(base):
        norms, log = None, None

        def train_round(self, poison_fn=None, malicious=None):
            if self.norms is None:
                self.norms, self.log = [], []

            def after_turn(k, before):
                cur = self.backbone.state_dict()
                keys = [n for n, _ in self.backbone.named_parameters()]
                delta = {n: cur[n] - before[n] for n in keys}
                nrm = float(torch.sqrt(sum((d.float() ** 2).sum() for d in delta.values())))
                self.norms = (self.norms + [nrm])[-SAFESPLIT_WINDOW:]
                med = float(np.median(self.norms))
                if nrm > med > 0:
                    s = med / nrm
                    new = dict(cur)
                    for n in keys:
                        new[n] = before[n] + delta[n] * s
                    self.backbone.load_state_dict(new)
                    self.log.append(f"client {k}: clipped {nrm:.3f} -> {med:.3f}")
            _seq_round(self, poison_fn, malicious, after_turn)
    return ClipSeq


def _seq_abl(base):
    class ABLSeq(base):
        round_no, iso, log, poison_ref = 0, None, None, None

        def _step(self, k, x, y):
            if self.round_no >= ABL_ISO_ROUNDS:
                return super()._step(k, x, y)
            head = self.heads[k]
            self.opt_heads[k].zero_grad()
            self.opt_backbone.zero_grad()
            with torch.no_grad():
                z = self.bottoms[k](x)
            ce = self.criterion(head(self.backbone(z)), y)
            (torch.sign(ce - ABL_GAMMA) * ce).backward()
            self.opt_backbone.step()
            self.opt_heads[k].step()
            return ce.item()

        def train_round(self, poison_fn=None, malicious=None):
            if self.log is None:
                self.log = []
            TriGuardTrainer.train_round(self, poison_fn=poison_fn, malicious=malicious)
            self.round_no += 1
            if self.round_no == ABL_ISO_ROUNDS:
                self._isolate(poison_fn, malicious)

        @torch.no_grad()
        def _isolate(self, poison_fn, malicious):
            total = sum(len(l.loader.dataset) if isinstance(l, FA_Bounded) else len(l.dataset) for l in self.loaders)
            m = max(1, int(ABL_ISO_RATIO * total))
            keep_l, keep_z, keep_y, keep_k, keep_p = [], [], [], [], []
            self.backbone.eval()
            for k in range(self.K):
                self.heads[k].eval()
                for b in self.loaders[k]:
                    x, y = b[0].to(self.device), b[1].to(self.device)
                    pm = torch.zeros(y.shape[0], dtype=torch.bool, device=self.device)
                    if poison_fn is not None and k == malicious:
                        x, y, pm = poison_fn(x, y)
                    z = self.bottoms[k](x)
                    l = F.cross_entropy(self.heads[k](self.backbone(z)), y, reduction='none')
                    keep_l.append(l.cpu()); keep_z.append(z.cpu()); keep_y.append(y.cpu())
                    keep_k.append(torch.full_like(y.cpu(), k)); keep_p.append(pm.cpu())
                    L = torch.cat(keep_l)
                    if L.numel() > 4 * m:
                        idx = torch.topk(L, m, largest=False).indices
                        keep_l, keep_z = [L[idx]], [torch.cat(keep_z)[idx]]
                        keep_y, keep_k, keep_p = [torch.cat(keep_y)[idx]], [torch.cat(keep_k)[idx]], [torch.cat(keep_p)[idx]]
                self.heads[k].train()
            self.backbone.train()
            L = torch.cat(keep_l)
            idx = torch.topk(L, min(m, L.numel()), largest=False).indices
            self.iso = (torch.cat(keep_z)[idx], torch.cat(keep_y)[idx], torch.cat(keep_k)[idx])
            caught = int(torch.cat(keep_p)[idx].sum())
            self.log.append(f"isolated {len(idx)} samples ({ABL_ISO_RATIO:.0%}), {caught} of them poisoned")

        def unlearn(self):
            if self.iso is None:
                return
            z_all, y_all, k_all = self.iso
            params = list(self.backbone.parameters()) + [p for h in self.heads for p in h.parameters()]
            opt = torch.optim.SGD(params, lr=ABL_UNLEARN_LR, momentum=0.9)
            for ep in range(ABL_UNLEARN_EPOCHS):
                perm = torch.randperm(len(y_all))
                for s in range(0, len(perm), Config.BATCH_SIZE):
                    b = perm[s:s + Config.BATCH_SIZE]
                    loss = 0.0
                    for k in torch.unique(k_all[b]).tolist():
                        sel = b[k_all[b] == k]
                        z, y = z_all[sel].to(self.device), y_all[sel].to(self.device)
                        loss = loss - F.cross_entropy(self.heads[k](self.backbone(z)), y) * len(sel) / len(b)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            self.log.append(f"unlearned for {ABL_UNLEARN_EPOCHS} epochs")
    return ABLSeq


def eval_base(tr, k, loader, trigger_fn, target, purifier=None):
    for m in (tr.bottoms[k], tr.heads[k], tr.backbone):
        m.eval()
    f = lambda x: tr.heads[k](tr.backbone(tr.bottoms[k](x)))
    r = evaluate_fn(f, loader, tr.device, trigger_fn, target, purifier)
    for m in (tr.bottoms[k], tr.heads[k], tr.backbone):
        m.train()
    return r


class Inpainter(nn.Module):

    def __init__(self, ch):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(ch + 1, 32, 3, 1, 1), nn.ReLU())
        self.e2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU())
        self.e3 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU())
        self.d3 = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU())
        self.d2 = nn.Sequential(nn.ConvTranspose2d(128, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU())
        self.d1 = nn.Conv2d(64, ch, 3, 1, 1)

    def forward(self, x, m):
        h1 = self.e1(torch.cat([x * (1 - m), m], 1))
        h2 = self.e2(h1)
        h3 = self.e3(h2)
        u3 = self.d3(h3)
        u3 = F.interpolate(u3, size=h2.shape[-2:]) if u3.shape[-2:] != h2.shape[-2:] else u3
        u2 = self.d2(torch.cat([u3, h2], 1))
        u2 = F.interpolate(u2, size=h1.shape[-2:]) if u2.shape[-2:] != h1.shape[-2:] else u2
        return torch.sigmoid(self.d1(torch.cat([u2, h1], 1)))


class PatchD(nn.Module):

    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),
                                 nn.LeakyReLU(0.2), nn.Conv2d(64, 1, 3, 1, 1))

    def forward(self, x):
        return self.net(x)


def random_masks(n, img, device):
    m = torch.zeros(n, 1, img, img, device=device)
    for i in range(n):
        s = int(torch.randint(4, 13, (1,)))
        r, c = int(torch.randint(0, img - s + 1, (1,))), int(torch.randint(0, img - s + 1, (1,)))
        m[i, :, r:r + s, c:c + s] = 1.0
    return m


def februus_inpainter(ctx, loaders, honest, name):
    path = os.path.join(CC.OUT_ROOT, 'februus_inpainter',
                        f"inpainter_{name}_{Config.DATASET}{'_quick' if ctx['S']['quick'] else ''}.pt")
    dev = ctx['device']
    G = Inpainter(ctx['in_ch']).to(dev)
    if os.path.exists(path):
        G.load_state_dict(torch.load(path, map_location=dev))
        G.eval()
        return G, f"inpainter loaded from {path}"
    CC.set_seed(0)
    D = PatchD(ctx['in_ch']).to(dev)
    og = torch.optim.Adam(G.parameters(), lr=FEB_LR, betas=(0.5, 0.999))
    od = torch.optim.Adam(D.parameters(), lr=FEB_LR, betas=(0.5, 0.999))
    epochs = 1 if ctx['S']['quick'] else FEB_EPOCHS
    t0 = time.time()
    for ep in range(epochs):
        for k in honest:
            for b in loaders[k]:
                x = BPA.denormalize(b[0].to(dev), Config.DATASET).clamp(0, 1)
                m = random_masks(x.shape[0], ctx['img'], dev)
                fake = G(x, m)
                comp = x * (1 - m) + fake * m
                od.zero_grad()
                ld = 0.5 * (((D(x) - 1) ** 2).mean() + (D(comp.detach()) ** 2).mean())
                ld.backward()
                od.step()
                og.zero_grad()
                rec = (torch.abs(fake - x) * m).sum() / (m.sum() * x.shape[1] + 1e-8) + 0.1 * torch.abs(fake - x).mean()
                lg = (1 - FEB_ADV) * rec + FEB_ADV * ((D(comp) - 1) ** 2).mean()
                lg.backward()
                og.step()
        print(f"    [Februus inpainter] epoch {ep + 1}/{epochs} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(G.state_dict(), path)
    G.eval()
    return G, f"inpainter trained on honest clients' clean images, {epochs} epochs"


class Februus:

    def __init__(self, inpainter, client, head_fn, mode, img, threshold=FEB_THRESHOLD, max_area=FEB_MAX_AREA):
        self.G, self.client, self.head_fn, self.mode = inpainter, client, head_fn, mode
        self.img, self.th, self.max_area = img, threshold, max_area

    def cam(self, x):
        with torch.enable_grad():
            z = self.client(x).detach()
            if self.mode == 'full_model':
                z = z.requires_grad_(True)
                logits = self.head_fn(z)
                score = logits.gather(1, logits.argmax(1, keepdim=True)).sum()
                g = torch.autograd.grad(score, z)[0]
                if z.dim() == 4:
                    w = g.mean(dim=(2, 3), keepdim=True)
                    cam = F.relu((w * z).sum(1, keepdim=True))
                else:
                    cam = F.relu(g * z).reshape(z.shape[0], 1, 1, -1)
            else:
                cam = z.abs().mean(1, keepdim=True) if z.dim() == 4 else z.abs().reshape(z.shape[0], 1, 1, -1)
        cam = F.interpolate(cam.detach(), size=(self.img, self.img), mode='bilinear', align_corners=False)
        flat = cam.flatten(1)
        lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
        return ((flat - lo) / (hi - lo + 1e-8)).reshape(cam.shape)

    @torch.no_grad()
    def __call__(self, x):
        cam = self.cam(x)
        m = (cam >= self.th).float()
        n = cam[0].numel()
        cap = int(self.max_area * n)
        flat, mf = cam.flatten(1), m.flatten(1)
        over = mf.sum(1) > cap
        if over.any():
            kth = torch.topk(flat[over], cap, dim=1).values[:, -1:]
            mf[over] = (flat[over] >= kth).float()
        m = mf.reshape(cam.shape)
        raw = BPA.denormalize(x, Config.DATASET).clamp(0, 1)
        filled = raw * (1 - m) + self.G(raw, m) * m
        return BPA.normalize(filled, Config.DATASET)


class ServerBackdoorAttack(E.BackdoorPoisonAttack):

    plain_server = None

    def _server_step(self, inputs, labels, sur_inputs, sur_labels):
        self.client_optimizer.zero_grad()
        self.server_optimizer.zero_grad()
        self.surrogate_optimizer.zero_grad()
        smashed = self.client_model(inputs)
        smashed_server = smashed.detach().requires_grad_(True)
        outputs = self.server_model(smashed_server)
        loss_innocent = self.criterion(outputs, labels)
        sur_server = self.plain_server if self.plain_server is not None else self.server_model
        loss_surrogate = self.criterion(sur_server(self.surrogate_client(sur_inputs)), sur_labels)
        loss = BPA.SERVER_ALPHA * loss_innocent + (1.0 - BPA.SERVER_ALPHA) * loss_surrogate
        loss.backward()
        self.server_optimizer.step()
        self.surrogate_optimizer.step()
        if smashed.requires_grad and smashed_server.grad is not None:
            smashed.backward(smashed_server.grad)
        self.client_optimizer.step()
        return loss_innocent.item(), outputs.detach()


def new_server_backdoor(ctx, tag):
    S = ctx['S']
    c, s = E.build_split(ctx, Config.NUM_CLASSES)
    atk = ServerBackdoorAttack(client_model=c, server_model=s, base_dataset=ctx['train_ds'], dataset=Config.DATASET,
                               num_classes=Config.NUM_CLASSES, mode='server', target_label=S['bd_target'],
                               poison_rate=S['bd_rate'], patch_size=S['bd_patch'], trigger_value=S['bd_value'],
                               model_tag=tag, surrogate_builder=lambda: E.build_client(ctx['in_ch']))
    atk._save_checkpoint = lambda *a, **k: None
    atk.pretrain_server_backdoor(ctx['train_loader'])
    return atk


def backward_noise(ctx, eps):
    return BackwardLaplace(ctx['n_features'], epsilon=eps, C=10.0, sensitivity='global')
