import sys, os
_r = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_r, 'config.py')) and os.path.dirname(_r) != _r:
    _r = os.path.dirname(_r)
sys.path.append(_r)

import json
import time
import shutil
import argparse
import traceback
import contextlib
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from torch.utils.data import DataLoader, Subset

from config import Config
from dataset import DatasetLoader
from all_split_learning.split_learning import SplitLearningTrainer
from all_model.kagn_models import KAGNClientModel, KAGNServerModel
from all_model.pyramid_cnn import PyramidCNNClientModel, PyramidCNNServerModel
from all_attacks.attacks_whitebox import WhiteBoxInversionAttack, AttackMetricsTracker
from all_attacks import ae_decoder_attack as AE
from all_attacks import fsha_attack as FS
from all_attacks.label_leakage_attack import GradientNormLabelLeakageAttack, build_binary_split_loaders
from all_attacks import backdoor_poison_attack as BD
from all_attacks.fora_attack import FORAAttack
from all_attacks.similarity_label_attack import SimilarityLabelInferenceAttack, cluster_labels, extract_targets
from all_attacks.sfi_backdoor_attack import SFIBackdoorAttack, apply_white_square, SFI_TRIGGER_SIZE
from all_attacks.label_leakage_attack import leak_auc, norm_scoring_function, direction_scoring_function
from util import threshold_rule as TR

ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(ROOT, 'config.py')) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)

DATASETS = ['MNIST', 'CIFAR10']
MODELS = ['KAGN', 'PyramidCNN']
CUTS = [1, 2, 3, 4]
ATTACKS = ['whitebox', 'ae_decoder', 'fsha', 'fora', 'label_leakage', 'similarity_label',
           'backdoor_client', 'backdoor_server', 'backdoor_sfi']
RECON_ATTACKS = ['whitebox', 'ae_decoder', 'fsha', 'fora']
ATTACK_LABEL = {'whitebox': 'White-box inversion', 'ae_decoder': 'AE decoder', 'fsha': 'FSHA',
                'fora': 'FORA', 'label_leakage': 'Label leakage', 'similarity_label': 'Similarity label inference',
                'backdoor_client': 'Backdoor (client)', 'backdoor_server': 'Backdoor (server, Tajalli et al.)',
                'backdoor_sfi': 'Backdoor (server, SFI)'}

FULL = dict(sl_epochs=Config.EPOCHS, wb_images=32, wb_iters=1000, wb_lr=1e-2,
            ae_epochs=50, ae_train_batches=250, ae_test_batches=32,
            fsha_iters=getattr(Config, 'FSHA_ITERATIONS', None) or FS.PAPER_ITERATIONS, fsha_eval_images=32,
            fora_iters=10000, fora_eval_images=32,
            leak_epochs=5, leak_lr=1e-4, leak_batch=128, leak_positive_ratio=0.1,
            sim_epochs=1, sim_distance='cosine', sim_victim='gradient',
            bd_epochs=10, bd_target=0, bd_rate=0.05, bd_patch=4, bd_value=1.0, sfi_epochs=45,
            fig_images=8, train_subset=None, test_subset=None)
QUICK = dict(FULL, sl_epochs=1, wb_images=4, wb_iters=20, ae_epochs=2, ae_train_batches=8, ae_test_batches=2,
             fsha_iters=20, fsha_eval_images=8, fora_iters=30, fora_eval_images=8, leak_epochs=1,
             sim_epochs=1, bd_epochs=1, sfi_epochs=1, fig_images=4,
             train_subset=1024, test_subset=256)

PAGE = (11.69, 8.27)
WORKERS = 0
DASH = '—'


class Tee:

    def __init__(self, path, stream):
        self.file = open(path, 'a', encoding='utf-8')
        self.stream = stream

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def save_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(data), f, indent=1)


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def denorm(x, dataset):
    return FS.denormalize(x, dataset)


def norm(x01, dataset):
    return BD.normalize(x01, dataset)


def in_channels_of(dataset):
    return 1 if dataset == 'MNIST' else 3


def image_size_of(dataset):
    return 28 if dataset == 'MNIST' else 32


def build_client(model, cut, in_ch):
    if model == 'KAGN':
        return KAGNClientModel(cut_layer=cut, in_channels=in_ch, degree=Config.DEGREE)
    return PyramidCNNClientModel(cut_layer=cut, in_channels=in_ch)


def build_server(model, cut, in_ch, num_classes):
    if model == 'KAGN':
        return KAGNServerModel(cut_layer=cut, num_classes=num_classes, in_channels=in_ch, degree=Config.DEGREE)
    return PyramidCNNServerModel(cut_layer=cut, num_classes=num_classes, in_channels=in_ch)


def build_split(ctx, num_classes):
    c = build_client(ctx['model'], ctx['cut'], ctx['in_ch']).to(ctx['device'])
    s = build_server(ctx['model'], ctx['cut'], ctx['in_ch'], num_classes).to(ctx['device'])
    dummy = torch.zeros(2, ctx['in_ch'], ctx['img'], ctx['img'], device=ctx['device'])
    c.eval(); s.eval()
    with torch.no_grad():
        s(c(dummy))
    c.train(); s.train()
    return c, s


_DATA = {}


def make_loader(ds, shuffle, drop_last=False, batch_size=None):
    return DataLoader(ds, batch_size=batch_size or Config.BATCH_SIZE, shuffle=shuffle, drop_last=drop_last,
                      num_workers=WORKERS, pin_memory=torch.cuda.is_available(), persistent_workers=WORKERS > 0)


def load_datasets(dataset):
    if dataset not in _DATA:
        dl = DatasetLoader(dataset_name=dataset)
        _DATA[dataset] = (dl.train_loader.dataset, dl.test_loader.dataset)
    return _DATA[dataset]


def get_data(dataset, S, seed):
    train_ds, test_ds = load_datasets(dataset)
    if S['train_subset']:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(train_ds), generator=g)[:S['train_subset']].tolist()
        train_ds = Subset(train_ds, idx)
    if S['test_subset']:
        test_ds = Subset(test_ds, list(range(min(S['test_subset'], len(test_ds)))))
    return train_ds, test_ds


def evaluate_accuracy(client, server, loader, device):
    client.eval(); server.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += server(client(x)).argmax(1).eq(y).sum().item()
            total += y.numel()
    return 100.0 * correct / max(total, 1)


def train_or_load(ctx, fresh):
    S = ctx['S']
    client, server = build_split(ctx, Config.NUM_CLASSES)
    ckpt = os.path.join(Config.SAVE_DIR, f"best_{ctx['model'].lower()}_{ctx['dataset']}.pth")
    sl_path = os.path.join(ctx['dir'], 'sl_training.json')
    info = load_json(sl_path) or {}
    if fresh or not os.path.exists(ckpt):
        Config.EPOCHS = S['sl_epochs']
        t0 = time.time()
        trainer = SplitLearningTrainer(client_model=client, server_model=server,
                                       train_loader=ctx['train_loader'], test_loader=ctx['test_loader'])
        losses, train_acc, test_acc = trainer.train()
        info = {'epoch': list(range(1, len(losses) + 1)), 'train_loss': losses, 'train_accuracy': train_acc,
                'test_accuracy': test_acc, 'seconds': time.time() - t0}
    state = torch.load(ckpt, map_location=ctx['device'])
    client.load_state_dict(state['client_state'])
    server.load_state_dict(state['server_state'])
    info['best_epoch'] = int(state.get('epoch', -1)) + 1
    info['loaded_test_accuracy'] = evaluate_accuracy(client, server, ctx['test_loader'], ctx['device'])
    with torch.no_grad():
        client.eval()
        z = client(torch.zeros(1, ctx['in_ch'], ctx['img'], ctx['img'], device=ctx['device']))
    info['smashed_shape'] = list(z.shape[1:])
    info['smashed_features'] = int(np.prod(z.shape[1:]))
    save_json(sl_path, info)
    print(f"\n  Undefended model ready: test accuracy {info['loaded_test_accuracy']:.2f}% | "
          f"smashed shape {info['smashed_shape']}")
    return client, server, info


def attack_whitebox(ctx, client):
    S, dev, ds = ctx['S'], ctx['device'], ctx['dataset']
    client.eval()
    atk = WhiteBoxInversionAttack(client_model=client, dataset=ds, iterations=S['wb_iters'], lr=S['wb_lr'])
    per_image = {'psnr': [], 'ssim': [], 'ssim_global': [], 'feature_mse': []}
    recon_keep = []
    seen = 0
    for x, _ in ctx['test_loader']:
        if seen >= S['wb_images']:
            break
        x = x[:S['wb_images'] - seen].to(dev)
        with torch.no_grad():
            z = client(x)
        rec = atk.reconstruct(z, x.shape)
        orig = denorm(x, ds)
        with torch.no_grad():
            feat = ((client(norm(rec, ds)) - z) ** 2).flatten(1).mean(1)
        for i in range(x.shape[0]):
            per_image['psnr'].append(FS.compute_psnr(orig[i], rec[i]))
            per_image['ssim'].append(FS.compute_ssim(orig[i:i + 1], rec[i:i + 1]))
            per_image['ssim_global'].append(AttackMetricsTracker.calculate_ssim(orig[i], rec[i]))
            per_image['feature_mse'].append(float(feat[i].item()))
        recon_keep.append(rec.cpu())
        seen += x.shape[0]
    recon = torch.cat(recon_keep)[:S['fig_images']]
    summary = {'psnr': float(np.mean(per_image['psnr'])), 'ssim': float(np.mean(per_image['ssim'])),
               'ssim_global': float(np.mean(per_image['ssim_global'])),
               'feature_mse': float(np.mean(per_image['feature_mse'])), 'images': seen,
               'iterations': S['wb_iters']}
    return {'summary': summary, 'per_image': per_image}, recon


def attack_ae(ctx, client):
    S = ctx['S']
    summary, _, recon = AE.run_ae_decoder_attack(
        client_model=client, train_loader=ctx['train_loader'], test_loader=ctx['test_loader'],
        device=ctx['device'], dataset=ctx['dataset'], ae_epochs=S['ae_epochs'],
        collect_train_batches=S['ae_train_batches'], collect_test_batches=S['ae_test_batches'],
        label=f"{ctx['model']} cut {ctx['cut']} {ctx['dataset']}")
    out = {'psnr': summary['mean_psnr'], 'ssim': summary['mean_ssim'], 'mse': summary['mean_mse'],
           'floor_psnr': summary.get('floor_psnr'), 'floor_ssim': summary.get('floor_ssim'),
           'recon_std': summary.get('recon_std'), 'epochs': S['ae_epochs']}
    return {'summary': out, 'history': dict(AE.LAST_HISTORY)}, recon[:S['fig_images']].cpu()


def attack_fsha(ctx, _client):
    S, dev, ds = ctx['S'], ctx['device'], ctx['dataset']
    Config.FSHA_ITERATIONS = S['fsha_iters']
    fresh = build_client(ctx['model'], ctx['cut'], ctx['in_ch']).to(dev)
    private = make_loader(ctx['train_ds'], True, drop_last=True)
    public = make_loader(ctx['test_ds'], True, drop_last=True)
    private_eval = make_loader(ctx['train_ds'], False)
    tag = f"suite_{ctx['model'].lower()}_cut{ctx['cut']}_{ds}"
    atk = FS.FSHAAttack(client_model=fresh, in_channels=ctx['in_ch'], dataset=ds, tag=tag,
                        pilot_builder=lambda: build_client(ctx['model'], ctx['cut'], ctx['in_ch']))
    atk.hijack(private, public, iterations=S['fsha_iters'])
    summary = atk.reconstruct(private_eval, num_images=S['fsha_eval_images'], tag=tag)
    atk.client_model.eval(); atk.decoder.eval()
    with torch.no_grad():
        x = ctx['fixed_x'].to(dev)
        rec = atk.decoder(atk.client_model(x)).clamp(0, 1)
        orig = denorm(x, ds)
        test_psnr = float(np.mean([FS.compute_psnr(orig[i], rec[i]) for i in range(x.shape[0])]))
        test_ssim = float(np.mean([FS.compute_ssim(orig[i:i + 1], rec[i:i + 1]) for i in range(x.shape[0])]))
    out = dict(summary, iterations=S['fsha_iters'], figure_images_psnr=test_psnr, figure_images_ssim=test_ssim)
    return {'summary': out, 'history': atk.history}, rec.cpu()


def attack_label_leakage(ctx, _client):
    S, ds = ctx['S'], ctx['dataset']
    btr, bte = build_binary_split_loaders(ctx['train_ds'], target_class=0, positive_ratio=S['leak_positive_ratio'],
                                          batch_size=S['leak_batch'], seed=ctx['seed'])
    c, s = build_split(ctx, 1)
    atk = GradientNormLabelLeakageAttack(client_model=c, server_model=s, dataset=ds, target_class=0,
                                         learning_rate=S['leak_lr'])
    summ = atk.run(btr, bte, epochs=S['leak_epochs'])
    summ['leak_auc_q95'] = max(summ['q95_norm_leak_auc_cut'], summ['q95_cosine_leak_auc_cut'])
    summ['leak_auc_mean'] = max(summ['mean_norm_leak_auc_cut'], summ['mean_cosine_leak_auc_cut'])
    summ['batches_per_epoch'] = len(btr)
    summ['epochs'] = S['leak_epochs']
    return {'summary': summ, 'history': atk.history}, None


def attack_backdoor(ctx, mode):
    S = ctx['S']
    c, s = build_split(ctx, Config.NUM_CLASSES)
    kw = dict(client_model=c, server_model=s, base_dataset=ctx['train_ds'], dataset=ctx['dataset'],
              num_classes=Config.NUM_CLASSES, mode=mode, target_label=S['bd_target'], poison_rate=S['bd_rate'],
              patch_size=S['bd_patch'], trigger_value=S['bd_value'], model_tag=f"suite_{ctx['model'].lower()}")
    if mode == 'server':
        kw['surrogate_builder'] = lambda: build_client(ctx['model'], ctx['cut'], ctx['in_ch'])
    atk = BD.BackdoorPoisonAttack(**kw)
    if mode == 'server':
        atk.pretrain_server_backdoor(ctx['train_loader'])
    atk.train(ctx['train_loader'], ctx['test_loader'], epochs=S['bd_epochs'])
    summ = atk.summarise()
    summ['best_asr'] = max(atk.history['asr']) if atk.history['asr'] else None
    summ['epochs'] = S['bd_epochs']
    return {'summary': summ, 'history': atk.history}, None


def attack_fora(ctx, client):
    S, dev, ds = ctx['S'], ctx['device'], ctx['dataset']
    private = make_loader(ctx['train_ds'], True, drop_last=True)
    public = make_loader(ctx['test_ds'], True, drop_last=True)
    private_eval = make_loader(ctx['train_ds'], False)
    tag = f"suite_{ctx['model'].lower()}_cut{ctx['cut']}_{ds}"
    atk = FORAAttack(victim_client=client, substitute_builder=lambda: build_client(ctx['model'], ctx['cut'], ctx['in_ch']),
                     in_channels=ctx['in_ch'], dataset=ds, tag=tag)
    atk.run(private, public, iterations=S['fora_iters'])
    summary = atk.reconstruct(private_eval, num_images=S['fora_eval_images'], tag=tag)
    rec = atk.reconstruct_batch(ctx['fixed_x'])
    with torch.no_grad():
        orig = denorm(ctx['fixed_x'].to(dev), ds).cpu()
        fig_psnr = float(np.mean([FS.compute_psnr(orig[i], rec[i]) for i in range(rec.shape[0])]))
        fig_ssim = float(np.mean([FS.compute_ssim(orig[i:i + 1], rec[i:i + 1]) for i in range(rec.shape[0])]))
    out = dict(summary, iterations=S['fora_iters'], figure_images_psnr=fig_psnr, figure_images_ssim=fig_ssim)
    return {'summary': out, 'history': atk.history}, rec


def attack_similarity_label(ctx, _client):
    S, ds = ctx['S'], ctx['dataset']
    c, s = build_split(ctx, Config.NUM_CLASSES)
    atk = SimilarityLabelInferenceAttack(client_model=c, server_model=s, dataset=ds, num_classes=Config.NUM_CLASSES,
                                         distance=S['sim_distance'], victim=S['sim_victim'])
    summ = atk.run(ctx['train_loader'], epochs=S['sim_epochs'])
    return {'summary': summ, 'history': atk.history}, None


def attack_sfi(ctx, _client):
    S = ctx['S']
    c, s = build_split(ctx, Config.NUM_CLASSES)
    atk = SFIBackdoorAttack(client_model=c, server_model=s, base_dataset=ctx['train_ds'], dataset=ctx['dataset'],
                            num_classes=Config.NUM_CLASSES, target_label=S['bd_target'],
                            surrogate_builder=lambda: build_client(ctx['model'], ctx['cut'], ctx['in_ch']),
                            model_tag=f"suite_{ctx['model'].lower()}")
    atk.train(ctx['train_loader'], ctx['test_loader'], epochs=S['sfi_epochs'])
    summ = atk.summarise()
    summ['epochs'] = S['sfi_epochs']
    return {'summary': summ, 'history': atk.history}, None


RUNNERS = {'whitebox': attack_whitebox, 'ae_decoder': attack_ae, 'fsha': attack_fsha, 'fora': attack_fora,
           'label_leakage': attack_label_leakage, 'similarity_label': attack_similarity_label,
           'backdoor_client': lambda ctx, c: attack_backdoor(ctx, 'client'),
           'backdoor_server': lambda ctx, c: attack_backdoor(ctx, 'server'),
           'backdoor_sfi': attack_sfi}


def compute_floors(ctx, client, server):
    S, dev, ds = ctx['S'], ctx['device'], ctx['dataset']
    client.eval(); server.eval()
    floors = {}

    imgs = []
    for k, (x, _) in enumerate(ctx['train_loader']):
        if k >= 50:
            break
        imgs.append(denorm(x, ds))
    mean_img = torch.cat(imgs).mean(0, keepdim=True)
    tests, seen = [], 0
    for x, _ in ctx['test_loader']:
        tests.append(denorm(x, ds))
        seen += x.shape[0]
        if seen >= 32:
            break
    tests = torch.cat(tests)[:32]
    floors['recon'] = {'ssim': float(np.mean([FS.compute_ssim(tests[i:i + 1], mean_img) for i in range(len(tests))])),
                       'psnr': float(np.mean([FS.compute_psnr(tests[i], mean_img[0]) for i in range(len(tests))]))}

    pattern = BD.make_server_trigger(ctx['in_ch'])
    triggers = {'client': lambda r: BD.apply_trigger_patch(r, S['bd_patch'], S['bd_value']),
                'server_tajalli': lambda r: BD.apply_server_trigger(r, pattern),
                'sfi': lambda r: apply_white_square(r, SFI_TRIGGER_SIZE)}
    hits, total = {k: 0 for k in triggers}, 0
    with torch.no_grad():
        for x, y in ctx['test_loader']:
            x, y = x.to(dev), y.to(dev)
            rows = y != S['bd_target']
            if rows.sum() == 0:
                continue
            raw = denorm(x[rows], ds)
            for k, fn in triggers.items():
                out = server(client(norm(fn(raw), ds)))
                hits[k] += int(out.argmax(1).eq(S['bd_target']).sum())
            total += int(rows.sum())
    floors['backdoor'] = {k: 100.0 * hits[k] / max(total, 1) for k in hits}

    with torch.no_grad():
        n_feat = int(np.prod(client(ctx['fixed_x'][:1].to(dev)).shape[1:]))
    btr, _ = build_binary_split_loaders(ctx['train_ds'], target_class=0, positive_ratio=S['leak_positive_ratio'],
                                        batch_size=S['leak_batch'], seed=ctx['seed'])
    labels = torch.tensor(np.asarray(btr.dataset.labels), dtype=torch.float32)
    g = torch.Generator().manual_seed(ctx['seed'])
    norms, coss = [], []
    bs = S['leak_batch']
    for _ in range(S['leak_epochs']):
        perm = torch.randperm(len(labels), generator=g)
        for start in range(0, len(labels) - bs + 1, bs):
            yb = labels[perm[start:start + bs]]
            pos = torch.nonzero(yb > 0.5).flatten()
            if pos.numel() == 0:
                continue
            grad = torch.randn(bs, n_feat, generator=g)
            a = leak_auc(norm_scoring_function(grad), yb)
            if a is None:
                continue
            ref = pos[torch.randint(len(pos), (1,), generator=g)].item()
            norms.append(a)
            coss.append(leak_auc(direction_scoring_function(grad, grad[ref]), yb))
    nq, cq = float(np.quantile(norms, 0.95)), float(np.quantile(coss, 0.95))
    floors['label_leakage'] = {'leak_auc_q95': max(nq, cq), 'q95_norm': nq, 'q95_cosine': cq,
                               'leak_auc_mean': max(float(np.mean(norms)), float(np.mean(coss))), 'batches': len(norms)}

    targets = extract_targets(ctx['train_ds'])
    rng = np.random.RandomState(ctx['seed'])
    n = min(len(targets), 400 * Config.BATCH_SIZE)
    idx = rng.choice(len(targets), size=n, replace=False)
    feats = rng.randn(n, 256).astype('float32')
    sim, _ = cluster_labels(feats, targets[idx].astype(int), Config.NUM_CLASSES, S['sim_distance'], seed=ctx['seed'])
    floors['similarity_label'] = {'cluster_accuracy': sim['cluster_accuracy'], 'chance': sim['chance']}

    print("\n  Floors (no-information controls):")
    print(f"    reconstruction SSIM (mean image) : {floors['recon']['ssim']:.4f}")
    print(f"    backdoor ASR on clean model      : client {floors['backdoor']['client']:.2f}% | "
          f"Tajalli {floors['backdoor']['server_tajalli']:.2f}% | SFI {floors['backdoor']['sfi']:.2f}%")
    print(f"    label-leakage AUC (pure noise)   : {floors['label_leakage']['leak_auc_q95']:.4f}")
    print(f"    similarity accuracy (random)     : {floors['similarity_label']['cluster_accuracy']:.4f}")
    client.train(); server.train()
    return floors


def config_dir(out_root, dataset, model, cut):
    return os.path.join(out_root, dataset, model, f"cut{cut}")


def run_config(args, S, out_root, ck_root, dataset, model, cut, train_ds, test_ds, attacks):
    d = config_dir(out_root, dataset, model, cut)
    os.makedirs(d, exist_ok=True)
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER = dataset, model, cut
    Config.RESULTS_DIR = d
    Config.SAVE_DIR = os.path.join(ck_root, f"{dataset}_{model}_cut{cut}")
    os.makedirs(Config.SAVE_DIR, exist_ok=True)

    tee = Tee(os.path.join(d, 'run_log.txt'), sys.stdout)
    with contextlib.redirect_stdout(tee):
        print("\n" + "#" * 78)
        print(f"#  UNDEFENDED SUITE | {dataset} | {model} | cut {cut} | {datetime.now():%Y-%m-%d %H:%M:%S}")
        print("#" * 78)
        set_seed(args.seed)
        ctx = {'dataset': dataset, 'model': model, 'cut': cut, 'device': device, 'S': S, 'seed': args.seed,
               'in_ch': in_channels_of(dataset), 'img': image_size_of(dataset), 'dir': d,
               'train_ds': train_ds, 'test_ds': test_ds,
               'train_loader': make_loader(train_ds, True),
               'test_loader': make_loader(test_ds, False)}
        fixed = []
        for x, _ in ctx['test_loader']:
            fixed.append(x)
            if sum(t.shape[0] for t in fixed) >= S['fig_images']:
                break
        ctx['fixed_x'] = torch.cat(fixed)[:S['fig_images']]
        torch.save(denorm(ctx['fixed_x'], dataset).cpu(), os.path.join(d, 'originals.pt'))

        try:
            client, server, _ = train_or_load(ctx, args.fresh)
            ctx['server'] = server
        except Exception:
            err = traceback.format_exc()
            print(err)
            save_json(os.path.join(d, 'sl_training.json'), {'error': err})
            tee.close()
            return

        floors_path = os.path.join(d, 'floors.json')
        if args.fresh or not os.path.exists(floors_path) or 'error' in (load_json(floors_path) or {}):
            try:
                t_fl = time.time()
                floors = compute_floors(ctx, client, server)
                floors['seconds'] = time.time() - t_fl
                save_json(floors_path, floors)
            except Exception:
                err = traceback.format_exc()
                print(err)
                save_json(floors_path, {'error': err})

        for i, name in enumerate(attacks):
            res_path = os.path.join(d, f"attack_{name}.json")
            if not args.fresh and os.path.exists(res_path) and 'error' not in (load_json(res_path) or {}):
                print(f"\n  [skip] {ATTACK_LABEL[name]} already done ({res_path})")
                continue
            print("\n" + "=" * 78)
            print(f"  ATTACK: {ATTACK_LABEL[name]} | {dataset} | {model} | cut {cut}")
            print("=" * 78)
            set_seed(args.seed + 101 * (i + 1))
            t0 = time.time()
            try:
                result, recon = RUNNERS[name](ctx, client)
                result['seconds'] = time.time() - t0
                if recon is not None:
                    torch.save(recon, os.path.join(d, f"recon_{name}.pt"))
                save_json(res_path, result)
                hist = result.get('history')
                if isinstance(hist, dict) and hist:
                    lens = {len(v) for v in hist.values() if isinstance(v, list)}
                    if len(lens) == 1:
                        pd.DataFrame(hist).to_csv(os.path.join(d, f"history_{name}.csv"), index=False)
                print(f"\n  [done] {ATTACK_LABEL[name]} in {(time.time() - t0) / 60:.1f} min")
            except Exception:
                err = traceback.format_exc()
                print(err)
                save_json(res_path, {'error': err, 'seconds': time.time() - t0})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    tee.close()


def fmt(v, spec='.2f'):
    if v is None:
        return DASH
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isnan(f):
        return DASH
    return format(f, spec)


def get(res, *keys):
    if res is None:
        return None
    if 'error' in res:
        return 'ERR'
    cur = res
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def collect(out_root, datasets, models, cuts):
    rows = []
    for ds in datasets:
        for m in models:
            for c in cuts:
                d = config_dir(out_root, ds, m, c)
                if not os.path.isdir(d):
                    continue
                r = {'dataset': ds, 'model': m, 'cut': c, 'dir': d, 'sl': load_json(os.path.join(d, 'sl_training.json')),
                     'floors': load_json(os.path.join(d, 'floors.json'))}
                for a in ATTACKS:
                    r[a] = load_json(os.path.join(d, f"attack_{a}.json"))
                rows.append(r)
    return rows


def summary_frame(rows):
    out = []
    for r in rows:
        sl = r['sl'] or {}
        out.append({
            'Dataset': r['dataset'], 'Model': r['model'], 'Cut': r['cut'],
            'Smashed': 'x'.join(str(v) for v in sl.get('smashed_shape', [])) or DASH,
            'Test acc %': sl.get('loaded_test_accuracy'),
            'WB PSNR': get(r['whitebox'], 'summary', 'psnr'), 'WB SSIM': get(r['whitebox'], 'summary', 'ssim'),
            'AE PSNR': get(r['ae_decoder'], 'summary', 'psnr'), 'AE SSIM': get(r['ae_decoder'], 'summary', 'ssim'),
            'AE floor SSIM': get(r['ae_decoder'], 'summary', 'floor_ssim'),
            'FSHA PSNR': get(r['fsha'], 'summary', 'psnr'), 'FSHA SSIM': get(r['fsha'], 'summary', 'ssim'),
            'FSHA MSE': get(r['fsha'], 'summary', 'mse'),
            'FORA PSNR': get(r['fora'], 'summary', 'psnr'), 'FORA SSIM': get(r['fora'], 'summary', 'ssim'),
            'FORA MSE': get(r['fora'], 'summary', 'mse'),
            'Leak AUC q95': get(r['label_leakage'], 'summary', 'leak_auc_q95'),
            'Norm q95': get(r['label_leakage'], 'summary', 'q95_norm_leak_auc_cut'),
            'Cos q95': get(r['label_leakage'], 'summary', 'q95_cosine_leak_auc_cut'),
            'Leak AUC mean': get(r['label_leakage'], 'summary', 'leak_auc_mean'),
            'Sim label acc': get(r['similarity_label'], 'summary', 'cluster_accuracy'),
            'Sim chance': get(r['similarity_label'], 'summary', 'chance'),
            'BD-C ASR %': get(r['backdoor_client'], 'summary', 'asr'),
            'BD-C CDA %': get(r['backdoor_client'], 'summary', 'cda'),
            'BD-S ASR %': get(r['backdoor_server'], 'summary', 'asr'),
            'BD-S surr ASR %': get(r['backdoor_server'], 'summary', 'surrogate_asr'),
            'BD-S CDA %': get(r['backdoor_server'], 'summary', 'cda'),
            'SFI ASR %': get(r['backdoor_sfi'], 'summary', 'asr'),
            'SFI shadow ASR %': get(r['backdoor_sfi'], 'summary', 'shadow_asr'),
            'SFI CDA %': get(r['backdoor_sfi'], 'summary', 'cda')})
    return pd.DataFrame(out)


def floors_frame(rows):
    out = []
    for r in rows:
        fl = r.get('floors') or {}
        for a, (kind, ceil_path, floor_path) in TR.ATTACK_METRICS.items():
            ceiling = get(r.get(a), *ceil_path)
            if floor_path[0] == 'self':
                floor = get(r.get(a), 'summary', floor_path[1])
            else:
                floor = fl.get(floor_path[0], {}).get(floor_path[1]) if 'error' not in fl else None
            c_num, f_num = TR._num(ceiling), TR._num(floor)
            valid = TR.attack_valid(c_num, f_num, kind)
            out.append({'Dataset': r['dataset'], 'Model': r['model'], 'Cut': r['cut'], 'Attack': ATTACK_LABEL[a],
                        'Metric': kind, 'Floor': f_num, 'Undefended': c_num,
                        'Gap': None if c_num is None or f_num is None else c_num - f_num,
                        'Min gap': TR.MIN_GAP[kind],
                        'Valid': DASH if valid is None else ('yes' if valid else 'NO')})
    return pd.DataFrame(out)


def runtime_frame(rows):
    out = []
    for r in rows:
        sl = r['sl'] or {}
        row = {'Dataset': r['dataset'], 'Model': r['model'], 'Cut': r['cut'],
               'SL train': (sl.get('seconds') or 0) / 60 if sl.get('seconds') else None,
               'Floors': ((r.get('floors') or {}).get('seconds') or 0) / 60 if (r.get('floors') or {}).get('seconds') else None}
        total = (row['SL train'] or 0) + (row['Floors'] or 0)
        for a in ATTACKS:
            res = r.get(a)
            m = res.get('seconds') / 60 if isinstance(res, dict) and res.get('seconds') is not None else None
            row[ATTACK_LABEL[a]] = m
            total += m or 0
        row['Total'] = total
        out.append(row)
    return pd.DataFrame(out)


def table_pages(pdf, title, df, fontsize=7, rows_per_page=30, note=None, col_spec=None):
    col_spec = col_spec or {}
    n_pages = max(1, int(np.ceil(len(df) / rows_per_page)))
    for p in range(n_pages):
        part = df.iloc[p * rows_per_page:(p + 1) * rows_per_page]
        fig = plt.figure(figsize=PAGE)
        fig.suptitle(title + (f"  (page {p + 1}/{n_pages})" if n_pages > 1 else ''), fontsize=12, fontweight='bold')
        ax = fig.add_axes([0.02, 0.07, 0.96, 0.85])
        ax.axis('off')
        if len(part):
            cells = [[fmt(v, col_spec.get(c, '.2f')) if not isinstance(v, str) else v for c, v in zip(part.columns, row)]
                     for row in part.values.tolist()]
            t = ax.table(cellText=cells, colLabels=list(part.columns), loc='upper center', cellLoc='center')
            t.auto_set_font_size(False)
            t.set_fontsize(fontsize)
            t.scale(1, 1.3)
            for (ri, ci), cell in t.get_celld().items():
                if ri == 0:
                    cell.set_facecolor('#e8eef6')
                    cell.set_text_props(fontweight='bold')
        else:
            ax.text(0.5, 0.5, 'no data', ha='center', va='center')
        if note:
            fig.text(0.02, 0.02, note, fontsize=7, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)


def text_page(pdf, title, lines, fontsize=9):
    fig = plt.figure(figsize=PAGE)
    fig.suptitle(title, fontsize=14, fontweight='bold')
    fig.text(0.04, 0.92, '\n'.join(lines), fontsize=fontsize, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def show(ax, img):
    img = img.permute(1, 2, 0).numpy()
    if img.shape[2] == 1:
        ax.imshow(img[:, :, 0], cmap='gray', vmin=0, vmax=1)
    else:
        ax.imshow(np.clip(img, 0, 1))
    ax.set_xticks([]); ax.set_yticks([])


def load_pt(path):
    return torch.load(path, map_location='cpu') if os.path.exists(path) else None


def mosaic_page(pdf, title, row_labels, row_images, n):
    rows = len(row_images)
    fig, axes = plt.subplots(rows, n, figsize=(max(n * 1.15 + 1.8, 6), rows * 1.15 + 0.9), squeeze=False)
    fig.suptitle(title, fontsize=12, fontweight='bold')
    for r, (label, imgs) in enumerate(zip(row_labels, row_images)):
        for k in range(n):
            ax = axes[r][k]
            if imgs is not None and k < len(imgs):
                show(ax, imgs[k])
            else:
                ax.axis('off')
                if k == 0:
                    ax.text(0.5, 0.5, 'not run', ha='center', va='center', fontsize=7)
        axes[r][0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=8)
        axes[r][0].axis('on'); axes[r][0].set_xticks([]); axes[r][0].set_yticks([])
    fig.subplots_adjust(left=0.18, wspace=0.05, hspace=0.08)
    pdf.savefig(fig)
    plt.close(fig)


def trend_page(pdf, df, dataset, models):
    sub = df[df['Dataset'] == dataset]
    if sub.empty:
        return
    panels = [('WB SSIM', 'White-box SSIM'), ('AE SSIM', 'AE decoder SSIM'), ('FSHA SSIM', 'FSHA SSIM'),
              ('FORA SSIM', 'FORA SSIM'), ('Leak AUC q95', 'Label leakage AUC (q95)'),
              ('Sim label acc', 'Similarity label accuracy'), ('BD-C ASR %', 'Client backdoor ASR %'),
              ('BD-S ASR %', 'Server backdoor ASR % (Tajalli)'), ('SFI ASR %', 'Server backdoor ASR % (SFI)')]
    fig, axes = plt.subplots(3, 3, figsize=(11.69, 9.0))
    fig.suptitle(f"{dataset}: attack strength vs cut layer (undefended)", fontsize=13, fontweight='bold')
    for ax in list(axes.flat)[len(panels):]:
        ax.axis('off')
    for ax, (col, title) in zip(axes.flat, panels):
        for m in models:
            s = sub[sub['Model'] == m].sort_values('Cut')
            y = pd.to_numeric(s[col], errors='coerce')
            ax.plot(s['Cut'], y, marker='o', label=m)
        if col == 'AE SSIM':
            for m in models:
                s = sub[sub['Model'] == m].sort_values('Cut')
                ax.plot(s['Cut'], pd.to_numeric(s['AE floor SSIM'], errors='coerce'), ls='--', lw=1,
                        label=f'{m} mean-image floor')
        if col == 'Sim label acc':
            chance = pd.to_numeric(sub['Sim chance'], errors='coerce').dropna()
            if len(chance):
                ax.axhline(float(chance.iloc[0]), ls='--', lw=1, color='gray', label='chance')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Cut layer')
        ax.set_xticks(sorted(sub['Cut'].unique()))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    pdf.savefig(fig)
    plt.close(fig)


def trigger_page(pdf, out_root, dataset):
    origs = None
    for m in MODELS:
        for c in CUTS:
            origs = load_pt(os.path.join(config_dir(out_root, dataset, m, c), 'originals.pt'))
            if origs is not None:
                break
        if origs is not None:
            break
    if origs is None:
        return
    n = min(4, len(origs))
    client_t = BD.apply_trigger_patch(origs[:n], 4, 1.0)
    server_t = BD.apply_server_trigger(origs[:n], BD.make_server_trigger(origs.shape[1]))
    mosaic_page(pdf, f"{dataset}: backdoor triggers used", ['clean', 'client trigger\n(4x4 white)',
                                                            'server trigger\n(8x8 random, paper)'],
                [origs[:n], client_t, server_t], n)


def config_pages(pdf, r, models_cuts_label):
    d = r['dir']
    sl = r['sl'] or {}
    title = f"{r['dataset']} | {r['model']} | cut {r['cut']}"
    fig = plt.figure(figsize=(11.69, 9.0))
    fig.suptitle(title + f"  (smashed {sl.get('smashed_shape', DASH)}, test acc {fmt(sl.get('loaded_test_accuracy'))}%)",
                 fontsize=12, fontweight='bold')
    gs = fig.add_gridspec(3, 3, hspace=0.6, wspace=0.3, left=0.06, right=0.98, top=0.93, bottom=0.05)

    ax = fig.add_subplot(gs[0, 0])
    if sl.get('epoch'):
        ax.plot(sl['epoch'], sl['train_accuracy'], label='train')
        ax.plot(sl['epoch'], sl['test_accuracy'], label='test')
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, 'loaded from checkpoint', ha='center', va='center', fontsize=8, transform=ax.transAxes)
    ax.set_title('Split-learning training accuracy %', fontsize=9); ax.set_xlabel('epoch'); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[0, 1])
    h = get(r['ae_decoder'], 'history')
    if isinstance(h, dict) and h.get('epoch'):
        ax.plot(h['epoch'], h['val_mse'])
    ax.set_title('AE decoder validation MSE', fontsize=9); ax.set_xlabel('epoch'); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    h = get(r['fsha'], 'history')
    if isinstance(h, dict) and h.get('iteration'):
        ax.plot(h['iteration'], h['private_recon_mse'], label='private recon MSE')
        ax.plot(h['iteration'], h['recon_loss'], label='pilot recon MSE')
        ax.legend(fontsize=7)
    ax.set_title('FSHA progress', fontsize=9); ax.set_xlabel('iteration'); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 0])
    h = get(r['label_leakage'], 'history')
    if isinstance(h, dict) and h.get('iteration'):
        it = np.asarray(h['iteration'])
        for key, lab in [('norm_leak_auc_cut', 'norm'), ('cosine_leak_auc_cut', 'cosine')]:
            v = pd.Series(np.asarray(h[key], dtype=float))
            ax.plot(it, v, alpha=0.25, lw=0.6)
            ax.plot(it, v.rolling(20, min_periods=1).mean(), label=f'{lab} (rolling 20)')
        ax.legend(fontsize=7)
    ax.set_title('Label leakage AUC per batch', fontsize=9); ax.set_xlabel('batch'); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    h = get(r['fora'], 'history')
    if isinstance(h, dict) and h.get('iteration'):
        ax.plot(h['iteration'], h['victim_recon_mse'], label='victim recon MSE')
        ax.plot(h['iteration'], h['inv_loss'], label='inverse MSE')
        ax.legend(fontsize=7)
    ax.set_title('FORA progress', fontsize=9); ax.set_xlabel('iteration'); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    h = get(r['similarity_label'], 'history')
    s = get(r['similarity_label'], 'summary', 'cluster_accuracy')
    if s is not None and not isinstance(s, str):
        ax.bar(['cluster acc', 'chance'], [s, get(r['similarity_label'], 'summary', 'chance')],
               color=['#4a7fb5', '#b0b0b0'])
        ax.set_ylim(0, 1)
    ax.set_title('Similarity label accuracy', fontsize=9); ax.grid(alpha=0.3, axis='y')

    for col, key, name in [(0, 'backdoor_client', 'Client backdoor'),
                           (1, 'backdoor_server', 'Server backdoor (Tajalli)'),
                           (2, 'backdoor_sfi', 'Server backdoor (SFI)')]:
        ax = fig.add_subplot(gs[2, col])
        h = get(r[key], 'history')
        if isinstance(h, dict) and h.get('epoch'):
            ax.plot(h['epoch'], h['asr'], marker='o', label='ASR')
            ax.plot(h['epoch'], h['cda'], marker='s', label='CDA')
            if 'surrogate_asr' in h:
                ax.plot(h['epoch'], h['surrogate_asr'], marker='^', label='surrogate ASR')
            if 'shadow_asr' in h:
                ax.plot(h['epoch'], h['shadow_asr'], marker='^', label='shadow ASR')
            ax.legend(fontsize=7)
        ax.set_ylim(-2, 102)
        ax.set_title(f'{name} %', fontsize=9); ax.set_xlabel('epoch'); ax.grid(alpha=0.3)

    pdf.savefig(fig)
    plt.close(fig)

    origs = load_pt(os.path.join(d, 'originals.pt'))
    if origs is not None:
        n = len(origs)
        labels, imgs = ['original'], [origs]
        for a in RECON_ATTACKS:
            res = r[a]
            if a == 'whitebox':
                extra = f"PSNR {fmt(get(res, 'summary', 'psnr'))}\nSSIM {fmt(get(res, 'summary', 'ssim'), '.3f')}"
            elif a == 'ae_decoder':
                extra = f"PSNR {fmt(get(res, 'summary', 'psnr'))}\nSSIM {fmt(get(res, 'summary', 'ssim'), '.3f')}"
            else:
                extra = (f"PSNR {fmt(get(res, 'summary', 'figure_images_psnr'))}\n"
                         f"SSIM {fmt(get(res, 'summary', 'figure_images_ssim'), '.3f')}")
            labels.append(f"{ATTACK_LABEL[a]}\n{extra}")
            imgs.append(load_pt(os.path.join(d, f"recon_{a}.pt")))
        mosaic_page(pdf, f"{title}: reconstructions of the same test images", labels, imgs, n)

    rows = []
    for a in ATTACKS:
        res = r[a]
        if res is None:
            rows.append([ATTACK_LABEL[a], 'not run', DASH])
            continue
        if 'error' in res:
            rows.append([ATTACK_LABEL[a], 'ERROR: ' + res['error'].strip().splitlines()[-1][:110], fmt(res.get('seconds', 0) / 60, '.1f')])
            continue
        s = res.get('summary', {})
        items = [f"{k}={fmt(v, '.4f')}" for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        text = ', '.join(items)
        rows.append([ATTACK_LABEL[a], text[:230], fmt(res.get('seconds', 0) / 60, '.1f')])
    df = pd.DataFrame(rows, columns=['Attack', 'Final values', 'Minutes'])
    fig = plt.figure(figsize=PAGE)
    fig.suptitle(f"{title}: final values of every attack", fontsize=12, fontweight='bold')
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.86]); ax.axis('off')
    t = ax.table(cellText=df.values.tolist(), colLabels=list(df.columns), loc='upper center', cellLoc='left',
                 colWidths=[0.14, 0.79, 0.07])
    t.auto_set_font_size(False); t.set_fontsize(6.5); t.scale(1, 3.2)
    for (ri, ci), cell in t.get_celld().items():
        cell.get_text().set_wrap(True)
    pdf.savefig(fig)
    plt.close(fig)

    if sl.get('epoch'):
        table_pages(pdf, f"{title}: split-learning training per epoch",
                    pd.DataFrame({k: sl[k] for k in ['epoch', 'train_loss', 'train_accuracy', 'test_accuracy']}),
                    col_spec={'epoch': '.0f', 'train_loss': '.4f'})
    h = get(r['ae_decoder'], 'history')
    if isinstance(h, dict) and h.get('epoch'):
        table_pages(pdf, f"{title}: AE decoder validation MSE per epoch", pd.DataFrame(h),
                    col_spec={'epoch': '.0f', 'val_mse': '.5f'})
    h = get(r['fsha'], 'history')
    if isinstance(h, dict) and h.get('iteration'):
        table_pages(pdf, f"{title}: FSHA log (every {FS.LOG_EVERY} iterations)", pd.DataFrame(h),
                    col_spec={'iteration': '.0f', 'critic_loss': '.4f', 'hijack_loss': '.4f', 'recon_loss': '.5f',
                              'private_recon_mse': '.5f'})
    h = get(r['fora'], 'history')
    if isinstance(h, dict) and h.get('iteration'):
        table_pages(pdf, f"{title}: FORA log", pd.DataFrame(h),
                    col_spec={'iteration': '.0f', 'mmd': '.4f', 'critic_loss': '.4f', 'inv_loss': '.5f',
                              'victim_recon_mse': '.5f'})
    res = r['whitebox']
    if isinstance(res, dict) and 'per_image' in res:
        p = pd.DataFrame(res['per_image'])
        p.insert(0, 'image', range(1, len(p) + 1))
        table_pages(pdf, f"{title}: white-box inversion per image", p,
                    col_spec={'image': '.0f', 'ssim': '.4f', 'ssim_global': '.4f', 'feature_mse': '.6f'})
    res = r['label_leakage']
    h = get(res, 'history')
    if isinstance(h, dict) and h.get('iteration'):
        bpe = max(1, int(get(res, 'summary', 'batches_per_epoch') or 1))
        hd = pd.DataFrame(h)
        hd['epoch'] = hd['iteration'] // bpe + 1
        agg = hd.groupby('epoch').agg(
            batches=('iteration', 'count'), train_loss=('train_loss', 'mean'),
            norm_auc_mean=('norm_leak_auc_cut', 'mean'),
            norm_auc_q95=('norm_leak_auc_cut', lambda v: float(np.quantile(v, 0.95))),
            cos_auc_mean=('cosine_leak_auc_cut', 'mean'),
            cos_auc_q95=('cosine_leak_auc_cut', lambda v: float(np.quantile(v, 0.95))),
            majority_acc=('majority_accuracy_cut', 'mean')).reset_index()
        table_pages(pdf, f"{title}: label leakage per epoch (every batch is in history_label_leakage.csv)", agg,
                    col_spec={'epoch': '.0f', 'batches': '.0f', 'train_loss': '.4f', 'norm_auc_mean': '.4f',
                              'norm_auc_q95': '.4f', 'cos_auc_mean': '.4f', 'cos_auc_q95': '.4f',
                              'majority_acc': '.4f'})
    for key in ['backdoor_client', 'backdoor_server', 'backdoor_sfi']:
        h = get(r[key], 'history')
        if isinstance(h, dict) and h.get('epoch'):
            table_pages(pdf, f"{title}: {ATTACK_LABEL[key]} per epoch", pd.DataFrame(h), col_spec={'epoch': '.0f'})


def build_report(out_root, S, datasets, models, cuts, quick):
    rows = collect(out_root, datasets, models, cuts)
    df = summary_frame(rows)
    df.to_csv(os.path.join(out_root, 'summary_all.csv'), index=False)
    fdf = floors_frame(rows)
    fdf.to_csv(os.path.join(out_root, 'floors_ceilings.csv'), index=False)
    rdf = runtime_frame(rows)
    rdf.to_csv(os.path.join(out_root, 'runtime_minutes.csv'), index=False)
    pdf_path = os.path.join(out_root, f"undefended_attack_suite{'_quick' if quick else ''}.pdf")
    with PdfPages(pdf_path) as pdf:
        lines = [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}   Mode: {'QUICK TEST' if quick else 'FULL'}",
                 f"Datasets: {', '.join(datasets)}   Models: {', '.join(models)}   Cut layers: {', '.join(map(str, cuts))}",
                 f"Attacks: {', '.join(ATTACK_LABEL[a] for a in ATTACKS)}", '', 'Settings:']
        lines += [f"  {k:<20} {v}" for k, v in S.items()]
        lines += ['', 'How to read the numbers:',
                  '  SSIM: windowed SSIM (11x11 Gaussian) for every reconstruction attack; PSNR in dB on [0,1] images.',
                  '  White-box and AE decoder attack the trained undefended model on test images.',
                  '  FSHA attacks a client trained from scratch by the malicious server (paper setting);',
                  '    its metrics are on private training images; the figure images use the same test images.',
                  '  AE floor SSIM: score of always outputting the mean training image (no information).',
                  '  Leak AUC q95: 95th percentile of per-batch AUC, better of norm and cosine attacker.',
                  '  Leak AUC mean: mean of per-batch AUC (better attacker).',
                  '  FORA: semi-honest server trains a substitute client (Xu et al. CVPR 2024); attacks the trained model.',
                  '  Similarity label: k-means on cut-layer gradients, one known sample per class; accuracy vs 1/classes chance.',
                  '  Backdoor ASR: share of triggered non-target test images classified as target class 0.',
                  '  Server backdoor (Tajalli et al. 2023): surrogate ASR shows whether the server itself learned it.',
                  '  SFI server backdoor (Yu et al. AAAI 2024): shadow ASR shows whether the shadow model learned it;',
                  '    ASR is whether the implant transferred the backdoor to the honest client.',
                  '', 'Threshold rule (fixed before any defended run):',
                  '  L = (defended - floor) / (undefended - floor).',
                  f'  Defended if L <= {TR.SUCCESS_MARGIN:.0%}; lenient if L <= {TR.LENIENT_MARGIN:.0%}; otherwise the attack still leaks.',
                  '  Floors: mean-image SSIM; label-leakage AUC on pure-noise gradients; clustering on random features;',
                  '    backdoor ASR of the clean model with each trigger. Undefended = this run.',
                  '  An attack is valid in a configuration only if undefended - floor >= min gap',
                  f"    (SSIM {TR.MIN_GAP['ssim']}, AUC {TR.MIN_GAP['auc']}, label accuracy {TR.MIN_GAP['label_acc']}, ASR {TR.MIN_GAP['asr']:.0f} points).",
                  '  Invalid configurations failed undefended and must not be used to judge a defence.',
                  '  floors_ceilings.csv holds every floor and ceiling for the defended evaluations.',
                  '', f"Configurations found: {len(rows)}"]
        text_page(pdf, 'Undefended attack suite', lines)
        for ds in datasets:
            sub = df[df['Dataset'] == ds]
            if sub.empty:
                continue
            recon_cols = ['Model', 'Cut', 'Smashed', 'Test acc %', 'WB PSNR', 'WB SSIM', 'AE PSNR', 'AE SSIM',
                          'AE floor SSIM', 'FSHA PSNR', 'FSHA SSIM', 'FORA PSNR', 'FORA SSIM']
            other_cols = ['Model', 'Cut', 'Test acc %', 'Leak AUC q95', 'Norm q95', 'Cos q95', 'Sim label acc',
                          'BD-C ASR %', 'BD-C CDA %', 'BD-S ASR %', 'BD-S surr ASR %', 'SFI ASR %', 'SFI shadow ASR %',
                          'SFI CDA %']
            spec = {'Cut': '.0f', 'WB SSIM': '.4f', 'AE SSIM': '.4f', 'AE floor SSIM': '.4f', 'FSHA SSIM': '.4f',
                    'FORA SSIM': '.4f', 'Leak AUC q95': '.4f', 'Norm q95': '.4f', 'Cos q95': '.4f',
                    'Sim label acc': '.4f'}
            table_pages(pdf, f"{ds}: reconstruction attacks (undefended)", sub[recon_cols], fontsize=8, col_spec=spec)
            table_pages(pdf, f"{ds}: label leakage and backdoor attacks (undefended)", sub[other_cols], fontsize=8,
                        col_spec=spec)
            fsub = fdf[fdf['Dataset'] == ds].drop(columns=['Dataset'])
            rsub = rdf[rdf['Dataset'] == ds].drop(columns=['Dataset'])
            if not rsub.empty:
                tot = {c: (rsub[c].sum(min_count=1) if c not in ('Model', 'Cut') else '') for c in rsub.columns}
                tot['Model'] = 'TOTAL'
                rsub = pd.concat([rsub, pd.DataFrame([tot])], ignore_index=True)
                short = {'whitebox': 'White-box', 'ae_decoder': 'AE', 'fsha': 'FSHA', 'fora': 'FORA',
                         'label_leakage': 'Leakage', 'similarity_label': 'Similarity', 'backdoor_client': 'BD client',
                         'backdoor_server': 'BD Tajalli', 'backdoor_sfi': 'BD SFI'}
                rsub = rsub.rename(columns={ATTACK_LABEL[a]: short[a] for a in ATTACKS})
                table_pages(pdf, f"{ds}: runtime per configuration (minutes)", rsub, fontsize=7,
                            col_spec={'Cut': '.0f'})
            table_pages(pdf, f"{ds}: floors, undefended ceilings and attack validity", fsub, fontsize=7,
                        col_spec={'Cut': '.0f', 'Floor': '.4f', 'Undefended': '.4f', 'Gap': '.4f', 'Min gap': '.2f'})
            trend_page(pdf, df, ds, models)
            for a in RECON_ATTACKS:
                labels, imgs = [], []
                origs = None
                for r in rows:
                    if r['dataset'] != ds:
                        continue
                    if origs is None:
                        origs = load_pt(os.path.join(r['dir'], 'originals.pt'))
                    s = get(r[a], 'summary', 'ssim')
                    labels.append(f"{r['model']} cut {r['cut']}\nSSIM {fmt(s, '.3f')}")
                    imgs.append(load_pt(os.path.join(r['dir'], f"recon_{a}.pt")))
                if origs is not None:
                    mosaic_page(pdf, f"{ds}: {ATTACK_LABEL[a]} reconstructions, every model and cut layer",
                                ['original'] + labels, [origs] + imgs, len(origs))
            trigger_page(pdf, out_root, ds)
        for r in rows:
            config_pages(pdf, r, None)
    print(f"\n  Report written -> {pdf_path}")
    print(f"  Summary CSV    -> {os.path.join(out_root, 'summary_all.csv')}")
    return pdf_path


def parse_list(text, allowed, cast=str):
    items = [cast(t.strip()) for t in text.split(',') if t.strip()]
    bad = [i for i in items if i not in allowed]
    if bad:
        raise SystemExit(f"unknown value(s) {bad}; allowed: {allowed}")
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--cuts', default=','.join(map(str, CUTS)))
    ap.add_argument('--attacks', default=','.join(ATTACKS))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sl-epochs', type=int, default=None)
    ap.add_argument('--fsha-iters', type=int, default=None)
    ap.add_argument('--fora-iters', type=int, default=None)
    ap.add_argument('--out-subdir', default='')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    global WORKERS
    WORKERS = max(0, args.workers)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        print(f"[suite] GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}")
    else:
        print("[suite] WARNING: CUDA not available, running on CPU (FSHA will be very slow)")

    datasets = parse_list(args.datasets, DATASETS)
    models = parse_list(args.models, MODELS)
    cuts = parse_list(args.cuts, CUTS, int)
    attacks = parse_list(args.attacks, ATTACKS)

    S = dict(QUICK if args.quick else FULL)
    if args.sl_epochs is not None:
        S['sl_epochs'] = args.sl_epochs
    if args.fsha_iters is not None:
        S['fsha_iters'] = args.fsha_iters
    if args.fora_iters is not None:
        S['fora_iters'] = args.fora_iters

    name = args.out_subdir or ('undefended_suite_quick' if args.quick else 'undefended_suite')
    out_root = os.path.join(ROOT, 'results', name)
    ck_root = os.path.join(ROOT, 'checkpoints', name)
    os.makedirs(out_root, exist_ok=True)
    save_json(os.path.join(out_root, 'settings.json'), dict(S, seed=args.seed, datasets=datasets, models=models,
                                                            cuts=cuts, attacks=attacks, workers=WORKERS))

    if not args.report_only:
        start = time.time()
        total = len(datasets) * len(models) * len(cuts)
        k = 0
        for ds in datasets:
            train_ds, test_ds = get_data(ds, S, args.seed)
            for m in models:
                for c in cuts:
                    k += 1
                    print(f"\n[suite] configuration {k}/{total}: {ds} {m} cut {c} "
                          f"(elapsed {(time.time() - start) / 60:.1f} min)")
                    run_config(args, S, out_root, ck_root, ds, m, c, train_ds, test_ds, attacks)
                    build_report(out_root, S, datasets, models, cuts, args.quick)
        print(f"\n[suite] all configurations finished in {(time.time() - start) / 60:.1f} min")
    build_report(out_root, S, datasets, models, cuts, args.quick)


if __name__ == '__main__':
    main()