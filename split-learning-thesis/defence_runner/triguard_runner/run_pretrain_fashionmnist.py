import argparse
import os
import time

import run_triguard_freeze as TF

import torch
import torch.nn.functional as F
from torchvision import datasets

from config import Config

E, CT = TF.E, TF.CT
OUT_DIR = os.path.join(Config.RESULTS_DIR, 'triguard_freeze', 'public_fashionmnist', 'encoders')
PREFIX = {'autoencoder': 'fashion_ae', 'labels': 'fashion_labels'}


def encoder_file(method, model, cut):
    return os.path.join(OUT_DIR, f"{PREFIX[method]}_client_MNIST_{model.lower()}_cut{cut}.pt")


def fashion_ctx(device):
    ctx = CT.make_ctx(device, False)
    train = datasets.FashionMNIST(root=Config.DATA_DIR, train=True, download=True, transform=ctx['train_ds'].transform)
    test = datasets.FashionMNIST(root=Config.DATA_DIR, train=False, download=True, transform=ctx['test_ds'].transform)
    ctx.update(train_ds=train, test_ds=test, train_loader=E.make_loader(train, True), test_loader=E.make_loader(test, False))
    return ctx


def pretrain_labels(ctx, epochs, lr, path):
    torch.manual_seed(0)
    client, head = E.build_split(ctx, 10)
    opt = torch.optim.Adam(list(client.parameters()) + list(head.parameters()), lr=lr)
    start = time.time()
    for ep in range(epochs):
        client.train(); head.train()
        for x, y in ctx['train_loader']:
            x, y = x.to(ctx['device']), y.to(ctx['device'])
            opt.zero_grad()
            F.cross_entropy(head(client(x)), y).backward()
            opt.step()
        print(f"    [FashionMNIST labels] epoch {ep + 1}/{epochs}  ({time.time() - start:.0f}s)", flush=True)
    with torch.no_grad():
        acc = E.evaluate_split(client, head, ctx['test_loader'], ctx['device'])
    torch.save(client.state_dict(), path)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--method', default='autoencoder', choices=list(PREFIX))
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--redo', action='store_true')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)
    Config.DATASET, Config.NUM_CLASSES = 'MNIST', 10
    for model in args.models:
        for cut in args.cuts:
            Config.MODEL_NAME, Config.CUT_LAYER = model, cut
            path = encoder_file(args.method, model, cut)
            if os.path.exists(path) and not args.redo:
                print(f"[skip] already there: {path}", flush=True)
                continue
            print(f"\n{model} cut {cut}: FashionMNIST pretraining ({args.method}), {device}", flush=True)
            ctx = fashion_ctx(device)
            tmp = path + '.tmp'
            if args.method == 'autoencoder':
                score = f"test mse {TF.pretrain_ae(ctx, args.epochs, args.lr, tmp)[0]:.4f}"
            else:
                score = f"test accuracy {pretrain_labels(ctx, args.epochs, args.lr, tmp):.2f}%"
            os.replace(tmp, path)
            print(f"  {score}\n  saved {path}", flush=True)


if __name__ == '__main__':
    main()
