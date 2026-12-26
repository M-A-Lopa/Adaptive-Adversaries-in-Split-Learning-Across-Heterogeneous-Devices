# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Scoring (score.py) and attack variants (plot.py) ported from
# https://github.com/tensorflow/privacy/tree/master/research/mi_lira_2021
# (Carlini et al., "Membership Inference Attacks From First Principles", IEEE S&P 2022).
# Changes: written for PyTorch split models; the target is evaluated as a separate model.

import os
import copy
import json
import functools

import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F
from sklearn.metrics import auc, roc_curve

from util.split_env import make_loader, set_seed

LIRA_PAPER_MODELS = {'CIFAR10': 100, 'MNIST': 50}
LIRA_QUERY_BATCH = 5000
LIRA_KEEP_SEED = 0
LIRA_PKEEP = 0.5
VARIANTS = [('online', 'Ours (online)'),
            ('online_fixed_variance', 'Ours (online, fixed variance)'),
            ('offline', 'Ours (offline)'),
            ('offline_fixed_variance', 'Ours (offline, fixed variance)'),
            ('global_threshold', 'Global threshold'),
            ('online_fixed_variance_per_side', 'Online, fixed variance per side (extra, not in plot.py)')]
MAIN_VARIANT = 'online_fixed_variance'


def sweep(score, x):
    fpr, tpr, _ = roc_curve(x, -score)
    acc = np.max(1 - (fpr + (1 - tpr)) / 2)
    return fpr, tpr, auc(fpr, tpr), acc


def generate_ours(keep, scores, check_keep, check_scores, in_size=100000, out_size=100000,
                  fix_variance=False):
    dat_in = []
    dat_out = []

    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    in_size = min(min(map(len, dat_in)), in_size)
    out_size = min(min(map(len, dat_out)), out_size)

    dat_in = np.array([x[:in_size] for x in dat_in])
    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_in = np.median(dat_in, 1)
    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_in = np.std(dat_in)
        std_out = np.std(dat_in)
    else:
        std_in = np.std(dat_in, 1)
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        pr_in = -scipy.stats.norm.logpdf(sc, mean_in, std_in + 1e-30)
        pr_out = -scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
        score = pr_in - pr_out

        prediction.extend(score.mean(1))
        answers.extend(ans)

    return prediction, answers


def generate_ours_per_side(keep, scores, check_keep, check_scores, in_size=100000, out_size=100000):
    dat_in = []
    dat_out = []

    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    in_size = min(min(map(len, dat_in)), in_size)
    out_size = min(min(map(len, dat_out)), out_size)

    dat_in = np.array([x[:in_size] for x in dat_in])
    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_in = np.median(dat_in, 1)
    mean_out = np.median(dat_out, 1)
    std_in = np.std(dat_in)
    std_out = np.std(dat_out)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        pr_in = -scipy.stats.norm.logpdf(sc, mean_in, std_in + 1e-30)
        pr_out = -scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
        score = pr_in - pr_out

        prediction.extend(score.mean(1))
        answers.extend(ans)

    return prediction, answers


def generate_ours_offline(keep, scores, check_keep, check_scores, in_size=100000, out_size=100000,
                          fix_variance=False):
    dat_in = []
    dat_out = []

    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    out_size = min(min(map(len, dat_out)), out_size)

    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_out = np.std(dat_out)
    else:
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        score = scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)

        prediction.extend(score.mean(1))
        answers.extend(ans)
    return prediction, answers


def generate_global(keep, scores, check_keep, check_scores):
    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        prediction.extend(-sc.mean(1))
        answers.extend(ans)

    return prediction, answers


ATTACK_FNS = {'online': generate_ours,
              'online_fixed_variance': functools.partial(generate_ours, fix_variance=True),
              'offline': generate_ours_offline,
              'offline_fixed_variance': functools.partial(generate_ours_offline, fix_variance=True),
              'global_threshold': generate_global,
              'online_fixed_variance_per_side': generate_ours_per_side}


def logits_to_score(opredictions, labels):
    predictions = opredictions - np.max(opredictions, axis=-1, keepdims=True)
    predictions = np.array(np.exp(predictions), dtype=np.float64)
    predictions = predictions / np.sum(predictions, axis=-1, keepdims=True)

    COUNT = predictions.shape[0]
    y_true = predictions[np.arange(COUNT), :, labels[:COUNT]]

    predictions[np.arange(COUNT), :, labels[:COUNT]] = 0
    y_wrong = np.sum(predictions, axis=-1)

    return np.log(y_true + 1e-45) - np.log(y_wrong + 1e-45)


def balanced_keep(num_models, dataset_size, pkeep=LIRA_PKEEP, seed=LIRA_KEEP_SEED):
    rng = np.random.RandomState(seed)
    keep = rng.uniform(0, 1, size=(num_models, dataset_size))
    order = keep.argsort(0)
    return order < int(pkeep * num_models)


def tpr_at(fpr, tpr, level):
    idx = np.where(fpr < level)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


class LiRAAttack:

    def __init__(self, shokri, num_models=None, reflect=None, query_batch=LIRA_QUERY_BATCH):
        self.sh = shokri
        self.dataset = shokri.dataset
        self.device = shokri.device
        self.M = int(num_models if num_models is not None else LIRA_PAPER_MODELS[self.dataset])
        self.reflect = bool(reflect if reflect is not None else self.dataset == 'CIFAR10')
        self.query_batch = int(query_batch)
        self.pool = np.concatenate([shokri.splits['target_in'], shokri.splits['target_out']])
        self.target_keep = np.concatenate([np.ones(len(shokri.splits['target_in']), dtype=bool),
                                           np.zeros(len(shokri.splits['target_out']), dtype=bool)])
        self.labels = np.asarray([int(shokri.raw['train_plain'].targets[int(i)]) for i in self.pool])
        self.dir = os.path.join(shokri.cache_dir, f"lira_M{self.M}_reflect{int(self.reflect)}")
        os.makedirs(self.dir, exist_ok=True)
        keep_path = os.path.join(self.dir, 'keep.npy')
        if os.path.exists(keep_path):
            self.keep = np.load(keep_path)
        else:
            self.keep = balanced_keep(self.M, len(self.pool))
            np.save(keep_path, self.keep)

        print("\n" + "=" * 64)
        print("   LiRA -- Carlini et al., IEEE S&P 2022 (research/mi_lira_2021)")
        print("=" * 64)
        print(f"  Pool               : {len(self.pool)} records (target members + non-members)")
        print(f"  LiRA shadow models : {self.M} (each record IN for exactly {int(LIRA_PKEEP * self.M)})")
        print(f"  Queries            : {'original + horizontal flip' if self.reflect else 'original only'}, "
              f"model in training mode as in inference.py, batches of {self.query_batch}")
        print(f"  Cache              : {self.dir}")

    @torch.no_grad()
    def _logits_batch(self, client, server, seed, batch):
        c, s = copy.deepcopy(client), copy.deepcopy(server)
        c.train()
        s.train()
        set_seed(seed)
        loader = make_loader(self.sh.raw['train_plain'], self.pool, batch_size=batch)
        outs = []
        for x, _ in loader:
            x = x.to(self.device)
            views = [x, torch.flip(x, dims=[3])][:int(self.reflect) + 1]
            outs.append(torch.stack([s(c(v)).float() for v in views], dim=1).cpu())
        del c, s
        return torch.cat(outs).numpy()

    def _logits(self, client, server, seed):
        batch = self.query_batch
        while True:
            try:
                return self._logits_batch(client, server, seed, batch)
            except torch.cuda.OutOfMemoryError:
                if batch <= 250:
                    raise
                torch.cuda.empty_cache()
                batch //= 2
                self.query_batch = batch
                print(f"  [warn] out of GPU memory: LiRA query batch lowered to {batch} "
                      f"(authors use 5000; batch size changes training-mode BatchNorm statistics)", flush=True)

    def _score(self, client, server, seed):
        return logits_to_score(self._logits(client, server, seed), self.labels)

    def build(self):
        self.shadow_scores = []
        for i in range(self.M):
            path = os.path.join(self.dir, f"shadow_{i:03d}.npy")
            if os.path.exists(path):
                self.shadow_scores.append(np.load(path))
                continue
            print(f"\n  -- LiRA shadow model {i + 1}/{self.M} ({int(self.keep[i].sum())} records) --")
            c, s = self.sh._train_model(self.pool[self.keep[i]], f'LiRA shadow {i + 1}/{self.M}',
                                        self.sh.seed + 5000 + i)
            sc = self._score(c, s, self.sh.seed + 7000 + i)
            np.save(path, sc)
            self.shadow_scores.append(sc)
            del c, s
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.shadow_scores = np.array(self.shadow_scores)
        tpath = os.path.join(self.dir, 'target_scores.npy')
        if os.path.exists(tpath):
            self.target_scores = np.load(tpath)
        else:
            client, server = self.sh.target
            self.target_scores = self._score(client, server, self.sh.seed + 9000)
            np.save(tpath, self.target_scores)

    def evaluate(self):
        res = {'attack': 'lira_carlini2022', 'num_models': self.M, 'reflect': self.reflect,
               'pool_size': int(len(self.pool)), 'main_variant': MAIN_VARIANT, 'query_batch': self.query_batch}
        curves = {}
        for key, legend in VARIANTS:
            prediction, answers = ATTACK_FNS[key](self.keep, self.shadow_scores, [self.target_keep],
                                                  [self.target_scores])
            fpr, tpr, a, acc = sweep(np.array(prediction), np.array(answers, dtype=bool))
            res[f'{key}_auc'] = float(a)
            res[f'{key}_acc'] = float(acc)
            res[f'{key}_tpr_at_0.1fpr'] = 100.0 * tpr_at(fpr, tpr, .001)
            res[f'{key}_tpr_at_1fpr'] = 100.0 * tpr_at(fpr, tpr, .01)
            curves[key] = (fpr, tpr, legend)
            print(f"  Attack {legend:58s} AUC {a:.4f}, Accuracy {acc:.4f}, TPR@0.1%FPR of "
                  f"{tpr_at(fpr, tpr, .001):.4f}")
        with open(os.path.join(self.dir, 'result.json'), 'w') as f:
            json.dump(res, f, indent=2)
        self.curves = curves
        return res

    def plot(self, path, title):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 4))
        for key, (fpr, tpr, legend) in self.curves.items():
            plt.plot(fpr, tpr, label=f"{legend} auc={auc(fpr, tpr):.3f}")
        plt.semilogx()
        plt.semilogy()
        plt.xlim(1e-5, 1)
        plt.ylim(1e-5, 1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.plot([0, 1], [0, 1], ls='--', color='gray')
        plt.title(title, fontsize=9)
        plt.legend(fontsize=6)
        plt.tight_layout()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, dpi=150)
        plt.close()

    def run(self):
        self.build()
        return self.evaluate()
