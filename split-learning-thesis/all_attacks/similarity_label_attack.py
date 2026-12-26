import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn import preprocessing
from scipy.optimize import linear_sum_assignment

from config import Config

SIM_PCA_COMPONENTS = 256
SIM_LR = 1e-3
SIM_MAX_BATCHES = 400


def extract_targets(base_dataset):
    targets = getattr(base_dataset, 'targets', None)
    if targets is None:
        targets = [base_dataset[i][1] for i in range(len(base_dataset))]
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    return np.asarray(targets)


def cluster_to_label_mapping(true_labels, clusters, n_classes):
    w = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, c in zip(true_labels, clusters):
        w[int(t), int(c)] += 1
    row, col = linear_sum_assignment(w.max() - w)
    mapping = {int(c): int(t) for t, c in zip(row, col)}
    return mapping, w


def cluster_labels(feats, labels, num_classes, distance='cosine', seed=0):
    if feats.shape[1] > SIM_PCA_COMPONENTS:
        comps = min(SIM_PCA_COMPONENTS, feats.shape[0], feats.shape[1])
        feats = PCA(n_components=comps, random_state=seed).fit_transform(feats)
    if distance == 'cosine':
        feats = preprocessing.normalize(feats)
    rng = np.random.RandomState(seed)
    init = []
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        init.append(feats[rng.choice(idx)] if len(idx) else feats[rng.choice(len(feats))])
    km = KMeans(n_clusters=num_classes, init=np.vstack(init), n_init=1, random_state=seed).fit(feats)
    mapping, w = cluster_to_label_mapping(labels, km.labels_, num_classes)
    pred = np.array([mapping.get(int(c), -1) for c in km.labels_])
    per_class = [float(np.mean(pred[labels == c] == c)) for c in range(num_classes) if np.any(labels == c)]
    summary = {'cluster_accuracy': float(np.mean(pred == labels)), 'chance': 1.0 / num_classes,
               'distance': distance, 'n_samples': int(len(labels)), 'worst_class_accuracy': float(min(per_class))}
    return summary, w


class SimilarityLabelInferenceAttack:

    def __init__(self, client_model, server_model, dataset=Config.DATASET, num_classes=Config.NUM_CLASSES,
                 distance='cosine', victim='gradient', learning_rate=SIM_LR):
        self.device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
        self.dataset = dataset
        self.num_classes = num_classes
        self.distance = distance
        self.victim = victim
        self.in_channels = 1 if dataset == 'MNIST' else 3
        self.image_size = 28 if dataset == 'MNIST' else 32

        self.client_model = client_model.to(self.device)
        self.server_model = server_model.to(self.device)
        self._materialise()

        self.client_optimizer = optim.Adam(self.client_model.parameters(), lr=learning_rate)
        self.server_optimizer = optim.Adam(self.server_model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        self.history = {'iteration': [], 'train_loss': []}
        os.makedirs(Config.RESULTS_DIR, exist_ok=True)

        print("\n" + "=" * 60)
        print("   SIMILARITY-BASED LABEL INFERENCE (CLUSTERING)")
        print("=" * 60)
        print("  Reference     : Liu et al., 2022 (official code)")
        print(f"  Dataset       : {dataset}")
        print(f"  Cut layer     : {Config.CUT_LAYER}")
        print(f"  Victim signal : cut-layer {victim} | distance {distance}")
        print(f"  Classes       : {num_classes} (one known sample per class seeds k-means)")

    def _materialise(self):
        dummy = torch.zeros(2, self.in_channels, self.image_size, self.image_size, device=self.device)
        with torch.no_grad():
            self.server_model(self.client_model(dummy))

    def run(self, train_loader, epochs=1):
        print(f"\n  Collecting cut-layer {self.victim} for clustering over {epochs} epoch(s)...")
        feats = []
        labels = []
        iteration = 0
        for epoch in range(epochs):
            self.client_model.train()
            self.server_model.train()
            progress = tqdm(train_loader, desc=f"  Sim epoch [{epoch+1}/{epochs}]", leave=False)
            for batch_idx, (inputs, y) in enumerate(progress):
                if batch_idx >= SIM_MAX_BATCHES:
                    break
                inputs = inputs.to(self.device)
                y = y.to(self.device)

                self.client_optimizer.zero_grad()
                smashed = self.client_model(inputs)
                smashed_server = smashed.detach().requires_grad_(True)
                self.server_optimizer.zero_grad()
                logits = self.server_model(smashed_server)
                loss = self.criterion(logits, y)
                loss.backward()
                self.server_optimizer.step()

                if self.victim == 'gradient':
                    signal = smashed_server.grad.detach().flatten(1)
                else:
                    signal = smashed.detach().flatten(1)

                smashed.backward(smashed_server.grad)
                self.client_optimizer.step()

                feats.append(signal.cpu().numpy().astype('float32'))
                labels.append(y.cpu().numpy())
                self.history['iteration'].append(iteration)
                self.history['train_loss'].append(float(loss.item()))
                iteration += 1

        feats = np.concatenate(feats)
        labels = np.concatenate(labels)
        return self._cluster(feats, labels)

    def _cluster(self, feats, labels):
        summary, w = cluster_labels(feats, labels, self.num_classes, self.distance)
        summary['victim'] = self.victim
        print("\n" + "=" * 60)
        print("   SIMILARITY LABEL INFERENCE RESULTS")
        print("=" * 60)
        print(f"  Cluster accuracy (label recovery) : {summary['cluster_accuracy']:.4f}")
        print(f"  Chance level                      : {summary['chance']:.4f}")
        print(f"  Worst-class accuracy              : {summary['worst_class_accuracy']:.4f}")
        print("=" * 60)
        self._confusion = w
        return summary

    def save_visualization(self, tag='no_defense'):
        if not hasattr(self, '_confusion'):
            return
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(self._confusion, cmap='Blues')
        ax.set_xlabel('cluster')
        ax.set_ylabel('true label')
        ax.set_title(f'Similarity label inference -- {tag.replace("_", " ").title()}\n'
                     f'{self.dataset} | Cut Layer {Config.CUT_LAYER}', fontsize=11, fontweight='bold')
        fig.colorbar(im, ax=ax)
        save_path = f"{Config.RESULTS_DIR}/similarity_label_{tag}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Visualization saved -> {save_path}")