
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from config import Config
from all_model.kagn_models import KAGNClientModel, KAGNServerModel
from all_model.pyramid_cnn import PyramidCNNClientModel, PyramidCNNServerModel


NORM_STATS = {
    'CIFAR10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    'MNIST':   ((0.1307,), (0.3081,)),
}
SUPPORTED_MODELS = ('PyramidCNN', 'KAGN')
SUPPORTED_DATASETS = ('CIFAR10', 'MNIST')


def get_device():
    return torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dataset_meta(dataset):
    if dataset == 'CIFAR10':
        return 3, 32
    if dataset == 'MNIST':
        return 1, 28
    raise ValueError(f"Unsupported dataset {dataset}; use one of {SUPPORTED_DATASETS}")


def denormalize(x, dataset):
    mean, std = NORM_STATS[dataset]
    mean = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return torch.clamp(x * std + mean, 0.0, 1.0)


def get_transforms(dataset):
    mean, std = NORM_STATS[dataset]
    if dataset == 'CIFAR10':
        train_t = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                      transforms.RandomHorizontalFlip(p=0.5),
                                      transforms.ToTensor(), transforms.Normalize(mean, std)])
        plain_t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    else:
        train_t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        plain_t = train_t
    return train_t, plain_t


def load_raw_datasets(dataset, root=None):
    root = root or Config.DATA_DIR
    train_t, plain_t = get_transforms(dataset)
    cls = datasets.CIFAR10 if dataset == 'CIFAR10' else datasets.MNIST
    return {
        'train_aug':   cls(root=root, train=True,  download=True, transform=train_t),
        'train_plain': cls(root=root, train=True,  download=True, transform=plain_t),
        'test_plain':  cls(root=root, train=False, download=True, transform=plain_t),
    }


def get_targets(ds):
    t = ds.targets
    if torch.is_tensor(t):
        t = t.cpu().numpy()
    return np.asarray(t)


def raw_images_float(ds):
    data = ds.data
    if torch.is_tensor(data):
        data = data.cpu().numpy()
    return np.asarray(data, dtype=np.float32) / 255.0


def make_loader(ds, indices=None, batch_size=None, shuffle=False, drop_last=False):
    if indices is not None:
        ds = Subset(ds, list(map(int, indices)))
    return DataLoader(ds, batch_size=batch_size or Config.BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=drop_last)


def stack_images(ds, indices):
    xs, ys = [], []
    for i in indices:
        x, y = ds[int(i)]
        xs.append(x)
        ys.append(int(y))
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def build_split_models(model_name, cut_layer, dataset, num_classes=None, device=None):
    in_ch, size = dataset_meta(dataset)
    num_classes = num_classes or Config.NUM_CLASSES
    device = device or get_device()
    if model_name == 'KAGN':
        client = KAGNClientModel(cut_layer=cut_layer, in_channels=in_ch, degree=Config.DEGREE)
        server = KAGNServerModel(cut_layer=cut_layer, num_classes=num_classes,
                                 in_channels=in_ch, degree=Config.DEGREE)
    elif model_name == 'PyramidCNN':
        client = PyramidCNNClientModel(cut_layer=cut_layer, in_channels=in_ch)
        server = PyramidCNNServerModel(cut_layer=cut_layer, num_classes=num_classes, in_channels=in_ch)
    else:
        raise ValueError(f"Unsupported model {model_name}; use one of {SUPPORTED_MODELS}")
    client, server = client.to(device), server.to(device)
    with torch.no_grad():
        client.eval(); server.eval()
        server(client(torch.zeros(2, in_ch, size, size, device=device)))
    return client, server


def build_client(model_name, cut_layer, dataset, device=None):
    return build_split_models(model_name, cut_layer, dataset, device=device)[0]


def smashed_shape(client, dataset, device=None):
    in_ch, size = dataset_meta(dataset)
    device = device or next(client.parameters()).device
    was_training = client.training
    client.eval()
    with torch.no_grad():
        s = client(torch.zeros(1, in_ch, size, size, device=device)).shape
    client.train(was_training)
    return tuple(s[1:])


def env_checkpoint_path(model_name, dataset):
    return f"{Config.SAVE_DIR}/best_{model_name.lower()}_sl_{dataset}.pth"


def try_load_checkpoint(client, server, path, cut_layer, device):
    if not os.path.exists(path):
        return False
    ckpt = torch.load(path, map_location=device)
    if ckpt.get('cut_layer', cut_layer) != cut_layer:
        print(f"  [!] {path} was trained at cut {ckpt.get('cut_layer')}, not {cut_layer}; ignoring it.")
        return False
    try:
        client.load_state_dict(ckpt['client_state'])
        server.load_state_dict(ckpt['server_state'])
    except RuntimeError as e:
        print(f"  [!] {path} does not fit this model ({e.__class__.__name__}); ignoring it.")
        return False
    print(f"  [OK] loaded clean checkpoint {path}")
    return True


def split_step(client, server, c_opt, s_opt, criterion, x, y):
    c_opt.zero_grad()
    smashed = client(x)
    smashed_srv = smashed.detach().requires_grad_(True)
    s_opt.zero_grad()
    out = server(smashed_srv)
    loss = criterion(out, y)
    loss.backward()
    s_opt.step()
    smashed.backward(smashed_srv.grad)
    c_opt.step()
    return loss.item(), out.detach()


@torch.no_grad()
def evaluate_accuracy(client, server, loader, device, client_forward=None):
    client.eval(); server.eval()
    fwd = client_forward or client
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = server(fwd(x)).argmax(1)
        correct += pred.eq(y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)


def train_split_model(client, server, train_loader, eval_loader, epochs, device,
                      lr=None, scheduler_on='eval_acc', desc='SL'):
    lr = lr or Config.LEARNING_RATE
    c_opt = optim.Adam(client.parameters(), lr=lr)
    s_opt = optim.Adam(server.parameters(), lr=lr)
    mode = 'max' if scheduler_on == 'eval_acc' else 'min'
    c_sch = optim.lr_scheduler.ReduceLROnPlateau(c_opt, mode=mode, patience=5, factor=0.5)
    s_sch = optim.lr_scheduler.ReduceLROnPlateau(s_opt, mode=mode, patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    history = []
    for ep in range(epochs):
        client.train(); server.train()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"  {desc} epoch {ep + 1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            loss, out = split_step(client, server, c_opt, s_opt, criterion, x, y)
            run_loss += loss
            correct += out.argmax(1).eq(y).sum().item()
            total += y.numel()
        train_loss = run_loss / max(len(train_loader), 1)
        train_acc = 100.0 * correct / max(total, 1)
        eval_acc = evaluate_accuracy(client, server, eval_loader, device) if eval_loader is not None else float('nan')
        metric = eval_acc if scheduler_on == 'eval_acc' else train_loss
        c_sch.step(metric); s_sch.step(metric)
        history.append({'epoch': ep + 1, 'train_loss': train_loss, 'train_acc': train_acc, 'eval_acc': eval_acc})
        print(f"  {desc} epoch {ep + 1:3d}/{epochs} | loss {train_loss:.4f} | train {train_acc:.2f}% | eval {eval_acc:.2f}%")
    return history


class frozen_bn_stats:
    def __init__(self, module):
        self.bns = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def __enter__(self):
        self.saved = [(m.momentum, m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None)
                      for m in self.bns]
        for m in self.bns:
            m.momentum = 0.0
        return self

    def __exit__(self, *exc):
        for m, (mom, nbt) in zip(self.bns, self.saved):
            m.momentum = mom
            if nbt is not None:
                m.num_batches_tracked.copy_(nbt)
        return False


def append_rows_csv(path, rows, key_cols):
    import pandas as pd
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(subset=key_cols, keep='last')
    df.to_csv(path, index=False)
    return path
