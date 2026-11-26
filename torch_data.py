"""On-the-fly augmentation + normalisation + DataLoaders (Task 2.1, stages 'augment' and 'scale')."""

from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T

TRAIN_SIZE = 80  # cached crops are 96x96; the network sees 80x80 (random-resized crop / centre crop)


class AddGaussianNoise(torch.nn.Module):
    """Noise injection (std in [0,1] pixel units) - simulates sensor noise."""

    def __init__(self, std=0.03, p=0.3):
        super().__init__()
        self.std, self.p = std, p

    def forward(self, x):
        if torch.rand(1).item() < self.p:
            x = x + torch.randn_like(x) * self.std
        return x


def make_transforms(mean, std, train):
    norm = T.Normalize(mean, std)
    if train:
        return T.Compose(
            [
                T.ToImage(),
                T.RandomResizedCrop(TRAIN_SIZE, scale=(0.6, 1.0), ratio=(0.85, 1.18), antialias=True),  # scaling
                T.RandomHorizontalFlip(),
                T.RandomRotation(25, fill=114),  # rotation
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.03),  # lighting
                T.ToDtype(torch.float32, scale=True),
                AddGaussianNoise(),  # noise injection
                norm,
                T.RandomErasing(p=0.25, scale=(0.02, 0.1), value=0),  # occlusion
            ]
        )
    return T.Compose([T.ToImage(), T.Resize(TRAIN_SIZE, antialias=True), T.ToDtype(torch.float32, scale=True), norm])


class FruitDataset(Dataset):
    def __init__(self, X_rgb, labels, transform):
        self.X, self.y, self.tf = X_rgb, np.asarray(labels), transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(self.X[i]), int(self.y[i])


def channel_stats(X_rgb):
    """Per-channel mean/std on the TRAIN split only (no information leaks from val/test)."""
    x = X_rgb.astype(np.float32) / 255.0
    return x.mean((0, 1, 2)).tolist(), x.std((0, 1, 2)).tolist()


def make_loaders(X_bgr, meta, batch_size=64, num_workers=0):
    X = X_bgr[..., ::-1].copy()  # BGR (OpenCV) -> RGB
    tr, va, te = [(meta.split == s).values for s in ("train", "val", "test")]
    mean, std = channel_stats(X[tr])
    ds = {
        k: FruitDataset(X[m], meta.label.values[m], make_transforms(mean, std, k == "train"))
        for k, m in (("train", tr), ("val", va), ("test", te))
    }
    counts = np.bincount(meta.label.values[tr], minlength=6)
    loaders = {
        k: DataLoader(v, batch_size=batch_size, shuffle=(k == "train"), num_workers=num_workers)
        for k, v in ds.items()
    }
    return loaders, dict(mean=mean, std=std, class_counts=counts.tolist())
