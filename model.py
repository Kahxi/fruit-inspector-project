"""CNN architecture for fruit freshness classification (Task 2.2).

FruitNet: 5 x [Conv3x3 - BatchNorm - ReLU - MaxPool] -> Global-Average-Pool -> Dropout -> Linear.
~0.5 M parameters, ~100 M multiply-adds per 80x80 image, so it trains on a single CPU core.
No pretrained weights are used (offline environment), the network is trained from scratch.
"""

import torch
import torch.nn as nn

CHANNELS = (32, 64, 128, 192, 256)


def conv_block(c_in, c_out, pool=True):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class FruitNet(nn.Module):
    def __init__(self, n_classes=6, dropout=0.3, channels=CHANNELS):
        super().__init__()
        blocks, c_in = [], 3
        for i, c in enumerate(channels):
            blocks.append(conv_block(c_in, c, pool=i < len(channels) - 1))
            c_in = c
        self.features = nn.Sequential(*blocks)  # last block has no pool -> Grad-CAM target
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
