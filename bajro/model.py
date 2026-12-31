"""A small U-Net: looks at the last hour of sky, draws the chance of a storm arriving."""
import torch
from torch import nn


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())


class StormNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        w = width
        self.down1, self.down2, self.down3 = block(4, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.middle = block(4 * w, 4 * w)
        self.up3, self.up2, self.up1 = block(8 * w, 2 * w), block(4 * w, w), block(2 * w, w)
        self.out = nn.Conv2d(w, 3, 1)
        self.shrink = nn.MaxPool2d(2)
        self.grow = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(self.shrink(a))
        c = self.down3(self.shrink(b))
        d = self.middle(self.shrink(c))
        c = self.up3(torch.cat([self.grow(d), c], 1))
        b = self.up2(torch.cat([self.grow(c), b], 1))
        a = self.up1(torch.cat([self.grow(b), a], 1))
        return self.out(a)
