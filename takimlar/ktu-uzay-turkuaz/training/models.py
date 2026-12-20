"""Student and teacher networks (PC only; needs torch + torchvision)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Student(nn.Module):
    """ResNet18 trunk up to layer3 plus a small head. Every op is a plain TIDL-supported layer
    (Conv, BatchNorm, Relu, MaxPool, Add, Resize-nearest, Concat on channels)."""

    def __init__(self, emb_dim=128, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.head = nn.Conv2d(128 + 256, emb_dim, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)                 # (B, 128, H/8,  W/8)
        f3 = self.layer3(f2)                # (B, 256, H/16, W/16)
        return self.head(torch.cat([f2, self.up(f3)], dim=1))   # (B, D, H/8, W/8)

    def backbone_parameters(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3):
            yield from m.parameters()


class Teacher(nn.Module):
    """Frozen WideResNet50-2. Produces the PatchCore-style 1536-d patch embedding."""

    def __init__(self):
        super().__init__()
        w = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1")
        self.stem = nn.Sequential(w.conv1, w.bn1, w.relu, w.maxpool)
        self.layer1, self.layer2, self.layer3 = w.layer1, w.layer2, w.layer3
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):     # always frozen (BatchNorm in eval mode)
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)                 # (B, 512,  H/8,  W/8)
        f3 = self.layer3(f2)                # (B, 1024, H/16, W/16)
        return torch.cat([self.pool(f2), self.up(self.pool(f3))], dim=1)   # (B, 1536, H/8, W/8)


class ResNet18Baseline(nn.Module):
    """Baseline A: ImageNet ResNet18, layer2 + layer3 (3x3 average), fixed random projection
    to emb_dim. No training at all."""

    def __init__(self, emb_dim=128, seed=0):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(384, emb_dim, generator=g) / emb_dim ** 0.5)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), scale_factor=2, mode="nearest")
        f = torch.cat([f2, f3], 1)                       # (B, 384, h, w)
        return torch.einsum("bchw,cd->bdhw", f, self.proj)


class Projection(nn.Module):
    """PCA projection of teacher features: (x - mean) @ W * scale, as a 1x1 conv."""

    def __init__(self, mean, W, scale):
        super().__init__()
        self.register_buffer("mean", mean.float())      # (C,)
        self.register_buffer("W", W.float())            # (C, D)
        self.scale = float(scale)

    def forward(self, t):
        t = t - self.mean[None, :, None, None]
        return torch.einsum("bchw,cd->bdhw", t, self.W) * self.scale
