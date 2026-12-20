#!/usr/bin/env python3
import argparse
import glob
import math
import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class LOLDataset(Dataset):
    def __init__(self, root_dir: str, height: int = 240, width: int = 320):
        self.low_paths = sorted(glob.glob(os.path.join(root_dir, "low", "*")))
        self.high_paths = sorted(glob.glob(os.path.join(root_dir, "high", "*")))
        self.size = (width, height)

    def __len__(self):
        return len(self.low_paths)

    def __getitem__(self, idx):
        low = Image.open(self.low_paths[idx]).convert("RGB").resize(self.size, Image.BILINEAR)
        high = Image.open(self.high_paths[idx]).convert("RGB").resize(self.size, Image.BILINEAR)
        low_t = torch.from_numpy(np.asarray(low, dtype=np.float32) / 255.0).permute(2, 0, 1)
        high_t = torch.from_numpy(np.asarray(high, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return low_t, high_t


class CSDN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1, groups=in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class ZeroDCEPP(nn.Module):
    """TIDL uyumlu saf konvolusyonel Zero-DCE++ (11.299 parametre)."""

    def __init__(self, nf: int = 32, iterations: int = 8):
        super().__init__()
        self.iterations = iterations
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, nf, kernel_size=3, stride=1, padding=1)
        self.e_conv2 = CSDN(nf, nf)
        self.e_conv3 = CSDN(nf, nf)
        self.e_conv4 = CSDN(nf, nf)
        self.e_conv5 = CSDN(nf * 2, nf)
        self.e_conv6 = CSDN(nf * 2, nf)
        self.e_conv7 = CSDN(nf * 2, 3)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curve = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        out = x
        for _ in range(self.iterations):
            out = out + curve * (out * out - out)
        return torch.clamp(out, 0.0, 1.0)


def tv_loss(x: torch.Tensor) -> torch.Tensor:
    dh = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    dw = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return dh + dw


def calc_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    return 100.0 if mse == 0 else 10.0 * math.log10(1.0 / mse)


def main():
    parser = argparse.ArgumentParser(description="Zero-DCE++ v1 egitim ve ONNX donusturme")
    parser.add_argument("--data-dir", required=True, help="our485/ ve eval15/ iceren LOL dataset klasoru")
    parser.add_argument("--output", default="zero_dce_pp_240x320.onnx")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        LOLDataset(os.path.join(args.data_dir, "our485")),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        LOLDataset(os.path.join(args.data_dir, "eval15")),
        batch_size=1,
        shuffle=False,
    )

    model = ZeroDCEPP().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Cihaz: {device} | Parametre sayisi: {param_count}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    l1_loss = nn.L1Loss()

    best_psnr = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for low, high in train_loader:
            low, high = low.to(device), high.to(device)
            pred = model(low)
            loss = l1_loss(pred, high) + 0.05 * tv_loss(pred)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        psnrs = []
        with torch.no_grad():
            for low, high in val_loader:
                pred = model(low.to(device))
                psnrs.append(calc_psnr(pred, high.to(device)))
        mean_psnr = float(np.mean(psnrs))
        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | Eval15 PSNR: {mean_psnr:.2f} dB (En iyi: {best_psnr:.2f} dB)")

    model.load_state_dict(best_state)
    model.cpu().eval()
    dummy = torch.randn(1, 3, 240, 320)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        opset_version=13,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )
    print(f"ONNX kaydedildi: {args.output} ({os.path.getsize(args.output) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()