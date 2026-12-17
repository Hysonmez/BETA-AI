#!/usr/bin/env python3
"""DecoyGuard-Edge MobileNetV3-Small Eğitim ve TIDL-Uyumlu ONNX Dışa Aktarım Betiği.

Google Colab GPU (CUDA) veya lokal CPU/GPU üzerinde çalışır.
TI AM67A NPU (TIDLExecutionProvider) uyumluluğu için:
  - Hardswish aktivasyonlarını standart ReLU ile değiştirir (NPU offload oranını maksimize eder).
  - Sabit batch=1 ve 224x224 girişle opset=12 ONNX modeli (`model/decoy_classifier.onnx`) üretir.
  - ONNX dosyasını `onnx.checker` + `onnxruntime` ile doğrular ve SHA256 özetini raporlar.

Kullanım:
    python3 src/train_classifier.py --data-dir data/processed --epochs 25 --onnx-out model/decoy_classifier.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

CLASSES = ["real_sam", "decoy_sam", "real_jet", "decoy_jet"]
DECOY_INDICES = {1, 3}  # decoy_sam, decoy_jet

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def replace_activations_for_tidl(module: nn.Module) -> nn.Module:
    """TI AM67A TIDL uyumluluğu için Hardswish -> ReLU ve Hardsigmoid -> Sigmoid dönüştürür.

    Ayrıca modeldeki tüm alt modüllerde `inplace=False` yaparak residual/SE
    bağlantılarındaki gradyan çakışmalarını kesin olarak önler.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Hardswish):
            setattr(module, name, nn.ReLU(inplace=False))
        elif isinstance(child, nn.Hardsigmoid):
            setattr(module, name, nn.Sigmoid())
        else:
            replace_activations_for_tidl(child)
    for m in module.modules():
        if hasattr(m, "inplace"):
            m.inplace = False
    return module


def build_model(num_classes: int = 4, pretrained: bool = True, tidl_friendly: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    if tidl_friendly:
        replace_activations_for_tidl(model)

    return model


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # İkili maket yakalama duyarlılığı (decoy_recall): makete mühimmat harcamama metriği
    y_true_decoy = [1 if y in DECOY_INDICES else 0 for y in y_true]
    y_pred_decoy = [1 if y in DECOY_INDICES else 0 for y in y_pred]
    decoy_rec = float(recall_score(y_true_decoy, y_pred_decoy, zero_division=0))

    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_mac, 4),
        "decoy_recall": round(decoy_rec, 4),
    }


def evaluate_epoch(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())
    return compute_metrics(y_true, y_pred)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def export_to_onnx(
    model: nn.Module,
    onnx_path: Path,
    img_size: int = 224,
    opset: int = 12,
) -> None:
    """Sabit batch=1 ve opset=12 ile TIDL uyumlu ONNX dosyası üretir ve doğrular."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    digest = sha256_file(onnx_path)
    print(f"\n[ONNX] Kaydedildi: {onnx_path} ({size_mb:.2f} MB)")
    print(f"[ONNX] SHA256: {digest}")

    try:
        import onnx

        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        op_types = sorted({node.op_type for node in onnx_model.graph.node})
        print(f"[ONNX] Doğrulama OK | Kullanılan operatörler: {', '.join(op_types)}")
    except ImportError:
        print("[UYARI] onnx paketi kurulu değil, şema doğrulaması atlandı.")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["logits"], {"input": dummy.numpy()})[0]
        with torch.no_grad():
            pt_out = model_cpu(dummy).numpy()
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[ORT] PyTorch vs ONNXRuntime max fark: {max_diff:.6f}")
    except ImportError:
        print("[UYARI] onnxruntime kurulu değil, sayısal tutarlılık testi atlandı.")


def build_fixed_class_dataset(split_dir: Path, transform: transforms.Compose) -> datasets.ImageFolder:
    """Sınıf indekslerini her zaman sabit CLASSES sırasına (0..3) eşler."""
    ds = datasets.ImageFolder(str(split_dir), transform=transform)
    class_to_fixed = {name: idx for idx, name in enumerate(CLASSES)}
    old_to_new = {old_idx: class_to_fixed[cls_name] for cls_name, old_idx in ds.class_to_idx.items()}
    ds.samples = [(path, old_to_new[target]) for path, target in ds.samples]
    ds.targets = [old_to_new[t] for t in ds.targets]
    ds.classes = list(CLASSES)
    ds.class_to_idx = class_to_fixed
    return ds


def train(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Eğitim cihazı: {device}")

    train_tf = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    train_ds = build_fixed_class_dataset(args.data_dir / "train", train_tf)
    val_ds = build_fixed_class_dataset(args.data_dir / "val", val_tf)
    print(f"Örnek sayıları | train: {len(train_ds)} | val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        num_classes=len(CLASSES),
        pretrained=not args.no_pretrained,
        tidl_friendly=not args.keep_hardswish,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    best_pt = args.pt_out
    best_pt.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))
        val_metrics = evaluate_epoch(model, val_loader, device)

        marker = ""
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "img_size": args.img_size,
                    "tidl_friendly": not args.keep_hardswish,
                    "val_metrics": val_metrics,
                },
                best_pt,
            )
            marker = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss: {train_loss:.4f} | "
            f"val_acc: {val_metrics['accuracy']:.4f} | val_f1: {val_metrics['f1_macro']:.4f} | "
            f"decoy_rec: {val_metrics['decoy_recall']:.4f}{marker}"
        )

    elapsed = time.monotonic() - start_time
    print(f"\nEğitim tamamlandı ({elapsed:.1f} sn). En iyi val_f1_macro: {best_f1:.4f}")

    # En iyi ağırlığı yükleyip ONNX dışa aktar
    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    export_to_onnx(model, args.onnx_out, img_size=args.img_size, opset=args.opset)

    meta_path = args.onnx_out.parent / "classes.json"
    meta_path.write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "img_size": args.img_size,
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
                "opset": args.opset,
                "best_val_metrics": ckpt["val_metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[META] Sınıf ve ön işleme bilgisi yazıldı: {meta_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MobileNetV3-Small eğitimi ve TIDL-uyumlu ONNX export.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"), help="train/ ve val/ içeren klasör")
    parser.add_argument("--epochs", type=int, default=25, help="Eğitim epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch boyutu")
    parser.add_argument("--lr", type=float, default=3e-4, help="Öğrenme oranı")
    parser.add_argument("--img-size", type=int, default=224, help="Giriş görüntü boyutu")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset sürümü (TIDL için 12)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader işçi sayısı")
    parser.add_argument("--no-pretrained", action="store_true", help="ImageNet ön ağırlıklarını kullanma")
    parser.add_argument("--keep-hardswish", action="store_true", help="Hardswish aktivasyonlarını koru")
    parser.add_argument("--pt-out", type=Path, default=Path("training/best_classifier.pt"), help="En iyi .pt çıktı yolu")
    parser.add_argument(
        "--onnx-out",
        type=Path,
        default=Path("model/decoy_classifier.onnx"),
        help="Dışa aktarılacak ONNX modeli",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
