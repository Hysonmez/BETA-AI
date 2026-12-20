"""İvmeölçer (SeismicNetTiny) eğitim, SNR eğrisi analizi, ONNX export ve kalibrasyon betiği."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.imu_onuc import (
    DEFAULT_FS,
    WINDOW_SEC,
    build_frontend_config,
    extract_features,
    save_frontend_config,
)
from training.dataset import (
    ClipCache,
    SeismicWindowDataset,
    assert_no_location_leakage,
    load_metadata,
    mix_with_noise_snr,
    parse_label,
)
from training.model import SeismicNetTiny, count_parameters

TIDL_FRIENDLY_OPS = {
    "Conv",
    "BatchNormalization",
    "Relu",
    "Clip",
    "Constant",
    "MaxPool",
    "AveragePool",
    "Flatten",
    "Gemm",
    "Identity",
    "MatMul",
    "Add",
    "Dropout",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds: List[int] = []
    targets: List[int] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            pred = torch.argmax(logits, dim=1).cpu().numpy().tolist()
            preds.extend(pred)
            targets.extend(y.numpy().tolist())
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return macro_f1, y_true, y_pred


def evaluate_snr_curve(
    model: nn.Module,
    test_rows: List[Dict[str, str]],
    cache: ClipCache,
    frontend_mode: str,
    device: torch.device,
    snr_levels: Tuple[int, ...] = (-10, -5, 0, 5, 10, 20),
    seed: int = 42,
) -> Dict[str, float]:
    """Test pozitiflerini test arka planlarıyla belirli SNR dilimlerinde karıştırıp F1 ölçer."""
    rng = np.random.default_rng(seed)
    win_n = int(round(DEFAULT_FS * WINDOW_SEC))
    pos_rows = [r for r in test_rows if parse_label(r["label"]) == 1]
    neg_rows = [r for r in test_rows if parse_label(r["label"]) == 0]
    if not pos_rows or not neg_rows:
        return {}

    def _center(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] <= win_n:
            out = np.zeros((win_n, 3), dtype=np.float32)
            out[: arr.shape[0]] = arr
            return out
        s = (arr.shape[0] - win_n) // 2
        return arr[s : s + win_n]

    results: Dict[str, float] = {}
    model.eval()
    for snr_db in snr_levels:
        xs: List[np.ndarray] = []
        ys: List[int] = []
        for row in pos_rows:
            sig = _center(cache.get_accel(row["filepath"]))
            neg_row = neg_rows[int(rng.integers(0, len(neg_rows)))]
            noi = _center(cache.get_accel(neg_row["filepath"]))
            mixed = mix_with_noise_snr(sig, noi, snr_db=float(snr_db), fs=DEFAULT_FS)
            xs.append(extract_features(mixed, fs=DEFAULT_FS, mode=frontend_mode))
            ys.append(1)
        for row in neg_rows:
            noi = _center(cache.get_accel(row["filepath"]))
            xs.append(extract_features(noi, fs=DEFAULT_FS, mode=frontend_mode))
            ys.append(0)

        batch_x = torch.from_numpy(np.stack(xs, axis=0)).to(device)
        with torch.no_grad():
            pred = torch.argmax(model(batch_x), dim=1).cpu().numpy()
        f1 = float(f1_score(np.asarray(ys), pred, average="macro", zero_division=0))
        results[str(snr_db)] = round(f1, 4)
    return results


def plot_snr_curve(snr_curve: Dict[str, float], out_path: Path) -> None:
    if not snr_curve:
        return
    snrs = [int(k) for k in snr_curve.keys()]
    f1s = [snr_curve[str(k)] for k in snrs]
    plt.figure(figsize=(6.5, 4.0))
    plt.plot(snrs, f1s, marker="o", linewidth=2, color="#0f766e")
    plt.ylim(0.0, 1.05)
    plt.xlabel("SNR (dB)")
    plt.ylabel("Makro F1")
    plt.title("Gürültü Düzeyine Göre Başarım Eğrisi (ICM-20948)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def export_and_verify_onnx(model: nn.Module, onnx_path: Path) -> Dict[str, object]:
    """Sabit şekilli [1, 3, 32, 32] ONNX çıkarır, operatörleri ve ORT eşliğini doğrular."""
    model.eval()
    dummy = torch.randn(1, 3, 32, 32, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = {
        "export_params": True,
        "opset_version": 11,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": None,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    onnx_model = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path)))
    onnx.save(onnx_model, str(onnx_path))
    onnx.checker.check_model(onnx_model)
    ops = sorted({node.op_type for node in onnx_model.graph.node})
    unsupported = [op for op in ops if op not in TIDL_FRIENDLY_OPS]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_np = np.random.default_rng(123).normal(size=(1, 3, 32, 32)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_np)).numpy()
    ort_out = sess.run(None, {"input": test_np})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    return {
        "ops": ops,
        "unsupported_tidl_ops": unsupported,
        "max_abs_diff_pt_vs_ort": round(max_diff, 8),
    }


def build_calibration_array(
    train_rows: List[Dict[str, str]],
    cache: ClipCache,
    frontend_mode: str,
    total_samples: int = 150,
    seed: int = 42,
) -> np.ndarray:
    """TIDL INT8 kalibrasyonu için her sınıf ve SNR diliminden dengeli tensörler üretir."""
    rng = np.random.default_rng(seed)
    win_n = int(round(DEFAULT_FS * WINDOW_SEC))
    pos_rows = [r for r in train_rows if parse_label(r["label"]) == 1]
    neg_rows = [r for r in train_rows if parse_label(r["label"]) == 0]
    snrs = [-10.0, -5.0, 0.0, 5.0, 10.0, 20.0]

    def _rand_win(row: Dict[str, str]) -> np.ndarray:
        arr = cache.get_accel(row["filepath"])
        if arr.shape[0] <= win_n:
            out = np.zeros((win_n, 3), dtype=np.float32)
            out[: arr.shape[0]] = arr
            return out
        s = int(rng.integers(0, arr.shape[0] - win_n + 1))
        return arr[s : s + win_n]

    half = total_samples // 2
    tensors: List[np.ndarray] = []
    for i in range(half):
        if pos_rows and neg_rows:
            p_row = pos_rows[i % len(pos_rows)]
            n_row = neg_rows[int(rng.integers(0, len(neg_rows)))]
            snr = snrs[i % len(snrs)]
            mixed = mix_with_noise_snr(_rand_win(p_row), _rand_win(n_row), snr_db=snr, fs=DEFAULT_FS)
            tensors.append(extract_features(mixed, fs=DEFAULT_FS, mode=frontend_mode))
    while len(tensors) < total_samples and neg_rows:
        n_row = neg_rows[len(tensors) % len(neg_rows)]
        tensors.append(extract_features(_rand_win(n_row), fs=DEFAULT_FS, mode=frontend_mode))

    return np.stack(tensors[:total_samples], axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemstone Audio-SAR İvmeölçer Eğitim Betiği")
    parser.add_argument("--data-dir", required=True, help="Veri seti kök dizini")
    parser.add_argument("--metadata", required=True, help="metadata.csv dosya yolu")
    parser.add_argument("--out-dir", default="outputs/full", help="Çıktı klasörü")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--frontend", choices=["full", "log_stft"], default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calib-samples", type=int, default=150)
    parser.add_argument("--snr-min", type=float, default=-10.0, help="Eğitim SNR karışım alt sınırı (dB)")
    parser.add_argument("--init-weights", default="", help="Ön-eğitimli ağırlık dosyası (.pt) ile warm-start")
    parser.add_argument("--train-multiplier", type=int, default=4, help="Epoch başına örnek çarpanı")
    parser.add_argument("--allow-shared-location", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    model_dir = out_dir / "model"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    rows = load_metadata(args.metadata)
    assert_no_location_leakage(rows, allow_shared=args.allow_shared_location)

    train_rows = [r for r in rows if r.get("split", "").strip().lower() == "train"]
    val_rows = [r for r in rows if r.get("split", "").strip().lower() == "val"]
    test_rows = [r for r in rows if r.get("split", "").strip().lower() == "test"]
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("metadata.csv içinde train, val ve test kümelerinin tamamı bulunmalıdır.")

    cache = ClipCache(args.data_dir, target_fs=DEFAULT_FS)
    train_ds = SeismicWindowDataset(
        train_rows,
        cache=cache,
        frontend_mode=args.frontend,
        augment=True,
        snr_range=(float(args.snr_min), 20.0),
        seed=args.seed,
        samples_per_epoch=max(len(train_rows) * args.train_multiplier, args.batch_size * 4),
    )
    val_ds = SeismicWindowDataset(val_rows, cache=cache, frontend_mode=args.frontend, augment=False, seed=args.seed + 1)
    test_ds = SeismicWindowDataset(test_rows, cache=cache, frontend_mode=args.frontend, augment=False, seed=args.seed + 2)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    train_labels = [parse_label(r["label"]) for r in train_rows]
    c0 = max(1, train_labels.count(0))
    c1 = max(1, train_labels.count(1))
    total = float(c0 + c1)
    class_weights = torch.tensor([total / (2.0 * c0), total / (2.0 * c1)], dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeismicNetTiny(num_classes=2, dropout=0.2).to(device)
    if args.init_weights and Path(args.init_weights).is_file():
        model.load_state_dict(torch.load(args.init_weights, map_location=device))
        print(f"[WARM-START] Ön-eğitimli ağırlıklar yüklendi: {args.init_weights}")
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_f1 = -1.0
    best_path = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        val_f1, _, _ = evaluate_loader(model, val_loader, device)
        avg_loss = running_loss / max(1, len(train_ds))
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_path)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[Epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} val_macro_f1={val_f1:.4f} best={best_val_f1:.4f}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    model_cpu = model.to("cpu").eval()
    test_f1, y_true, y_pred = evaluate_loader(model_cpu, test_loader, torch.device("cpu"))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["arka_plan", "darbe_vurus"],
        output_dict=True,
        zero_division=0,
    )

    snr_curve = evaluate_snr_curve(model_cpu, test_rows, cache, args.frontend, torch.device("cpu"), seed=args.seed)
    plot_snr_curve(snr_curve, out_dir / "snr_f1_curve.png")

    onnx_path = model_dir / "seismic_net.onnx"
    onnx_info = export_and_verify_onnx(model_cpu, onnx_path)
    if onnx_info["unsupported_tidl_ops"]:
        raise RuntimeError(f"TIDL uyumsuz operatör tespit edildi: {onnx_info['unsupported_tidl_ops']}")

    calib_arr = build_calibration_array(train_rows, cache, args.frontend, total_samples=args.calib_samples, seed=args.seed)
    np.save(model_dir / "calibration_data.npy", calib_arr)

    frontend_cfg = build_frontend_config(mode=args.frontend, fs=DEFAULT_FS)
    save_frontend_config(model_dir / "frontend_config.json", frontend_cfg)

    report = {
        "model": "SeismicNetTiny",
        "parameters": count_parameters(model_cpu),
        "frontend_mode": args.frontend,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_macro_f1": round(test_f1, 4),
        "confusion_matrix": cm,
        "classification_report": cls_rep,
        "snr_f1_curve": snr_curve,
        "onnx_verification": onnx_info,
        "calibration_shape": list(calib_arr.shape),
        "counts": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[TAMAM] Test Makro F1: {test_f1:.4f} | Parametre: {report['parameters']} | ONNX ops: {onnx_info['ops']}")


if __name__ == "__main__":
    main()
