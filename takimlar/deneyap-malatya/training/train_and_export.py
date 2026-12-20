"""TİD v2 NPU-uyumlu TCN eğitim, değerlendirme ve Float32/INT8 TFLite dışa aktarıcı."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

TID_EDGE_ROOT = Path(__file__).resolve().parents[2]
if str(TID_EDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(TID_EDGE_ROOT))

from tid_v2.core.schema import (
    FEATURE_DIM,
    SCHEMA_VERSION,
    TARGET_SEQ_LEN,
    get_display_name,
    load_vocab_display_names,
)
from tid_v2.core.tflite_utils import parse_tflite_output, prepare_tflite_input
from tid_v2.train.dataset import (
    build_feature_dataset,
    load_approved_records,
    split_train_val_records,
)
from tid_v2.train.models import build_tcn_model

DEFAULT_RAW_DIR = TID_EDGE_ROOT / "tid_v2" / "data" / "raw"
DEFAULT_OUT_DIR = TID_EDGE_ROOT / "tid_v2" / "artifacts" / "latest"


def _patch_keras_numpy1_compat() -> None:
    """Keras 3.x `Variable.__array__(copy=None)` çağrısını NumPy 1.26 ile uyumlu kılar."""
    if int(np.__version__.split(".")[0]) >= 2:
        return
    try:
        from keras.src.backend.common import variables as kvars

        var_cls = getattr(kvars, "Variable", None)
        if var_cls is None:
            return

        def _compat_array(self, dtype=None, copy=None):
            arr = np.asarray(self.value.__array__())
            if copy is None:
                return np.asarray(arr, dtype=dtype)
            return np.array(arr, dtype=dtype, copy=copy)

        var_cls.__array__ = _compat_array
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TİD v2 - Multi-Scale Residual TCN Eğitimi ve INT8 TFLite Dışa Aktarma"
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--sources",
        type=str,
        default="webcam",
        help="Virgülle ayrılmış izinli kaynaklar (ör: webcam veya webcam,youtube,video)",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--aug-factor", type=int, default=5)
    parser.add_argument("--mirror-aug", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-int8", action="store_true")
    return parser.parse_args()


def _export_float32_tflite(model: tf.keras.Model) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()


def _export_int8_tflite(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    max_calib: int = 200,
) -> bytes:
    rng = np.random.default_rng(seed)
    unique_cls = np.unique(y_train)
    selected: list[int] = []
    per_cls = max(1, max_calib // max(1, len(unique_cls)))

    for cls_id in unique_cls:
        cls_indices = np.where(y_train == cls_id)[0]
        rng.shuffle(cls_indices)
        selected.extend(cls_indices[:per_cls].tolist())

    if len(selected) < min(max_calib, len(X_train)):
        remaining = list(set(range(len(X_train))) - set(selected))
        rng.shuffle(remaining)
        selected.extend(remaining[: min(max_calib, len(X_train)) - len(selected)])

    rep_data = X_train[selected[:max_calib]]

    def representative_dataset():
        for sample in rep_data:
            yield [np.expand_dims(sample, axis=0).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def _evaluate_tflite(
    tflite_bytes: bytes, X_val: np.ndarray, y_val: np.ndarray
) -> tuple[float, dict[str, Any]]:
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    correct = 0
    for i in range(len(X_val)):
        seq_txf = X_val[i, :, 0, :]
        inp = prepare_tflite_input(seq_txf, in_det)
        interpreter.set_tensor(in_det["index"], inp)
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_det["index"])
        probs = parse_tflite_output(raw_out, out_det)
        if int(np.argmax(probs)) == int(y_val[i]):
            correct += 1

    acc = float(correct / max(1, len(X_val)))
    meta = {
        "input_shape": [int(v) for v in in_det["shape"]],
        "input_dtype": str(np.dtype(in_det["dtype"])),
        "input_quantization": [float(in_det["quantization"][0]), int(in_det["quantization"][1])],
        "output_shape": [int(v) for v in out_det["shape"]],
        "output_dtype": str(np.dtype(out_det["dtype"])),
        "output_quantization": [float(out_det["quantization"][0]), int(out_det["quantization"][1])],
    }
    return acc, meta


def _print_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str]
) -> list[list[int]]:
    label_ids = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    col_w = max(8, max(len(c) for c in classes) + 2)
    print("\n--- Karışıklık Matrisi ---")
    header = "Gerçek\\Tahmin".ljust(col_w) + "".join(c.rjust(col_w) for c in classes)
    print(header)
    print("-" * len(header))
    for i, cls_name in enumerate(classes):
        print(cls_name.ljust(col_w) + "".join(str(int(cm[i, j])).rjust(col_w) for j in range(len(classes))))

    print("\n--- Sınıflandırma Raporu ---")
    print(
        classification_report(
            y_true, y_pred, labels=label_ids, target_names=list(classes), zero_division=0
        )
    )
    return [[int(v) for v in row] for row in cm]


def train_and_export_pipeline(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    allowed_sources: Sequence[str] = ("webcam",),
    epochs: int = 80,
    batch_size: int = 16,
    val_split: float = 0.2,
    aug_factor: int = 5,
    mirror_aug: bool = False,
    label_smoothing: float = 0.05,
    learning_rate: float = 1e-3,
    seed: int = 42,
    skip_int8: bool = False,
    verbose: int = 1,
) -> dict[str, Any]:
    """Tam eğitim, değerlendirme ve TFLite (Float32 + INT8) dışa aktarım boru hattı."""
    _patch_keras_numpy1_compat()
    np.random.seed(seed)
    tf.random.set_seed(seed)

    records, classes = load_approved_records(raw_dir, allowed_sources=allowed_sources)
    class_to_id = {c: i for i, c in enumerate(classes)}
    train_recs, val_recs, split_mode = split_train_val_records(
        records, classes, val_split=val_split, seed=seed
    )

    print(
        f"\n[VERİ] Toplam onaylı: {len(records)} | Sınıf: {len(classes)} ({', '.join(classes)})"
    )
    print(
        f"[BÖLME] Mod: {split_mode} | Train ham: {len(train_recs)} | Val ham: {len(val_recs)} | Kaynaklar: {list(allowed_sources)}"
    )

    X_train, y_train = build_feature_dataset(
        train_recs,
        class_to_id,
        augment_factor=aug_factor,
        seed=seed,
        allow_mirror=mirror_aug,
    )
    X_val, y_val = build_feature_dataset(
        val_recs,
        class_to_id,
        augment_factor=0,
        seed=seed + 1,
        allow_mirror=False,
    )
    print(f"[TENSÖR] X_train={X_train.shape} | X_val={X_val.shape}")

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=len(classes))
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=len(classes))

    unique_train = np.unique(y_train)
    cls_weights_arr = compute_class_weight(
        class_weight="balanced", classes=unique_train, y=y_train
    )
    class_weights = {int(c): float(w) for c, w in zip(unique_train, cls_weights_arr)}

    model = build_tcn_model(
        num_classes=len(classes),
        seq_len=TARGET_SEQ_LEN,
        feature_dim=FEATURE_DIM,
        learning_rate=learning_rate,
        label_smoothing=label_smoothing,
    )
    if verbose:
        model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=14, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
        ),
    ]
    history = model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=int(epochs),
        batch_size=max(1, min(int(batch_size), len(X_train))),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=verbose,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val_oh, verbose=0)
    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    cm_list = _print_confusion_matrix(y_val, y_pred, classes)
    print(
        f"[SONUÇ:Float32] val_loss={val_loss:.4f} | val_acc=%{val_acc * 100:.2f} | macro_f1={macro_f1:.4f}"
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    f32_bytes = _export_float32_tflite(model)
    (out_path / "tid_v2_float32.tflite").write_bytes(f32_bytes)
    f32_acc, f32_meta = _evaluate_tflite(f32_bytes, X_val, y_val)

    int8_acc: float | None = None
    int8_meta: dict[str, Any] | None = None
    int8_kb: float | None = None
    if not skip_int8:
        print("\n[TFLITE] Full Integer INT8 dönüştürme başlatılıyor...")
        int8_bytes = _export_int8_tflite(model, X_train, y_train, seed=seed)
        (out_path / "tid_v2_int8.tflite").write_bytes(int8_bytes)
        int8_acc, int8_meta = _evaluate_tflite(int8_bytes, X_val, y_val)
        int8_kb = round(len(int8_bytes) / 1024.0, 2)
        print(
            f"[SONUÇ:INT8] val_acc=%{int8_acc * 100:.2f} | boyut={int8_kb:.1f} KB | "
            f"girdi={int8_meta['input_dtype']} {int8_meta['input_shape']}"
        )

    vocab_names = load_vocab_display_names()
    labels_payload = {
        "schema_version": SCHEMA_VERSION,
        "target_seq_len": TARGET_SEQ_LEN,
        "feature_dim": FEATURE_DIM,
        "classes": list(classes),
        "id_to_label": {str(i): c for i, c in enumerate(classes)},
        "label_to_id": {c: i for i, c in enumerate(classes)},
        "display_names": {c: get_display_name(c, vocab_names) for c in classes},
    }
    with (out_path / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(labels_payload, f, ensure_ascii=False, indent=2)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "classes": list(classes),
        "allowed_sources": list(allowed_sources),
        "split_mode": split_mode,
        "num_total_approved": len(records),
        "num_train_raw": len(train_recs),
        "num_val_raw": len(val_recs),
        "num_train_augmented": int(len(X_train)),
        "epochs_ran": int(len(history.history.get("loss", []))),
        "val_loss_keras": round(float(val_loss), 4),
        "val_acc_keras": round(float(val_acc), 4),
        "val_macro_f1": round(macro_f1, 4),
        "val_acc_tflite_float32": round(float(f32_acc), 4),
        "tflite_float32_kb": round(len(f32_bytes) / 1024.0, 2),
        "tflite_float32_io": f32_meta,
        "val_acc_tflite_int8": round(float(int8_acc), 4) if int8_acc is not None else None,
        "tflite_int8_kb": int8_kb,
        "tflite_int8_io": int8_meta,
        "confusion_matrix": cm_list,
    }
    with (out_path / "train_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[KAYDEDİLDİ] Çıktı klasörü: {out_path}")
    return report


def main() -> None:
    args = parse_args()
    allowed_sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    train_and_export_pipeline(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        allowed_sources=allowed_sources,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
        aug_factor=args.aug_factor,
        mirror_aug=args.mirror_aug,
        label_smoothing=args.label_smoothing,
        learning_rate=args.lr,
        seed=args.seed,
        skip_int8=args.skip_int8,
    )


if __name__ == "__main__":
    main()
