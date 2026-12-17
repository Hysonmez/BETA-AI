#!/usr/bin/env python3
"""DecoyGuard-Edge Veri Ön İşleme ve Artırma (Augmentation) Betiği (Sıfır Data Leakage).

Ham görselleri `data/raw/{real_sam, decoy_sam, real_jet, decoy_jet}` altından okur:
  1. İsteğe bağlı `--export-test-seti test-seti` verildiyse, her sınıftan `--test-per-class`
     (varsayılan: 12) ham görseli EN BAŞTA ayırır; bu görseller ne `train` ne `val` setine
     girer ve HİÇBİR augmentation uygulanmaz (sıfır data leakage).
  2. Kalan ham görselleri `%80 train / %20 val` olarak ayırır (kesişimsizlik `assert` ile
     doğrulanır).
  3. %30 çevre payı (Context Padding) uygulayarak 224x224 boyutuna getirir.
  4. Yalnızca `train` setine kapalı/gölgesiz hava (overcast), yüksek irtifa çözünürlük
     düşürme/bulanıklık ve açısal augmentation uygular.
  5. Tüm dosya adlarını `kontrol.py` kuralına (`^[a-z0-9_-]+$`) uygun küçük harfle kaydeder.
  6. `--zip-out data/processed.zip` verilirse Google Colab'a yüklemeye hazır ZIP üretir.

Kullanım:
    python3 src/prepare_dataset.py --raw-dir data/raw --out-dir data/processed \
        --test-per-class 12 --export-test-seti test-seti --zip-out data/processed.zip
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

CLASSES = ("real_sam", "decoy_sam", "real_jet", "decoy_jet")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_STEM_RE = re.compile(r"[^a-z0-9_-]+")


def sanitize_stem(name: str) -> str:
    """Dosya adını kontrol.py'nin `^[a-z0-9_-]+$` kuralına uygun hale getirir."""
    cleaned = VALID_STEM_RE.sub("_", name.lower()).strip("_")
    return cleaned or "img"


def crop_with_context_padding(
    image: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
    pad_ratio: float = 0.30,
    target_size: int = 224,
) -> np.ndarray:
    """Hedef kutusuna %30 çevre payı (context padding) ekleyip 224x224 kırpar."""
    h, w = image.shape[:2]
    if bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio

        cx1 = int(max(0, np.floor(x1 - pad_x)))
        cy1 = int(max(0, np.floor(y1 - pad_y)))
        cx2 = int(min(w, np.ceil(x2 + pad_x)))
        cy2 = int(min(h, np.ceil(y2 + pad_y)))

        crop = image[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = image
    else:
        side = max(h, w)
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        crop = cv2.copyMakeBorder(
            image,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )

    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)


def load_yolo_first_bbox(img_path: Path, w: int, h: int) -> tuple[float, float, float, float] | None:
    """Görselin yanında aynı isimde YOLO .txt etiketi varsa ilk kutuyu xyxy olarak döndürür."""
    label_path = img_path.with_suffix(".txt")
    if not label_path.is_file():
        return None
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                _, xc, yc, bw, bh = map(float, parts[:5])
            except ValueError:
                continue
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            x2 = (xc + bw / 2.0) * w
            y2 = (yc + bh / 2.0) * h
            return (x1, y1, x2, y2)
    return None


def apply_overcast_filter(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Kapalı/gölgesiz hava (overcast) simülasyonu: düşük kontrast, hafif gri/soğuk ton."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.55, 0.85), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.82, 1.05), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    alpha = rng.uniform(0.75, 0.92)
    beta = rng.uniform(8.0, 22.0)
    out = np.clip(out * alpha + beta, 0, 255)
    haze = np.full_like(out, fill_value=175.0)
    haze[:, :, 0] += 8.0
    blend = rng.uniform(0.05, 0.16)
    out = np.clip(out * (1.0 - blend) + haze * blend, 0, 255)
    return out.astype(np.uint8)


def apply_high_altitude_degradation(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Yüksek irtifa İHA elektro-optik sensör bozulması: çözünürlük düşürme + bulanıklık."""
    h, w = img_bgr.shape[:2]
    scale = rng.uniform(0.45, 0.80)
    small = cv2.resize(
        img_bgr,
        (max(32, int(w * scale)), max(32, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.6:
        ksize = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=rng.uniform(0.4, 1.2))
    return out


def build_albumentations_pipeline() -> "A.Compose | None":
    if not HAS_ALBUMENTATIONS:
        return None
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.06, 0.06),
                rotate=(-20, 20),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.85,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=(3, 5), p=1.0),
                    A.ImageCompression(quality_range=(55, 85), p=1.0),
                ],
                p=0.55,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.20, p=0.6),
            A.GaussNoise(std_range=(0.01, 0.04), p=0.35),
        ]
    )


def augment_opencv_fallback(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Albumentations yoksa saf OpenCV ile açısal ve fotometrik artırma uygular."""
    out = img_bgr.copy()
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    h, w = out.shape[:2]
    angle = rng.uniform(-20.0, 20.0)
    scale = rng.uniform(0.88, 1.12)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += rng.uniform(-0.05 * w, 0.05 * w)
    mat[1, 2] += rng.uniform(-0.05 * h, 0.05 * h)
    out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return out


def augment_image(
    img_bgr: np.ndarray,
    rng: random.Random,
    albu_pipe: "A.Compose | None",
) -> np.ndarray:
    """Overcast + yüksek irtifa + açısal/geometrik artırma zinciri."""
    out = img_bgr.copy()
    if rng.random() < 0.65:
        out = apply_overcast_filter(out, rng)
    if rng.random() < 0.60:
        out = apply_high_altitude_degradation(out, rng)
    if albu_pipe is not None:
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        out = cv2.cvtColor(albu_pipe(image=rgb)["image"], cv2.COLOR_RGB2BGR)
    else:
        out = augment_opencv_fallback(out, rng)
    return out


def create_processed_zip(processed_dir: Path, zip_path: Path) -> None:
    """data/processed/ klasörünü Colab'a tek tıkla yüklenecek ZIP arşivi haline getirir."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(processed_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(processed_dir).as_posix()
                zf.write(file_path, arcname)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"  Colab ZIP hazırlandı -> {zip_path} ({size_mb:.2f} MB)")


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.20,
    test_per_class: int = 12,
    aug_per_image: int = 5,
    pad_ratio: float = 0.30,
    img_size: int = 224,
    seed: int = 42,
    export_test_seti: Path | None = None,
    zip_out: Path | None = None,
) -> None:
    rng = random.Random(seed)
    np.random.seed(seed)
    albu_pipe = build_albumentations_pipeline()

    if out_dir.exists():
        shutil.rmtree(out_dir)

    if export_test_seti is not None:
        test_img_root = export_test_seti / "goruntuler"
        if test_img_root.exists():
            shutil.rmtree(test_img_root)
        test_img_root.mkdir(parents=True, exist_ok=True)
        (export_test_seti / "siniflar.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    summary: dict[str, dict[str, int]] = {}
    for cls_name in CLASSES:
        cls_raw = raw_dir / cls_name
        train_cls_dir = out_dir / "train" / cls_name
        val_cls_dir = out_dir / "val" / cls_name
        train_cls_dir.mkdir(parents=True, exist_ok=True)
        val_cls_dir.mkdir(parents=True, exist_ok=True)

        if not cls_raw.is_dir():
            print(f"[UYARI] Klasör bulunamadı, atlanıyor: {cls_raw}")
            summary[cls_name] = {"raw": 0, "train": 0, "val": 0, "test": 0}
            continue

        img_paths = sorted(
            p for p in cls_raw.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        rng.shuffle(img_paths)
        n_total = len(img_paths)

        # 1. ÖNCE test-seti/ ayrımı (sıfır data leakage: ne train ne val ne augmentation!)
        if export_test_seti is not None and n_total >= 4:
            n_test = min(test_per_class, max(1, int(round(n_total * 0.20))))
            test_paths = img_paths[:n_test]
            remaining = img_paths[n_test:]
        else:
            test_paths = []
            remaining = img_paths

        # 2. Kalan ham görselleri train / val ayır
        n_rem = len(remaining)
        n_val = max(1, int(round(n_rem * val_ratio))) if n_rem >= 2 else 0
        val_paths = remaining[:n_val]
        train_paths = remaining[n_val:]

        # Sıfır veri sızıntısı (data leakage) garantisi
        set_test, set_val, set_train = set(test_paths), set(val_paths), set(train_paths)
        assert set_test.isdisjoint(set_train), f"Data leakage: test & train çakışması ({cls_name})"
        assert set_test.isdisjoint(set_val), f"Data leakage: test & val çakışması ({cls_name})"
        assert set_val.isdisjoint(set_train), f"Data leakage: val & train çakışması ({cls_name})"

        # Test setini kaydet (ham -> yalnızca %30 context padding + 224x224, SIFIR augmentation)
        test_count = 0
        if export_test_seti is not None and test_paths:
            test_cls_dir = export_test_seti / "goruntuler" / cls_name
            test_cls_dir.mkdir(parents=True, exist_ok=True)
            for idx, path in enumerate(test_paths, 1):
                img = cv2.imread(str(path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                bbox = load_yolo_first_bbox(path, w, h)
                processed = crop_with_context_padding(img, bbox, pad_ratio=pad_ratio, target_size=img_size)
                stem = sanitize_stem(f"{cls_name}_test_{idx:04d}")
                cv2.imwrite(str(test_cls_dir / f"{stem}.jpg"), processed, [cv2.IMWRITE_JPEG_QUALITY, 95])
                test_count += 1

        # Val setini kaydet (SIFIR augmentation)
        val_count = 0
        for idx, path in enumerate(val_paths, 1):
            img = cv2.imread(str(path))
            if img is None:
                continue
            h, w = img.shape[:2]
            bbox = load_yolo_first_bbox(path, w, h)
            processed = crop_with_context_padding(img, bbox, pad_ratio=pad_ratio, target_size=img_size)
            stem = sanitize_stem(f"{cls_name}_val_{idx:04d}")
            cv2.imwrite(str(val_cls_dir / f"{stem}.jpg"), processed, [cv2.IMWRITE_JPEG_QUALITY, 95])
            val_count += 1

        # Train setini kaydet (orijinal + augmentation)
        train_count = 0
        for idx, path in enumerate(train_paths, 1):
            img = cv2.imread(str(path))
            if img is None:
                continue
            h, w = img.shape[:2]
            bbox = load_yolo_first_bbox(path, w, h)
            base = crop_with_context_padding(img, bbox, pad_ratio=pad_ratio, target_size=img_size)
            stem = sanitize_stem(f"{cls_name}_tr_{idx:04d}_orig")
            cv2.imwrite(str(train_cls_dir / f"{stem}.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 95])
            train_count += 1

            for aug_i in range(1, aug_per_image + 1):
                aug_img = augment_image(base, rng, albu_pipe)
                aug_stem = sanitize_stem(f"{cls_name}_tr_{idx:04d}_aug{aug_i:02d}")
                cv2.imwrite(str(train_cls_dir / f"{aug_stem}.jpg"), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                train_count += 1

        summary[cls_name] = {"raw": n_total, "train": train_count, "val": val_count, "test": test_count}

    print("\n=== Veri Seti Hazırlama Özeti (Sıfır Data Leakage Doğrulandı) ===")
    print(f"Albumentations aktif: {HAS_ALBUMENTATIONS}")
    tot_tr = tot_val = tot_test = 0
    for cls_name, s in summary.items():
        tot_tr += s["train"]
        tot_val += s["val"]
        tot_test += s["test"]
        print(
            f"  {cls_name:<10} | ham: {s['raw']:4d} | train: {s['train']:4d} | "
            f"val: {s['val']:4d} | test-seti: {s['test']:4d}"
        )
    print(f"  TOPLAM     | train: {tot_tr:4d} | val: {tot_val:4d} | test-seti: {tot_test:4d}")
    if export_test_seti is not None:
        print(f"  test-seti/ dışa aktarıldı (eğitim & val'dan tamamen bağımsız) -> {export_test_seti}")
    if zip_out is not None:
        create_processed_zip(out_dir, zip_out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DecoyGuard-Edge veri ön işleme ve augmentation betiği.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Ham 4 sınıf görsel klasörü")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Çıktı klasörü (train/val)")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Kalan veriden doğrulama oranı (varsayılan: 0.20)")
    parser.add_argument("--test-per-class", type=int, default=12, help="test-seti/ için sınıf başına ham görsel adedi")
    parser.add_argument("--aug-per-image", type=int, default=5, help="Train görseli başına augmentation adedi")
    parser.add_argument("--pad-ratio", type=float, default=0.30, help="Context padding oranı (varsayılan: 0.30)")
    parser.add_argument("--img-size", type=int, default=224, help="Çıktı kenar boyutu (varsayılan: 224)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument(
        "--export-test-seti",
        type=Path,
        default=None,
        help="Verilirse sınıf başına --test-per-class ham görseli tamamen ayrı test-seti/ klasörüne yazar",
    )
    parser.add_argument(
        "--zip-out",
        type=Path,
        default=None,
        help="Verilirse data/processed/ klasörünü Colab için ZIP olarak paketler (ör. data/processed.zip)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        test_per_class=args.test_per_class,
        aug_per_image=args.aug_per_image,
        pad_ratio=args.pad_ratio,
        img_size=args.img_size,
        seed=args.seed,
        export_test_seti=args.export_test_seti,
        zip_out=args.zip_out,
    )


if __name__ == "__main__":
    main()
