#!/usr/bin/env python3
"""DecoyGuard-Edge İki Görüntü Yan Yana Karşılaştırma Test Aracı.

Kullanıcıya bilgisayarından 2 görsel seçtirir (veya komut satırından alır),
DecoyGuard-Edge ONNX modeliyle hangisinin GERÇEK (ENGAGE) hangisinin SAHTE
(DECOY - DO NOT ENGAGE) olduğunu tahmin edip yan yana görsel rapor üretir.

Kullanım:
    python3 src/karsilastir.py
    python3 src/karsilastir.py foto1.jpg foto2.jpg
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from inference import DecoyClassifierORT

COLOR_REAL = (40, 200, 60)   # Yeşil (BGR)
COLOR_DECOY = (40, 40, 235)  # Kırmızı (BGR)


def pick_two_files_dialog() -> tuple[Path, Path]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    filetypes = [("Görseller", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tüm dosyalar", "*.*")]
    p1 = filedialog.askopenfilename(title="1. Görüntüyü Seç (ör. Gerçek veya Maket)", filetypes=filetypes)
    if not p1:
        raise SystemExit("1. görüntü seçilmedi.")
    p2 = filedialog.askopenfilename(title="2. Görüntüyü Seç (Karşılaştırılacak Görüntü)", filetypes=filetypes)
    if not p2:
        raise SystemExit("2. görüntü seçilmedi.")
    root.destroy()
    return Path(p1), Path(p2)


def render_card(img_bgr: np.ndarray, title: str, pred) -> np.ndarray:
    """Tek görseli 480x480 karta yerleştirip üstüne karar bandı ve olasılıkları yazar."""
    card_w, card_h = 480, 560
    canvas = np.full((card_h, card_w, 3), 24, dtype=np.uint8)

    # Görseli orantılı sığdır
    h, w = img_bgr.shape[:2]
    scale = min((card_w - 24) / w, 380 / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (card_w - nw) // 2
    y0 = 64 + (380 - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    color = COLOR_DECOY if pred.is_decoy else COLOR_REAL
    # Üst karar bandı
    cv2.rectangle(canvas, (0, 0), (card_w, 52), color, -1)
    cv2.putText(
        canvas,
        f"{pred.decision}",
        (14, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    # Çerçeve
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + nw + 2, y0 + nh + 2), color, 3)

    # Alt bilgi paneli
    info1 = f"{title}  |  Sinif: {pred.class_name} ({pred.confidence * 100:.1f}%)"
    info2 = f"Gecikme: {pred.latency_ms:.2f} ms"
    cv2.putText(canvas, info1, (14, 485), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, info2, (14, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 210, 240), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    team_dir = Path(__file__).resolve().parent.parent
    model_path = team_dir / "model" / "decoy_classifier.onnx"
    classifier = DecoyClassifierORT(model_path, prefer_tidl=True)

    if len(sys.argv) >= 3:
        path1, path2 = Path(sys.argv[1]), Path(sys.argv[2])
    else:
        path1, path2 = pick_two_files_dialog()

    img1 = cv2.imread(str(path1))
    img2 = cv2.imread(str(path2))
    if img1 is None or img2 is None:
        raise RuntimeError("Seçilen görsellerden biri okunamadı.")

    pred1 = classifier.predict(img1)
    pred2 = classifier.predict(img2)

    print("\n=== DecoyGuard-Edge 2-Görüntü Karşılaştırma Sonucu ===")
    print(f"1) {path1.name:<30} -> {pred1.decision:<22} | {pred1.class_name:<10} ({pred1.confidence*100:.1f}%) | {pred1.latency_ms:.2f} ms")
    print(f"2) {path2.name:<30} -> {pred2.decision:<22} | {pred2.class_name:<10} ({pred2.confidence*100:.1f}%) | {pred2.latency_ms:.2f} ms")

    card1 = render_card(img1, f"1) {path1.name[:18]}", pred1)
    card2 = render_card(img2, f"2) {path2.name[:18]}", pred2)
    sep = np.full((card1.shape[0], 12, 3), 50, dtype=np.uint8)
    combined = np.hstack([card1, sep, card2])

    out_path = team_dir.parent.parent / "sonuclar" / "lokal_test" / "karsilastirma.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)
    print(f"\nGörsel çıktı kaydedildi -> {out_path}")

    # Windows'ta varsayılan fotoğraf görüntüleyici ile otomatik aç
    if sys.platform == "win32":
        os.startfile(str(out_path))


if __name__ == "__main__":
    main()
