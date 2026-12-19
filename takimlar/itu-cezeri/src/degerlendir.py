#!/usr/bin/env python3
"""test-seti/girdi/ ve test-seti/hedef/ uzerinde TIDL NPU ile PSNR/SSIM degerlendirmesi."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DESTEKLENEN_UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_lut(levels: int = 1024) -> np.ndarray:
    r = np.linspace(-1.0, 1.0, levels, dtype=np.float32)[:, None]
    y = np.tile((np.arange(256, dtype=np.float32) / 255.0)[None, :], (levels, 1))
    for _ in range(8):
        y = y + r * (y * y - y)
    return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).ravel()


def psnr_db(img1: np.ndarray, img2: np.ndarray) -> float:
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def ssim_hesapla(img1: np.ndarray, img2: np.ndarray) -> float:
    a = img1.astype(np.float32)
    b = img2.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / den))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dizini", type=Path, required=True)
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--rlevels", type=int, default=1024)
    a = p.parse_args()

    girdi_dir = a.test_seti / "girdi"
    hedef_dir = a.test_seti / "hedef"
    if not girdi_dir.is_dir() or not hedef_dir.is_dir():
        print("HATA: test-seti/ altinda girdi/ ve hedef/ klasorleri bulunamadi.", file=sys.stderr)
        return 1

    hedefler = {
        yol.stem: yol
        for yol in sorted(hedef_dir.iterdir())
        if yol.is_file() and yol.suffix.lower() in DESTEKLENEN_UZANTILAR
    }
    ciftler = []
    for yol in sorted(girdi_dir.iterdir()):
        if yol.is_file() and yol.suffix.lower() in DESTEKLENEN_UZANTILAR and yol.stem in hedefler:
            ciftler.append((yol, hedefler[yol.stem]))

    if not ciftler:
        print("HATA: girdi/ ve hedef/ icinde eslesen goruntu cifti bulunamadi.", file=sys.stderr)
        return 1

    model_yolu = a.model_dizini / "hib.onnx"
    artifacts_yolu = a.model_dizini / "artifacts"
    oturum = ort.InferenceSession(
        str(model_yolu),
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"artifacts_folder": str(artifacts_yolu)}, {}],
    )
    girdi_katmani = oturum.get_inputs()[0]
    girdi_adi = girdi_katmani.name
    sh, sw = girdi_katmani.shape[2:]
    lut = build_lut(a.rlevels)

    # Isinma (warmup) calistirmasi
    oturum.run(None, {girdi_adi: np.zeros((1, 3, sh, sw), dtype=np.float32)})

    psnr_list, ssim_list, ham_psnr_list = [], [], []
    toplam_ms_list, tidl_ms_list = [], []

    for girdi_yolu, hedef_yolu in ciftler:
        img = cv2.imread(str(girdi_yolu), cv2.IMREAD_COLOR)
        ref = cv2.imread(str(hedef_yolu), cv2.IMREAD_COLOR)
        if img is None or ref is None:
            print(f"UYARI: Okunamadi, atlandi: {girdi_yolu.name}", file=sys.stderr)
            continue

        h, w = img.shape[:2]
        if ref.shape[:2] != (h, w):
            ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray(small_rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        x *= 1.0 / 255.0

        t_npu0 = time.perf_counter()
        r = oturum.run(None, {girdi_adi: x})[0][0].transpose(1, 2, 0)
        t_npu1 = time.perf_counter()

        r_bgr = np.ascontiguousarray(r[:, :, ::-1])
        rq = np.clip((r_bgr + 1.0) * ((a.rlevels - 1) / 2.0) + 0.5, 0, a.rlevels - 1).astype(np.uint16)
        rqf = cv2.resize(rq, (w, h), interpolation=cv2.INTER_LINEAR)
        idx = rqf.astype(np.int32) * 256 + img
        out = lut.take(idx)
        t1 = time.perf_counter()

        toplam_ms_list.append((t1 - t0) * 1000.0)
        tidl_ms_list.append((t_npu1 - t_npu0) * 1000.0)
        psnr_list.append(psnr_db(out, ref))
        ssim_list.append(ssim_hesapla(out, ref))
        ham_psnr_list.append(psnr_db(img, ref))

    if not psnr_list:
        print("HATA: Hicbir goruntu islenemedi.", file=sys.stderr)
        return 1

    ort_psnr = float(np.mean(psnr_list))
    ort_ham_psnr = float(np.mean(ham_psnr_list))
    ort_ssim = float(np.mean(ssim_list))
    ort_ms = float(np.mean(toplam_ms_list))
    p95_ms = float(np.percentile(toplam_ms_list, 95))
    ort_tidl_ms = float(np.mean(tidl_ms_list))
    fps = float(1000.0 / ort_ms) if ort_ms > 0 else 0.0

    sonuc = {
        "metrik_adi": "PSNR (dB)",
        "metrik_degeri": round(ort_psnr, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(ort_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(psnr_list),
        "ek_metrikler": {
            "ssim": round(ort_ssim, 4),
            "girdi_psnr_db": round(ort_ham_psnr, 4),
            "psnr_artis_db": round(ort_psnr - ort_ham_psnr, 4),
            "tidl_ort_ms": round(ort_tidl_ms, 2),
        },
    }

    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())