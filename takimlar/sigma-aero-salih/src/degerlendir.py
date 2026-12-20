#!/usr/bin/env python3
import argparse
import glob
import json
import math
import os
import time
import numpy as np
import onnxruntime as ort

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    import cv2
    HAS_PIL = False


def load_rgb_float(path: str, width: int = 320, height: int = 240) -> np.ndarray:
    if HAS_PIL:
        img = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    return rgb.astype(np.float32) / 255.0


def calc_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    return 100.0 if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def _gaussian_kernel_1d(window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(window_size, dtype=np.float32) - (window_size // 2)
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / np.sum(g)


def _gauss_blur_2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = len(kernel) // 2
    h, w, _ = img.shape
    padded_v = np.pad(img, ((pad, pad), (0, 0), (0, 0)), mode="constant")
    tmp = np.zeros_like(img)
    for i, weight in enumerate(kernel):
        tmp += weight * padded_v[i : i + h, :, :]
    padded_h = np.pad(tmp, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.zeros_like(img)
    for i, weight in enumerate(kernel):
        out += weight * padded_h[:, i : i + w, :]
    return out


def calc_ssim(img1: np.ndarray, img2: np.ndarray, kernel: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1 = _gauss_blur_2d(img1, kernel)
    mu2 = _gauss_blur_2d(img2, kernel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = _gauss_blur_2d(img1 * img1, kernel) - mu1_sq
    sigma2_sq = _gauss_blur_2d(img2 * img2, kernel) - mu2_sq
    sigma12 = _gauss_blur_2d(img1 * img2, kernel) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(np.mean(ssim_map))


def build_session(model_path: str, artifacts_dir: str):
    available = ort.get_available_providers()
    if "TIDLExecutionProvider" in available and os.path.isdir(artifacts_dir):
        providers = [
            (
                "TIDLExecutionProvider",
                {
                    "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                    "artifacts_folder": artifacts_dir,
                },
            ),
            "CPUExecutionProvider",
        ]
        print(f"Hizlandirici etkin: TIDLExecutionProvider ({artifacts_dir})")
    else:
        providers = ["CPUExecutionProvider"]
        print(f"Calisma ortami: CPUExecutionProvider (mevcutlar: {available})")
    return ort.InferenceSession(model_path, providers=providers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test-seti", required=True)
    parser.add_argument("--sonuc", required=True)
    parser.add_argument("--artifacts", default="")
    args = parser.parse_args()

    low_paths = sorted(glob.glob(os.path.join(args.test_seti, "low", "*")))
    high_paths = sorted(glob.glob(os.path.join(args.test_seti, "high", "*")))
    if not low_paths or len(low_paths) != len(high_paths):
        raise RuntimeError(f"Gecersiz test seti: low={len(low_paths)}, high={len(high_paths)}")

    sess = build_session(args.model, args.artifacts)
    input_name = sess.get_inputs()[0].name
    kernel = _gaussian_kernel_1d(11, 1.5)
    pairs = [(load_rgb_float(lp), load_rgb_float(hp)) for lp, hp in zip(low_paths, high_paths)]

    warmup_inp = np.transpose(pairs[0][0], (2, 0, 1))[None, ...]
    for _ in range(3):
        sess.run(None, {input_name: warmup_inp})

    psnrs, ssims, raw_psnrs, latencies_ms = [], [], [], []
    for low_img, high_img in pairs:
        inp = np.transpose(low_img, (2, 0, 1))[None, ...]
        t0 = time.perf_counter()
        out = sess.run(None, {input_name: inp})[0]
        t1 = time.perf_counter()

        latencies_ms.append((t1 - t0) * 1000.0)
        pred_img = np.clip(np.transpose(out[0], (1, 2, 0)), 0.0, 1.0)
        raw_psnrs.append(calc_psnr(low_img, high_img))
        psnrs.append(calc_psnr(pred_img, high_img))
        ssims.append(calc_ssim(pred_img, high_img, kernel))

    mean_ms = float(np.mean(latencies_ms))
    sonuc = {
        "metrik_adi": "PSNR (dB)",
        "metrik_degeri": round(float(np.mean(psnrs)), 4),
        "fps": round(1000.0 / mean_ms if mean_ms > 0 else 0.0, 2),
        "gecikme_ort_ms": round(mean_ms, 2),
        "gecikme_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "ornek_sayisi": len(pairs),
        "ek_metrikler": {
            "ssim": round(float(np.mean(ssims)), 4),
            "baslangic_psnr_db": round(float(np.mean(raw_psnrs)), 4),
            "psnr_kazanci_db": round(float(np.mean(psnrs)) - float(np.mean(raw_psnrs)), 4),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.sonuc)), exist_ok=True)
    with open(args.sonuc, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
