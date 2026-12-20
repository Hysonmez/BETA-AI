"""Saat başına yanlış alarm (FA/h) ölçüm betiği."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.imu_frontend import (
    DEFAULT_FS,
    HOP_SEC,
    WINDOW_SEC,
    extract_features,
    extract_windows,
    load_frontend_config,
)
from src.seismic_decision import SeismicTemporalTracker


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="İşaretsiz arka plan kayıtlarında FA/h ölçümü")
    parser.add_argument("--model", required=True, help="ONNX model yolu")
    parser.add_argument("--frontend-config", required=True, help="frontend_config.json yolu")
    parser.add_argument("--bg-dir", required=True, help="Arka plan .npz dosyalarının bulunduğu klasör")
    parser.add_argument("--output", default="fah_report.json", help="Çıktı JSON")
    parser.add_argument("--prob-threshold", type=float, default=0.50)
    parser.add_argument("--target-hours", type=float, default=0.0, help="0 ise gerçek dosya süresi; >0 ise döngüsel ölçekleme")
    args = parser.parse_args()

    cfg = load_frontend_config(args.frontend_config)
    fs = int(cfg["fs"])
    mode = str(cfg["mode"])
    norm_stats = cfg.get("norm_stats")

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    files: List[Path] = sorted(Path(args.bg_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"Arka plan .npz bulunamadı: {args.bg_dir}")

    raw_fp = 0
    decision_fp = 0
    total_windows = 0
    total_seconds = 0.0
    rhythm_buf_n = int(round(fs * 5.0))
    tracker = SeismicTemporalTracker(prob_threshold=args.prob_threshold)

    for fpath in files:
        with np.load(fpath) as data:
            accel = np.asarray(data["accel"], dtype=np.float32)
            gyro = np.asarray(data["gyro"], dtype=np.float32) if "gyro" in data else None
            clip_fs = int(data["fs"]) if "fs" in data else fs

        total_seconds += accel.shape[0] / float(clip_fs)
        windows = extract_windows(accel, fs=clip_fs, window_sec=WINDOW_SEC, hop_sec=HOP_SEC)
        tracker.reset()

        for start, end, win_xyz in windows:
            feat = extract_features(win_xyz, fs=clip_fs, mode=mode, norm_stats=norm_stats, target_fs=fs)
            logits = sess.run(None, {input_name: feat[None, ...]})[0][0]
            knock_prob = float(_softmax(logits)[1])
            total_windows += 1

            if knock_prob >= args.prob_threshold:
                raw_fp += 1

            r_start = max(0, end - rhythm_buf_n)
            r_accel = accel[r_start:end]
            r_gyro = gyro[r_start:end] if gyro is not None else None
            res = tracker.update(knock_prob, r_accel, gyro_buffer_dps=r_gyro, fs=clip_fs)
            if res["alarm"]:
                decision_fp += 1

    hours = total_seconds / 3600.0
    if args.target_hours > 0.0 and hours > 0.0:
        scale = args.target_hours / hours
        hours_reported = args.target_hours
    else:
        scale = 1.0
        hours_reported = hours

    raw_fah = (raw_fp * scale) / max(hours_reported, 1e-6)
    dec_fah = (decision_fp * scale) / max(hours_reported, 1e-6)

    report = {
        "toplam_sure_sn": round(total_seconds, 2),
        "raporlanan_saat": round(hours_reported, 4),
        "toplam_pencere": total_windows,
        "ham_cnn_yanlis_alarm_sayisi": raw_fp,
        "ritim_sonrasi_yanlis_alarm_sayisi": decision_fp,
        "ham_cnn_fah": round(raw_fah, 2),
        "karar_katmani_fah": round(dec_fah, 2),
    }
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FA/h] Süre: {total_seconds:.1f} sn | Ham CNN FA/h: {raw_fah:.2f} -> Karar Katmanı FA/h: {dec_fah:.2f}")


if __name__ == "__main__":
    main()
