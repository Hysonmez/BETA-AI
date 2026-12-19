#!/usr/bin/env python3
"""DecoyGuard-Edge Canlı Kamera / Video / Klasör Demo Uygulaması (Mod B).

30–90 saniyelik kesintisiz YouTube demo videosu ve uzaktan erişim ekran kaydı için:
  - USB/CSI kamera (`--source 0`), video dosyası (`--source video.mp4`) veya görsel klasörü
    (`--source test-seti/goruntuler`) ile çalışır.
  - Yeşil (REAL - ENGAGE) / Kırmızı (DECOY - DO NOT ENGAGE) kutu, güven skoru, paralaks
    bayrağı, anlık FPS/ms ve aktif ONNXRuntime provider (TIDLExecutionProvider / CPU)
    bilgisini canlı olarak ekrana basar.
  - İsteğe bağlı `--save-video demo_out.mp4` ve `--no-display` ile headless kayıt destekler.

Kullanım:
    python3 src/canli_demo.py --source 0
    python3 src/canli_demo.py --source demo_input.mp4 --save-video demo_output.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from inference import DecoyGuardPipeline, DetectionOutput

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOR_REAL = (40, 210, 60)      # Yeşil (BGR)
COLOR_DECOY = (40, 40, 235)     # Kırmızı (BGR)
COLOR_SCAN = (30, 190, 230)     # Amber/Sarı — düşük güven / tarama (BGR)
COLOR_HUD_BG = (20, 24, 30)
COLOR_TEXT = (245, 245, 245)


def draw_overlay(
    frame: np.ndarray,
    detections: list[DetectionOutput],
    fps: float,
    latency_ms: float,
    provider: str,
) -> np.ndarray:
    """Kare üzerine hedef kutuları, karar etiketleri ve üst HUD bilgi bandını çizer."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Üst HUD bandı
    hud_h = 44
    cv2.rectangle(vis, (0, 0), (w, hud_h), COLOR_HUD_BG, -1)
    hud_text = (
        f"DecoyGuard-Edge | Provider: {provider} | "
        f"FPS: {fps:5.1f} | Latency: {latency_ms:5.1f} ms"
    )
    cv2.putText(
        vis,
        hud_text,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        COLOR_TEXT,
        2,
        cv2.LINE_AA,
    )

    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox_xyxy)
        cls = det.classification
        if cls.decision.startswith("SCANNING"):
            color = COLOR_SCAN
        else:
            color = COLOR_DECOY if cls.is_decoy else COLOR_REAL

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)

        label_main = f"{cls.decision} | {cls.class_name} ({cls.confidence * 100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(label_main, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty = max(hud_h + th + 8, y1 - 8)
        cv2.rectangle(vis, (x1, ty - th - 8), (min(w, x1 + tw + 12), ty + 4), color, -1)
        cv2.putText(
            vis,
            label_main,
            (x1 + 6, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if det.parallax is not None and det.parallax.flag != "INSUFFICIENT_MOTION":
            p_text = f"Parallax: {det.parallax.flag} ({det.parallax.parallax_px:.1f}px)"
            cv2.putText(
                vis,
                p_text,
                (x1 + 4, min(h - 10, y2 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 215, 255) if det.parallax.flag == "2D_FLAT_DECOY_SUSPECT" else (180, 255, 180),
                2,
                cv2.LINE_AA,
            )

    return vis


def run_folder_mode(
    pipeline: DecoyGuardPipeline,
    folder: Path,
    show: bool,
    save_video: Path | None,
    delay_ms: int,
) -> None:
    images = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise RuntimeError(f"Klasörde görsel bulunamadı: {folder}")

    writer: cv2.VideoWriter | None = None
    pipeline.reset_temporal()

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        # Klasör modunda ardışık görseller farklı sahneler olabilir -> her görselde paralaksı sıfırla
        pipeline.reset_temporal()
        dets, lat_ms = pipeline.process_frame(frame)
        fps = 1000.0 / lat_ms if lat_ms > 0 else 0.0
        vis = draw_overlay(frame, dets, fps, lat_ms, pipeline.active_provider)

        if save_video is not None and writer is None:
            save_video.parent.mkdir(parents=True, exist_ok=True)
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (w, h))
        if writer is not None:
            writer.write(vis)

        if show:
            cv2.imshow("DecoyGuard-Edge Demo", vis)
            if cv2.waitKey(delay_ms) & 0xFF == ord("q"):
                break

    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()


def run_stream_mode(
    pipeline: DecoyGuardPipeline,
    source: int | str,
    show: bool,
    save_video: Path | None,
    realtime: bool = False,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Video/kamera kaynağı açılamadı: {source}")

    is_video_file = isinstance(source, str) and Path(source).is_file()
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_video_file else 0
    duration_ms = (total_frames / src_fps * 1000.0) if (is_video_file and total_frames > 0 and src_fps > 0) else 0.0

    writer: cv2.VideoWriter | None = None
    ema_fps = 0.0
    prev_t = time.perf_counter()
    start_t = prev_t

    try:
        while True:
            if realtime and is_video_file:
                elapsed_ms = (time.perf_counter() - start_t) * 1000.0
                if duration_ms > 0 and elapsed_ms >= duration_ms:
                    break
                cap.set(cv2.CAP_PROP_POS_MSEC, elapsed_ms)

            ok, frame = cap.read()
            if not ok:
                break

            dets, lat_ms = pipeline.process_frame(frame)
            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - prev_t)
            prev_t = now
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            vis = draw_overlay(frame, dets, ema_fps, lat_ms, pipeline.active_provider)

            if save_video is not None and writer is None:
                save_video.parent.mkdir(parents=True, exist_ok=True)
                h, w = vis.shape[:2]
                out_fps = src_fps if (src_fps and src_fps > 1.0 and not realtime) else 10.0
                writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
            if writer is not None:
                writer.write(vis)

            if show:
                cv2.imshow("DecoyGuard-Edge Demo", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DecoyGuard-Edge canlı kamera / video / klasör demo uygulaması.")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Kamera indeksi (0), video dosyası (.mp4) veya görsel klasörü",
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        default=Path("model/decoy_classifier.onnx"),
        help="MobileNetV3-Small ONNX model yolu",
    )
    parser.add_argument(
        "--detector",
        type=Path,
        default=Path("model/yolov8n.onnx"),
        help="Opsiyonel YOLOv8-Nano ONNX model yolu",
    )
    parser.add_argument("--det-conf", type=float, default=0.25, help="Dedektör güven eşiği")
    parser.add_argument("--no-parallax", action="store_true", help="3. Aşama paralaks kontrolünü kapat")
    parser.add_argument("--cpu-only", action="store_true", help="TIDL yerine yalnızca CPU kullan")
    parser.add_argument("--save-video", type=Path, default=None, help="Çıktı video kayıt yolu (.mp4)")
    parser.add_argument("--no-display", action="store_true", help="Pencere açmadan (headless) çalıştır")
    parser.add_argument("--realtime", action="store_true", help="Video dosyasında gerçek zamanlı (1x) kare senkronizasyonu")
    parser.add_argument("--delay-ms", type=int, default=800, help="Klasör modunda görsel başına bekleme (ms)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector_path = args.detector if args.detector.is_file() else None
    pipeline = DecoyGuardPipeline(
        classifier_onnx=args.classifier,
        detector_onnx=detector_path,
        use_parallax=not args.no_parallax,
        prefer_tidl=not args.cpu_only,
        det_conf=args.det_conf,
    )
    print(f"[Demo] Aktif provider: {pipeline.active_provider} | Dedektör: {detector_path or 'Tam kare modu'}")

    src_path = Path(args.source)
    if src_path.is_dir():
        run_folder_mode(pipeline, src_path, show=not args.no_display, save_video=args.save_video, delay_ms=args.delay_ms)
    else:
        source: int | str = int(args.source) if args.source.isdigit() else args.source
        run_stream_mode(
            pipeline,
            source,
            show=not args.no_display,
            save_video=args.save_video,
            realtime=args.realtime,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
