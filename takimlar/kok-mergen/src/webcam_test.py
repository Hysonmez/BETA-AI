#!/usr/bin/env python3
"""DecoyGuard-Edge Canlı Laptop Kamerası Test Arayüzü (Tkinter + OpenCV + ONNXRuntime).

`opencv-python-headless` kurulu ortamlarda bile ekstra paket gerektirmeden
laptop kamerasından (index 0) canlı görüntü alıp gerçek zamanlı
REAL - ENGAGE (yeşil) / DECOY - DO NOT ENGAGE (kırmızı) tahmini gösterir.

Çıkmak için pencereyi kapatın veya 'q' / ESC tuşuna basın.
"""

from __future__ import annotations

import sys
import time
import tkinter as tk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from canli_demo import draw_overlay
from inference import DecoyGuardPipeline


def main() -> None:
    team_dir = Path(__file__).resolve().parent.parent
    classifier_path = team_dir / "model" / "decoy_classifier.onnx"
    detector_path = team_dir / "model" / "yolov8n.onnx"

    pipeline = DecoyGuardPipeline(
        classifier_onnx=classifier_path,
        detector_onnx=detector_path if detector_path.is_file() else None,
        use_parallax=True,
        prefer_tidl=True,
    )

    source_arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    if source_arg.isdigit():
        cam_idx = int(source_arg)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
    else:
        cap = cv2.VideoCapture(source_arg)

    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera acilamadi ({source_arg})! Telefon icin DroidCam/Iriun aciksa 1 veya 2 deneyin "
            "ya da IP Webcam adresini (http://192.168.x.x:8080/video) girin."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    root = tk.Tk()
    root.title("DecoyGuard-Edge — Canli Kamera Testi (Cikis: Q veya ESC)")
    root.configure(bg="#14181e")

    label = tk.Label(root, bg="#14181e")
    label.pack(padx=6, pady=6)

    state = {"ema_fps": 0.0, "prev_t": time.perf_counter(), "running": True}

    def close_app(_event=None) -> None:
        state["running"] = False
        cap.release()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_app)
    root.bind("<Escape>", close_app)
    root.bind("q", close_app)
    root.bind("Q", close_app)

    def update_frame() -> None:
        if not state["running"]:
            return
        ok, frame = cap.read()
        if ok:
            dets, lat_ms = pipeline.process_frame(frame)
            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - state["prev_t"])
            state["prev_t"] = now
            state["ema_fps"] = inst_fps if state["ema_fps"] == 0.0 else (0.85 * state["ema_fps"] + 0.15 * inst_fps)

            vis = draw_overlay(frame, dets, state["ema_fps"], lat_ms, pipeline.active_provider)
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            label.imgtk = imgtk  # GC'den korumak için referans tut
            label.configure(image=imgtk)

        root.after(10, update_frame)

    update_frame()
    root.mainloop()


if __name__ == "__main__":
    main()
