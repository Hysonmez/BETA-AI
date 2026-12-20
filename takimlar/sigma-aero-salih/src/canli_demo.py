#!/usr/bin/env python3
import argparse
import os
import time
import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_session(model_path: str, artifacts_dir: str):
    available = ort.get_available_providers()
    if "TIDLExecutionProvider" in available and artifacts_dir and os.path.isdir(artifacts_dir):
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
        backend = "TIDL (NPU)"
    else:
        providers = ["CPUExecutionProvider"]
        backend = "CPU"
    return ort.InferenceSession(model_path, providers=providers), backend


def draw_label(frame: np.ndarray, text: str, x: int, y: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 6, y + 6), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Curve-Denoise v4 canli kamera demosu")
    parser.add_argument("--model", default=os.path.join(BASE_DIR, "model", "curve_denoise_v4_240x320.onnx"))
    parser.add_argument("--artifacts", default=os.path.join(BASE_DIR, "model", "artifacts_v4"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--scale", type=float, default=2.0, help="Ekranda buyutme orani")
    args = parser.parse_args()

    sess, backend = build_session(args.model, args.artifacts)
    input_name = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera acilamadi (index={args.camera})")

    print(f"Canli demo basladi [{backend}]. Cikmak icin 'q', ekran goruntusu icin 's' tusuna basin.")
    fps_smooth = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            resized = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = np.transpose(rgb, (2, 0, 1))[None, ...]

            t0 = time.perf_counter()
            out = sess.run(None, {input_name: inp})[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0

            pred_rgb = np.clip(np.transpose(out[0], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)

            inst_fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

            combined = np.hstack([resized, pred_bgr])
            if args.scale != 1.0:
                combined = cv2.resize(
                    combined,
                    (int(combined.shape[1] * args.scale), int(combined.shape[0] * args.scale)),
                    interpolation=cv2.INTER_NEAREST,
                )

            half_w = combined.shape[1] // 2
            draw_label(combined, "Ham Kamera (Karanlik)", 10, 24)
            draw_label(combined, f"Zero-DCE++ [{backend}] | {fps_smooth:.1f} FPS ({infer_ms:.1f} ms)", half_w + 10, 24)

            cv2.imshow("T3 Gemstone - Zero-DCE++ Canli Demo", combined)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save_dir = os.path.join(BASE_DIR, "docs")
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, "canli_ekran.png")
                cv2.imwrite(save_path, combined)
                print(f"Kaydedildi: {save_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()