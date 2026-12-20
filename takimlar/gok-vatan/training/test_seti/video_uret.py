import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from uret import frameH, frameW, layoutScene


def main(argv=None):
    parser = argparse.ArgumentParser(description="Canlı uygulamayı kamerasız denemek için kısa sentetik video üretir: tek sahne, yavaş yakınlaşma ve kayma, "
                                                 "kare başına algılayıcı gürültüsü. Plakalar kurmacadır; metinleri videonun yanındaki .txt dosyasına yazılır")
    parser.add_argument("--cikti", default=str(Path(__file__).resolve().parents[2] / "docs" / "ornek_sahne.mp4"))
    parser.add_argument("--tohum", type=int, default=128)
    parser.add_argument("--sure", type=float, default=8.0, help="saniye")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--plaka", type=int, default=2, help="sahnedeki plakalı araç sayısı")
    args = parser.parse_args(argv)
    rng, out = np.random.default_rng(args.tohum), Path(args.cikti)
    scene, rows = layoutScene(rng, args.plaka, 2, 0)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (frameW, frameH))
    count = round(args.sure * args.fps)
    for index in range(count):
        t = index / count
        warp = cv2.getRotationMatrix2D((frameW / 2, frameH / 2), 1.2 * math.sin(2 * math.pi * 1.3 * t), 1.0 + 0.16 * t)
        warp[:, 2] += (36 * math.sin(2 * math.pi * t), 22 * math.cos(2 * math.pi * 0.7 * t))
        frame = cv2.warpAffine(scene, warp, (frameW, frameH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frame = cv2.GaussianBlur(frame, (0, 0), 0.5).astype(np.float32) + rng.standard_normal(frame.shape).astype(np.float32) * 2.0
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
    writer.release()
    out.with_suffix(".txt").write_text("".join(r["plaka"] + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{count} kare, {len(rows)} plaka ({', '.join(r['plaka'] for r in rows)}): {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
