#!/usr/bin/env python3
"""Shows numbered frames on the HDMI monitor to find out how much of the picture its edges cut off.

    python3 src/monitor_test.py [seconds] [margin percent]      # no sudo needed
The smallest number whose frame is completely visible is the value for live.py --monitor-margin.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gosterogret.monitor import Monitor  # noqa: E402

COLORS = ((255, 255, 255), (0, 255, 255), (0, 200, 0), (255, 160, 0), (0, 0, 255), (255, 0, 255))


def pattern(w=1920, h=1080):
    img = np.full((h, w, 3), 40, np.uint8)
    for n, color in enumerate(COLORS):              # frames at 0, 1, ... 5 percent
        dx, dy = w * n // 100, h * n // 100
        cv2.rectangle(img, (dx, dy), (w - 1 - dx, h - 1 - dy), color, 3)
        x = w // 2 - 330 + 120 * n
        for y in (dy + 3, h - dy - 63):             # number on a tab that touches its frame
            cv2.rectangle(img, (x, y), (x + 60, y + 60), color, -1)
            cv2.putText(img, str(n), (x + 12, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 4)
    cv2.putText(img, "Cercevesi dort kenarda da gorunen en kucuk sayi?", (w // 2 - 600, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    return img


if __name__ == "__main__":
    img = pattern()
    monitor = Monitor(lambda: img, fps=2, margin=float(sys.argv[2]) / 100 if len(sys.argv) > 2 else 0.0)
    try:
        time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
    except KeyboardInterrupt:
        pass
    monitor.close()
