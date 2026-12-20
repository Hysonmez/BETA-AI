"""canli.py'nin kayıtlı klasör modunda, gerçek modelle (CPU) video ve harita üretmesi."""

from __future__ import annotations

from pathlib import Path

import cv2

from src.canli import main
from src.testler.sahne import sentetik_kayit_yaz


def test_kayitli_klasorden_video(tmp_path: Path) -> None:
    kok = sentetik_kayit_yaz(tmp_path / "seq01", adet=6, gt=False)
    video, cikti = tmp_path / "demo.mp4", tmp_path / "harita"
    assert main(["--kayit", str(kok), "--video", str(video),
                 "--cikti", str(cikti), "--harita-her", "2"]) == 0
    okuyucu = cv2.VideoCapture(str(video))
    assert int(okuyucu.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    okuyucu.release()
    assert (cikti / "canli_occupancy.png").is_file() and (cikti / "canli_yorunge.txt").is_file()
