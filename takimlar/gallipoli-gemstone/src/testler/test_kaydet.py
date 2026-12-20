"""kaydet.py'nin kamerasız test edilebilen kısımları: sekans adı ve disk yazıcısı (kayit.py ile uyum)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.kaydet import DiskYazici, sonraki_sekans
from src.veri.kayit import KayitSekansi


def test_sonraki_sekans(tmp_path: Path) -> None:
    assert sonraki_sekans(tmp_path) == "seq01"
    (tmp_path / "seq01").mkdir()
    (tmp_path / "seq07").mkdir()
    (tmp_path / "seqx").mkdir()
    assert sonraki_sekans(tmp_path) == "seq08"


def test_yazici_ciktisi_okuyucuyla_uyumlu(tmp_path: Path) -> None:
    dizin = tmp_path / "seq01"
    yazici = DiskYazici(dizin, "seq01")
    yazici.start()
    for i in (31, 34, 37):
        yazici.ekle(i, 100.0 + i / 30, np.full((48, 64, 3), i, np.uint8), np.full((48, 64), 1000 + i, np.uint16))
    yazici.bitir()
    (dizin / "kalibrasyon.json").write_text(json.dumps(
        {"fx": 600, "fy": 600, "cx": 32, "cy": 24, "genislik": 64, "yukseklik": 48, "depth_scale": 0.001}))
    assert (dizin / "renk" / "seq01_000034.png").is_file()
    kareler = list(KayitSekansi(dizin).kareler())
    assert [k.ad for k in kareler] == ["seq01_000031", "seq01_000034", "seq01_000037"]
    assert kareler[1].derinlik[0, 0] == np.float32(1.034) and kareler[2].renk[0, 0, 0] == 37
