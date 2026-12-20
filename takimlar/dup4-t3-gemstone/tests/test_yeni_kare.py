"""Yeni görüntü gelince değerlendirme yeniden çalışır.

    py -3 tests/test_yeni_kare.py
"""

import base64
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.oynatici import GorselOynatici


def _veri(yol):
    return base64.b64encode(Path(yol).read_bytes()).decode("ascii")


def test_klasor_yuklemesi_hemen_degerlendirir():
    yol = KOK / "gelistirme" / "v21" / "sabit-roi" / "gelistirme" / "k03_eksik_pul_T01.jpg"
    assert yol.is_file()
    oynatici = GorselOynatici()
    oynatici.yukle_basla()
    paket = oynatici.yukle_dosya(yol.name, _veri(yol))
    assert paket.get("gozlem")
    assert paket.get("karar")
    assert yol.stem in str(paket["gozlem"]["frame_id"])
    assert paket.get("gozlem_talebi") is None or paket["gozlem_talebi"].get("hata_kodu") is None


def test_ikinci_kare_yeni_karar_noktasi():
    ilk = KOK / "gelistirme" / "v21" / "sabit-roi" / "gelistirme" / "k03_eksik_pul_T01.jpg"
    ikinci = KOK / "gelistirme" / "v21" / "sabit-roi" / "gelistirme" / "k03_eksik_pul_T02.jpg"
    oynatici = GorselOynatici()
    oynatici.yukle_basla()
    bir = oynatici.yukle_dosya(ilk.name, _veri(ilk))
    iki = oynatici.yukle_dosya(ikinci.name, _veri(ikinci))
    assert bir["gozlem"]["frame_id"] != iki["gozlem"]["frame_id"]
    assert iki["karar"]["timestamp_ms"] > bir["karar"]["timestamp_ms"]


if __name__ == "__main__":
    test_klasor_yuklemesi_hemen_degerlendirir()
    test_ikinci_kare_yeni_karar_noktasi()
    print("ok")
