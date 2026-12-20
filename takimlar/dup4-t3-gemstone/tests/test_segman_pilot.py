"""Segman pilotunun ürün yoluna girmediğini ve belirsizliğin korunduğunu doğrular.

    py -3 tests/test_segman_pilot.py
"""

import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.modul import GorselModul
from vision.sabit_roi import _birlestir
from vision.yuva import _kayit


def test_yardimci_siniflandirici_urun_modulunde_yok():
    kaynak = (KOK / "src" / "vision" / "modul.py").read_text(encoding="utf-8")
    assert "HOG" not in kaynak
    assert "SVM" not in kaynak
    assert "segman_roi" not in kaynak
    gozlem = (KOK / "src" / "vision" / "gozlem_talebi.py").read_text(encoding="utf-8")
    assert "SVM" not in gozlem


def test_yolo_kutu_bos_roi_unknown_kalir():
    kayit = _birlestir("bos", True, False, [1, 2, 3, 4], _kayit)
    assert kayit["durum"] == "yetersiz"
    assert kayit["celiski"] == "yolo_kutu_roi_bos"


def test_uretim_recetesi_degismedi():
    import json

    recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    assert recete["verification"]["status"] == "UNVERIFIED"
    assert recete["production_plan_allowed"] is False
    assert recete["role"] == "production"


def test_modul_v21_dosyasi_duruyor():
    modul = GorselModul()
    assert modul.model_hazir is True
    assert "v21" in Path(modul.model).name or "v21" in str(modul.model)


if __name__ == "__main__":
    test_yardimci_siniflandirici_urun_modulunde_yok()
    test_yolo_kutu_bos_roi_unknown_kalir()
    test_uretim_recetesi_degismedi()
    test_modul_v21_dosyasi_duruyor()
    print("ok")
