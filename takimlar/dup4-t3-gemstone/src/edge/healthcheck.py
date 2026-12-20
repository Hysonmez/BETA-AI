"""O1 izi, çalışma zamanı, kamera, model ve kalibrasyonu tek kayıtta toplar."""

from .calibration import kalibrasyon_durumu
from .camera import kamera_durumu
from .environment import ortam_durumu
from .inference import giris_beyani, model_denetimi
from .init import ErisimHatasi, o1_incele


NOT_TESTED = "NOT_TESTED"


def denetle(kok=None, ayar=None, saglayici_oku=None, model_oku=None):
    if ayar is None:
        from .init import ayar_yukle

        ayar = ayar_yukle()
    try:
        beyan = giris_beyani(ayar)
        o1 = o1_incele(kok)
        ortam = ortam_durumu(saglayici_oku)
    except ErisimHatasi as exc:
        return _hata(exc.kod)
    return {
        "o1_iz": o1,
        "giris_beyani": beyan,
        "ortam": ortam,
        "kamera": kamera_durumu(ayar),
        "model": model_denetimi(ayar, model_oku),
        "kalibrasyon": kalibrasyon_durumu(ayar),
        "cikarim_yapildi": False,
        "tidl_hizlandirma": NOT_TESTED,
        "metrik": None,
    }


def _hata(kod):
    return {
        "durum": "HATA",
        "kod": kod,
        "cikarim_yapildi": False,
        "tidl_hizlandirma": NOT_TESTED,
        "metrik": None,
    }
