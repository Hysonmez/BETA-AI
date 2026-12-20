"""GStreamer kamera kapısı. Akış açılmaz, kare üretilmez."""

import shutil

from .init import ErisimHatasi


NOT_TESTED = "NOT_TESTED"


def kamera_durumu(ayar):
    kamera = ayar["camera"]
    return {
        "durum": NOT_TESTED,
        "arayuz": kamera.get("interface"),
        "gstreamer_komutu": shutil.which("gst-launch-1.0") is not None,
        "gstreamer_acildi": False,
        "boru": None,
        "kare": None,
    }


def akis_ac(ayar):
    """Cihaz seçilmeden boru hattı kurulmaz."""
    del ayar
    raise ErisimHatasi("kamera_acilmadi")
