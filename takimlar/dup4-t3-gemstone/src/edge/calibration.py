"""Kalibrasyon kaydı. Ölçülmemiş sayı sonuçta yer almaz."""

NOT_TESTED = "NOT_TESTED"


def kalibrasyon_durumu(ayar):
    ham = ayar.get("calibration") or {}
    return {
        "durum": NOT_TESTED,
        "olculdu": False,
        "matris": None,
        "bozulma": None,
        "piksel_mm": None,
        "beyan_yoksayildi": _sayi_var(ham),
    }


def _sayi_var(veri):
    if isinstance(veri, bool) or veri is None:
        return False
    if isinstance(veri, (int, float)):
        return True
    if isinstance(veri, str):
        return False
    if isinstance(veri, dict):
        return any(_sayi_var(deger) for deger in veri.values())
    if isinstance(veri, (list, tuple)):
        return any(_sayi_var(deger) for deger in veri)
    return False
