"""Eğitim ve bağımsız test görsellerinin özetini karşılaştırır. Etiket okumaz."""

import hashlib
from pathlib import Path


UZANTI = {".jpg", ".jpeg", ".png"}


def ozetle(kok):
    kayit = {}
    for yol in Path(kok).rglob("*"):
        if not yol.is_file() or yol.suffix.lower() not in UZANTI:
            continue
        veri = yol.read_bytes()
        kayit[yol.name.lower()] = hashlib.sha256(veri).hexdigest()
    return kayit


def kesisim(egitim, test):
    egitim = ozetle(egitim) if not isinstance(egitim, dict) else egitim
    test = ozetle(test) if not isinstance(test, dict) else test
    adlar = sorted(set(egitim) & set(test))
    ozetler = sorted(ad for ad in adlar if egitim[ad] == test[ad])
    ayni_ozet = sorted(set(egitim.values()) & set(test.values()))
    return {"ad": adlar, "ad_ve_ozet": ozetler, "ozet": ayni_ozet}
