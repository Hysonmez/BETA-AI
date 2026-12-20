"""Oturum ve karar noktası kaydı. expected.json yazılmaz."""

import json
import os
from pathlib import Path

from .contracts import sizinti_var
from .init import UygulamaHatasi


def yaz(kok, oturum, nokta, ad, veri):
    if ad == "expected.json" or ad.endswith("/expected.json") or ad.endswith("\\expected.json"):
        raise UygulamaHatasi("gercek_cevap_sizintisi")
    if Path(ad).name != ad or ad.endswith(".tmp"):
        raise UygulamaHatasi("dosya_adi")
    if sizinti_var(veri):
        raise UygulamaHatasi("gercek_cevap_sizintisi")
    klasor = Path(kok) / oturum / nokta
    klasor.mkdir(parents=True, exist_ok=True)
    hedef = klasor / ad
    if hedef.name == "expected.json":
        raise UygulamaHatasi("gercek_cevap_sizintisi")
    gecici = klasor / (".{0}.tmp".format(ad))
    metin = json.dumps(veri, ensure_ascii=False, indent=2) + "\n"
    gecici.write_text(metin, encoding="utf-8")
    os.replace(gecici, hedef)
    return hedef
