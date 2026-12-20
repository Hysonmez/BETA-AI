"""Sınıf eşlemesi. Kilit 0 mil, 1 rulman, 2 pul, 3 segman, 4 kapaktır."""

import json
from pathlib import Path

from core.init import UygulamaHatasi


KILIT = {
    0: "shaft",
    1: "bearing",
    2: "washer",
    3: "circlip",
    4: "cover",
}
VARSAYILAN = Path(__file__).resolve().parents[2] / "configs" / "class_mapping.json"


def eslesmeleri_oku(yol=None):
    """classes listesini okur. Tekrar ve kilit dışı sınıf reddedilir."""
    kayit = json.loads(Path(yol or VARSAYILAN).read_text(encoding="utf-8"))
    if not isinstance(kayit, dict) or not isinstance(kayit.get("classes"), list):
        raise UygulamaHatasi("sinif_uyumsuz")
    sonuc = {}
    adlar = set()
    for satir in kayit["classes"]:
        if not isinstance(satir, dict):
            raise UygulamaHatasi("sinif_uyumsuz")
        kimlik = satir.get("class_id")
        ad = satir.get("class_name")
        if type(kimlik) is not int or kimlik not in KILIT or KILIT[kimlik] != ad:
            raise UygulamaHatasi("sinif_uyumsuz")
        if kimlik in sonuc or ad in adlar:
            raise UygulamaHatasi("sinif_uyumsuz")
        sonuc[kimlik] = ad
        adlar.add(ad)
    if set(sonuc) != set(KILIT):
        raise UygulamaHatasi("sinif_uyumsuz")
    return sonuc


def sinif_denetle(parca, eslesme):
    kimlik = parca.get("class_id")
    ad = parca.get("class_name")
    if type(kimlik) is not int or eslesme.get(kimlik) != ad:
        raise UygulamaHatasi("sinif_uyumsuz")
    return kimlik, ad
