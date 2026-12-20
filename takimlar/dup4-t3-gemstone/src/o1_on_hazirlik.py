"""Kart bağlantısından önce O1 oturum hazırlığı. Paketlere yazmaz.

    py -3 src/o1_on_hazirlik.py
"""

import hashlib
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.donanim import kimlik
from vision.kamera_durum import kamera_durumu

BEKLENEN = {
    "DUP4_O1_V20_ROI_ADAY_V2.zip": "642b995408a80b454e05bd230ecd34fd446a66b8b8182707d0794c6c03aa0281",
    "yedek/DUP4_O1_V21_CANDIDATE.zip": "cd5daf5e7eef656bfff6ae7f1c4af1dbbc2cafeef8f3baf26cda9a9774fb4f8d",
    "DUP4_CALISAN_PUL_V1.zip": "ed0a8e92f85088bbd3ac448be6baa422f36a9f43b0d444d9cad4e622f37a0951",
    "DUP4_O1_V20_ROI_ADAY.zip": "bc3907118d8179f6e7acd4ee7ec370b43798867f4c39fcd8a1dd807ebaaaa95c",
    "DUP4_O1_V19_FINAL.zip": "d847380cd166b0f56bae8dc56e16d957579c69039166a6f5c64f5ea925d8582c",
}
AG = ("urllib", "requests", "http.client", "socket")
KOD = ("src/vision/pul_oturum.py", "src/vision/runtime.py", "src/vision/sabit_roi.py", "src/vision/pul_performans.py")


def _sha(yol):
    ozet = hashlib.sha256()
    with yol.open("rb") as dosya:
        for parca in iter(lambda: dosya.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def paketler():
    kayit = []
    for ad, beklenen in BEKLENEN.items():
        yol = KOK / ad
        ozet = _sha(yol) if yol.is_file() else None
        kayit.append({"dosya": ad, "var": yol.is_file(), "sha256": ozet, "uyusuyor": ozet == beklenen})
    return kayit


def internetsiz():
    bulunan = []
    for ad in KOD:
        metin = (KOK / ad).read_text(encoding="utf-8")
        for iz in AG:
            if iz in metin:
                bulunan.append("{0}:{1}".format(ad, iz))
    model = (KOK / "gelistirme" / "v20" / "v20_cpu" / "v20_best.onnx").is_file()
    return {"ag_cagrisi": bulunan, "model_yerel": model, "internetsiz_hazir": not bulunan and model}


def hazirlik():
    kamera = kamera_durumu()
    kamera["fiziksel_kamera_testi"] = False
    kamera["not"] = "Kamera açıksa bile sentetik senaryo fiziksel test değildir."
    return {
        "donanim": kimlik(),
        "paketler": paketler(),
        "internetsiz": internetsiz(),
        "kamera": kamera,
        "senaryolar": ["basarili", "basarisiz", "belirsiz"],
        "o1_basari": False,
        "prova": kimlik()["prova"],
    }


def main():
    kayit = hazirlik()
    hedef = KOK / "cikti"
    hedef.mkdir(exist_ok=True)
    (hedef / "o1-on-hazirlik.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(kayit, ensure_ascii=False))
    return 0 if all(p["uyusuyor"] for p in kayit["paketler"]) and kayit["internetsiz"]["internetsiz_hazir"] else 1


if __name__ == "__main__":
    sys.exit(main())
