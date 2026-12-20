"""Oturum çıktılarını ayrı bir arşive koyar. Korunan ZIP dosyalarına yazmaz.

    py -3 src/o1_sonuc_paketle.py
"""

import json
import sys
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
KORUNAN = {
    "DUP4_CALISAN_PUL_V1.zip",
    "DUP4_O1_V19_FINAL.zip",
    "DUP4_O1_V20_ROI_ADAY.zip",
    "DUP4_O1_V20_ROI_ADAY_V2.zip",
}
CIKTI = KOK / "cikti"
ARSIV = CIKTI / "DUP4_OTURUM_SONUC.zip"


def paketle():
    if ARSIV.name in KORUNAN:
        raise RuntimeError("korunan_zip")
    CIKTI.mkdir(exist_ok=True)
    adlar = [
        yol
        for yol in CIKTI.rglob("*")
        if yol.is_file() and yol.name != ARSIV.name and yol.suffix.lower() != ".zip"
    ]
    with zipfile.ZipFile(ARSIV, "w", compression=zipfile.ZIP_DEFLATED) as arsiv:
        for yol in sorted(adlar):
            arsiv.write(yol, yol.relative_to(CIKTI).as_posix())
        arsiv.writestr(
            "OKU.txt",
            "Sentetik senaryo çıktısı. Fiziksel kamera testi değildir.\nO1 başarısı ancak kart kaydı ayrıca doğrulanırsa yazılır.\n",
        )
    return {"arsiv": str(ARSIV), "dosya": len(adlar) + 1, "o1_basari": False, "fiziksel_kamera_testi": False}


if __name__ == "__main__":
    print(json.dumps(paketle(), ensure_ascii=False))
    sys.exit(0)
