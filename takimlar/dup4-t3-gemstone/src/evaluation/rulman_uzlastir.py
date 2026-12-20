"""Rulman güven ve sayım uzlaştırması. Model ve min_conf değişmez.

    py -3 src/evaluation/rulman_uzlastir.py
"""

import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2 as cv

from vision.runtime import detect, observe, oturum_al, tespit

ESIK = 0.5
ZAYIF = 0.3


def _etiket_kutu(yol, genislik, yukseklik):
    kutular = []
    if not yol.is_file():
        return kutular
    for satir in yol.read_text(encoding="utf-8").splitlines():
        if not satir.strip():
            continue
        sinif, x, y, w, h = satir.split()
        if int(sinif) != 1:
            continue
        cx, cy, bw, bh = float(x) * genislik, float(y) * yukseklik, float(w) * genislik, float(h) * yukseklik
        kutular.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return kutular


def _ciz(goruntu, kutular, hedef, yazi):
    tuval = goruntu.copy()
    for kutu, etiket in kutular:
        x1, y1, x2, y2 = [int(round(v)) for v in kutu]
        cv.rectangle(tuval, (x1, y1), (x2, y2), (0, 180, 255), 2)
        cv.putText(tuval, etiket, (x1, max(16, y1 - 6)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1, cv.LINE_AA)
    cv.putText(tuval, yazi, (8, 22), cv.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv.LINE_AA)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(hedef), tuval)


def uzlastir():
    goruntu_kok = KOK / "training" / "v19" / "veri" / "images" / "test"
    etiket_kok = KOK / "training" / "v19" / "veri" / "labels" / "test"
    ayar = json.loads((KOK / "configs" / "vision.json").read_text(encoding="utf-8"))
    oturum = oturum_al(str(KOK / "model" / "v19_best.onnx"), "cpu")
    cikti = KOK / "cikti" / "rulman-unknown"
    kayitlar = []
    ham_05 = 0
    ham_03_ek = 0
    son_n = 0
    etiket_kutu = 0
    etiket_kare = 0
    etiketsiz = 0
    alti = []
    unknown = []
    for yol in sorted(goruntu_kok.iterdir()):
        if yol.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        goruntu = cv.imread(str(yol))
        if goruntu is None:
            continue
        yukseklik, genislik = goruntu.shape[:2]
        etiket = _etiket_kutu(etiket_kok / (yol.stem + ".txt"), genislik, yukseklik)
        etiket_kutu += len(etiket)
        if etiket:
            etiket_kare += 1
        else:
            etiketsiz += 1
        ham = [aday for aday in detect(oturum, goruntu, ESIK) if aday["name"] == "bearing"]
        zayif = [aday for aday in detect(oturum, goruntu, ZAYIF) if aday["name"] == "bearing"]
        tam = tespit(oturum, goruntu, ESIK)
        son = [aday for aday in tam if aday["name"] == "bearing"]
        ham_05 += len(ham)
        son_n += len(son)
        if not ham and son:
            ham_03_ek += len(son)
        for aday in son:
            if aday["confidence"] < ESIK:
                alti.append(
                    {
                        "dosya": yol.name,
                        "guven": round(float(aday["confidence"]), 4),
                        "yontem": aday.get("method"),
                        "kutu": aday["bbox"],
                        "ham_0_5": [round(float(a["confidence"]), 4) for a in ham],
                        "ham_0_3": [round(float(a["confidence"]), 4) for a in zayif],
                    }
                )
        cfg = dict(ayar)
        cfg["session_id"] = "rulman-uzlastir"
        satir = observe(goruntu, tam, cfg, yol.stem, 1000, "OBSERVE")
        rulman = next(parca for parca in satir if parca["part_id"] == "B1")
        neden = None
        if rulman["visibility"] != "VISIBLE" and son:
            if len(son) != 1:
                neden = "tek_aday_degil"
            elif son[0]["confidence"] < ESIK:
                neden = "guven_esik_alti"
            else:
                neden = "roi_veya_diger"
        if neden:
            unknown.append(
                {
                    "dosya": yol.name,
                    "neden": neden,
                    "tespit_adet": len(son),
                    "guvenler": [round(float(a["confidence"]), 4) for a in son],
                    "etiket_adet": len(etiket),
                }
            )
            cizimler = [(aday["bbox"], "rulman {0:.3f}".format(aday["confidence"])) for aday in son]
            _ciz(goruntu, cizimler, cikti / (yol.stem + ".jpg"), neden)
        kayitlar.append(yol.name)
    rapor = {
        "resmi_sonuc": False,
        "model": "model/v19_best.onnx",
        "min_conf": ESIK,
        "kare": len(kayitlar),
        "etiket_kutu": etiket_kutu,
        "etiket_kare": etiket_kare,
        "etiketsiz_kare": etiketsiz,
        "filtre_oncesi_0_5": ham_05,
        "yedek_yol_ek": ham_03_ek,
        "filtre_sonrasi_tespit": son_n,
        "esik_alti_tespit": alti,
        "unknown_rulman": unknown,
        "not": "0.5 altı güven, tespit() içindeki rulman dönüş yedek yolundan gelir. observe min_conf altında VISIBLE yazmaz.",
    }
    hedef = KOK / "cikti" / "rulman-uzlastirma.json"
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rapor


def main():
    rapor = uzlastir()
    print(json.dumps(rapor, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
