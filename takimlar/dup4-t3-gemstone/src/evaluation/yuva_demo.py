"""Sentetik yuva deneyi ve gerçek görüntü karşılaştırması. Fiziksel sonuç yazmaz.

    py -3 src/evaluation/yuva_demo.py
"""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

KOK = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.adapter import uyarla
from vision.modul import GorselModul
from vision.yuva import degerlendir, uygula


def _profil():
    return {
        "profil": "sentetik-test",
        "dogrulanmis": True,
        "fiziksel_olcum": False,
        "sentetik": True,
        "referans": "bearing",
        "bulaniklik_esigi": 12.0,
        "halka_dis_kenar": 0.08,
        "halka_ic_kenar": 0.1,
        "yuvalar": {
            "washer": {"dx": 0, "dy": -70, "dis": 24, "ic": 12},
            "circlip": {"dx": 78, "dy": 0, "dis": 16, "ic": 8},
        },
    }


def _referans():
    return [
        {"name": "bearing", "bbox": [130, 130, 190, 190], "confidence": 0.95},
        {"name": "shaft", "bbox": [150, 150, 170, 210], "confidence": 0.9},
    ]


def _ciz(merkez, yaricap, dolu=False):
    img = np.full((320, 320, 3), 25, np.uint8)
    if dolu:
        cv.circle(img, merkez, yaricap - 4, (180, 180, 180), -1)
    cv.circle(img, merkez, yaricap, (210, 210, 210), 2)
    return img


def _gozlem(img, tespitler, profil, kare, zaman, nokta, olay):
    rapor = degerlendir(img, tespitler, profil)
    satirlar = []
    for pid, ad in (("S1", "shaft"), ("B1", "bearing"), ("W1", "washer"), ("C1", "circlip"), ("K1", "cover")):
        kutu = next((aday["bbox"] for aday in tespitler if aday["name"] == ad), None)
        satirlar.append(
            {
                "session_id": "yuva-demo",
                "frame_id": kare,
                "timestamp_ms": zaman,
                "part_id": pid,
                "bbox": kutu,
                "confidence": 0.9 if kutu else None,
                "visibility": "VISIBLE" if kutu else "UNKNOWN",
                "evidence_id": "ev-{0}-{1}".format(kare, pid),
                "event_type": olay,
            }
        )
    uygula(satirlar, rapor)
    return uyarla(
        satirlar,
        decision_point_id=nokta,
        source="representative",
        image={"width": 320, "height": 320, "path": kare + ".png"},
        session_id="yuva-demo",
        event_type=olay,
        timestamp_ms=zaman,
        frame_id=kare,
    ), rapor


def _senaryo(ad, kareler):
    profil = _profil()
    bag = KararBaglanti(test_recetesi())
    kayitlar = []
    son_karar = None
    son_plan = None
    for img, tespitler, kare, zaman, nokta, olay in kareler:
        gozlem, rapor = _gozlem(img, tespitler, profil, kare, zaman, nokta, olay)
        karar = bag.karar(gozlem)
        plan = kurtar(test_recetesi(), karar, ortam="test", plan_id="demo-" + ad)
        if plan.mesaj is not None and plan.mesaj.get("status") == "PLAN_FOUND":
            son_plan = plan
        son_karar = karar
        kayitlar.append(
            {
                "kare": kare,
                "olay": olay,
                "yuva": rapor["yuvalar"],
                "error_codes": list(karar["error_codes"]),
                "plan": plan.neden,
            }
        )
    dogrulama = None
    if son_plan is not None and kareler[-1][5] == "RECHECK":
        gozlem, _rapor = _gozlem(*kareler[-1][:2], profil, kareler[-1][2], kareler[-1][3], kareler[-1][4], kareler[-1][5])
        sonuc = dogrula_plani(test_recetesi(), son_plan.mesaj, [gozlem], son_karar, ortam="test")
        dogrulama = {"neden": sonuc.neden, "result": None if sonuc.mesaj is None else sonuc.mesaj.get("result"), "gercek_basari": sonuc.gercek_basari}
    return {"ad": ad, "sentetik": True, "fiziksel_test": False, "kare": kayitlar, "dogrulama": dogrulama}


def _gercek():
    modul = GorselModul()
    kayitlar = []
    for ad in ("extra10_eksik_pul.png", "extra10_eksik_segman.png", "p00_s16_1.jpg"):
        kok = KOK / "training" / "v19" / "veri" / "images" / "train" / ad
        if not kok.is_file():
            kok = KOK / "test-seti" / "goruntuler" / ad
        goruntu = cv.imread(str(kok))
        modul.gozlem({"session_id": "gercek", "frame_id": kok.stem, "timestamp_ms": 1000, "event_type": "OBSERVE"}, goruntu)
        kayitlar.append(
            {
                "dosya": kok.name,
                "sentetik": False,
                "fiziksel_test": False,
                "dogrulanmis": modul.son_yuva["dogrulanmis"],
                "yuvalar": modul.son_yuva["yuvalar"],
                "e01": False,
            }
        )
    return kayitlar


def main():
    klasor = KOK / "cikti" / "yuva-sentetik"
    klasor.mkdir(parents=True, exist_ok=True)
    pul = _ciz((160, 90), 20)
    segman = _ciz((238, 160), 13)
    cv.imwrite(str(klasor / "pul-bos.png"), pul)
    cv.imwrite(str(klasor / "segman-bos.png"), segman)
    referans = _referans()
    rapor = {
        "resmi_sonuc": False,
        "fiziksel_test": False,
        "sentetik_uyari": "Sentetik geometri. Fiziksel doğrulama değildir.",
        "onceki": "YOLO kutusu yoksa yuva UNKNOWN kalır ve E01 çıkmaz.",
        "yeni": "Doğrulanmış halka kanıtı iki ayrı karede VISIBLE ve kutusu boş Observation üretir. E01 karar motorundan gelir.",
        "sentetik": [
            _senaryo("eksik_pul", [
                (pul, referans, "pul-1", 1000, "D1", "OBSERVE"),
                (pul, referans, "pul-2", 2000, "D2", "OBSERVE"),
            ]),
            _senaryo("eksik_segman", [
                (segman, referans, "segman-1", 1000, "D1", "OBSERVE"),
                (segman, referans, "segman-2", 2000, "D2", "OBSERVE"),
            ]),
            _senaryo("duzeltme", [
                (pul, referans, "h1", 1000, "D1", "OBSERVE"),
                (pul, referans, "h2", 2000, "D2", "OBSERVE"),
                (_ciz((160, 90), 20, True), referans + [{"name": "washer", "bbox": [138, 68, 182, 112], "confidence": 0.92}], "d1", 3000, "R1", "RECHECK"),
                (_ciz((160, 90), 20, True), referans + [{"name": "washer", "bbox": [138, 68, 182, 112], "confidence": 0.92}], "d2", 4000, "R2", "RECHECK"),
            ]),
        ],
        "gercek": _gercek(),
    }
    metin = json.dumps(rapor, ensure_ascii=False, indent=2) + "\n"
    (KOK / "cikti" / "yuva-demo.json").write_text(metin, encoding="utf-8")
    (KOK / "ui" / "yuva-demo.json").write_text(metin, encoding="utf-8")
    print(json.dumps({"sentetik": [kayit["ad"] for kayit in rapor["sentetik"]], "gercek": [kayit["dosya"] for kayit in rapor["gercek"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
