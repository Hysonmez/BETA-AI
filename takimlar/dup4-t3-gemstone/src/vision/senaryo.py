"""YOLO gözlemini mevcut karar motorundan geçirir. İkinci motor yazmaz.

Üretim reçetesi doğrulanmadığı için E01–E04 resmi kod üretmez.
Görüntü yetersizse parça UNKNOWN kalır. Kalibrasyon yoksa gap_mm null kalır.
"""

import json
from pathlib import Path

from app import GorselBaglanti, KararBaglanti, ac
from vision.modul import GorselModul


KOK = Path(__file__).resolve().parents[2]


def recete_oku(yol=None):
    hedef = Path(yol) if yol else KOK / "configs" / "assembly_recipe.json"
    return json.loads(hedef.read_text(encoding="utf-8"))


def gozlem_karar(modul, recete, cerceve, hafiza_sahibi=None):
    gozlem = GorselBaglanti(modul).gozlem(cerceve)
    bag = hafiza_sahibi or KararBaglanti(recete)
    karar = bag.karar(gozlem)
    return gozlem, karar, bag


def senaryolar(goruntu, modul=None, recete=None):
    """Dört sözleşmeli uç. Her uç kendi oturumundadır. Üretim reçetesi hata kodu yazmaz."""
    modul = modul or GorselModul(model=str(KOK / "model" / "v19_best.onnx"))
    recete = recete or recete_oku()
    return {
        "yetersiz": _tek(modul, recete, _cerceve(goruntu, "Y0", 1000, "OBSERVE", yol=None, oturum="yetersiz")),
        "e01": _tek(modul, recete, _cerceve(goruntu, "E01", 2000, "OBSERVE", oturum="e01")),
        "e02": _tek(modul, recete, _cerceve(goruntu, "E02", 3000, "OBSERVE", oturum="e02")),
        "e03": _tek(modul, recete, _cerceve(goruntu, "E03", 4000, "INSTALL", oturum="e03")),
        "e04": _tek(modul, recete, _cerceve(goruntu, "E04", 5000, "CLOSE", oturum="e04")),
        "recheck": _tek(modul, recete, _cerceve(goruntu, "R1", 6000, "RECHECK", oturum="recheck")),
        "kalibrasyon": recete.get("verification", {}).get("tolerances_measured"),
    }


def _tek(modul, recete, cerceve):
    gozlem, karar, _bag = gozlem_karar(modul, recete, cerceve, KararBaglanti(recete))
    return _ozet(gozlem, karar)


def kayit_yaz(goruntu, klasor, recete_yolu=None):
    """Gerçek tespiti temsilî hatta yazar. Başarı uydurmaz."""
    recete = recete_oku(recete_yolu or (KOK / "tests" / "fixtures" / "assembly_recipe_mock.json"))
    modul = GorselModul(model=str(KOK / "model" / "v19_best.onnx"))
    cerceve = _cerceve(goruntu, "T04", 4000, "OBSERVE", oturum="v19-oturum")
    gozlem, karar, _bag = gozlem_karar(modul, recete, cerceve)
    hat = ac("representative", recete, klasor)
    return hat.isle(gozlem, karar)


def _cerceve(goruntu, nokta, zaman, olay, yol=..., oturum="senaryo"):
    if yol is ...:
        yol = str(Path(goruntu).resolve()) if goruntu else None
    genislik, yukseklik = _olcu(yol)
    return {
        "decision_point_id": nokta,
        "source": "representative",
        "session_id": oturum,
        "event_type": olay,
        "timestamp_ms": zaman,
        "frame_id": nokta,
        "image": {"width": genislik, "height": yukseklik, "path": yol},
        "model": str(KOK / "model" / "v19_best.onnx"),
    }


def _olcu(yol):
    if not yol:
        return 320, 320
    import cv2 as cv

    goruntu = cv.imread(yol)
    if goruntu is None:
        return 320, 320
    yukseklik, genislik = goruntu.shape[:2]
    return genislik, yukseklik


def _ozet(gozlem, karar):
    parcalar = []
    for parca in gozlem["parts"]:
        parcalar.append(
            {
                "part_id": parca["part_id"],
                "class_name": parca["class_name"],
                "visibility": parca["visibility"],
                "confidence": parca["confidence"],
                "bbox": parca["bbox"],
                "gap_mm": parca["gap_mm"],
            }
        )
    return {
        "event_type": gozlem["event_type"],
        "parts": parcalar,
        "error_codes": None if karar is None else karar["error_codes"],
        "risk": None if karar is None else karar["risk"],
        "assembly_state": None if karar is None else [parca["assembly_state"] for parca in karar["parts"]],
    }
