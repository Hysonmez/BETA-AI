"""Gerçek görüntü veya video üzerinde YOLO → Observation → karar.

Sentetik oturum ve O1 kart ölçümü değildir. Üretim reçetesi kullanılır.
Beklenen etiket okunmaz. Tek kare montaj durumu yazmaz.

    py -3 src/evaluation/gercek_ucdan.py --kaynak test-seti/goruntuler/p00_s16_0.jpg
"""

import argparse
import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import KararBaglanti
from recovery.recover import kurtar
from vision.adapter import uyarla
from vision.modul import GorselModul


KOK = Path(__file__).resolve().parents[2]
GORUNTU = {".jpg", ".jpeg", ".png"}
VIDEO = {".avi", ".mp4", ".mov", ".mkv"}


def calistir(kaynak, limit=8):
    kaynak = Path(kaynak)
    if not kaynak.exists():
        return _bos("kaynak_yok", kaynak)
    recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    if recete.get("role") != "production":
        raise ValueError("uretim_recetesi_degil")
    kareler = _kareler(kaynak, limit)
    if not kareler:
        return _bos("kare_yok", kaynak)
    modul = GorselModul()
    bag = KararBaglanti(recete)
    noktalar = []
    for sira, (ad, goruntu, zaman) in enumerate(kareler, start=1):
        nokta = "T{0:02d}".format(sira)
        cerceve = {
            "decision_point_id": nokta,
            "source": "representative",
            "image": {"width": int(goruntu.shape[1]), "height": int(goruntu.shape[0]), "path": str(kaynak.resolve())},
            "session_id": "gercek-ucdan",
            "event_type": "OBSERVE",
            "timestamp_ms": zaman,
            "frame_id": ad,
        }
        satirlar = modul.gozlem(cerceve)
        gozlem = uyarla(
            satirlar,
            decision_point_id=nokta,
            source="representative",
            image=cerceve["image"],
            session_id="gercek-ucdan",
            event_type="OBSERVE",
            timestamp_ms=zaman,
            frame_id=ad,
        )
        karar = bag.karar(gozlem)
        kurtarma = kurtar(recete, karar, ortam="production", plan_id="plan_" + nokta)
        noktalar.append(
            {
                "decision_point_id": nokta,
                "frame_id": ad,
                "gorunurluk": {parca["part_id"]: parca["visibility"] for parca in gozlem["parts"]},
                "assembly_state": {parca["part_id"]: parca["assembly_state"] for parca in karar["parts"]},
                "error_codes": list(karar["error_codes"]),
                "risk": karar["risk"],
                "gap_mm": {parca["part_id"]: parca["gap_mm"] for parca in gozlem["parts"]},
                "kurtarma": kurtarma.neden,
                "plan": None if kurtarma.mesaj is None else kurtarma.mesaj.get("status"),
            }
        )
    return {
        "resmi_sonuc": False,
        "sentetik": False,
        "o1_olcumu": False,
        "physical_data_collected": False,
        "yolo": True,
        "model": "model/v19_best.onnx",
        "esik": 0.5,
        "recete": "configs/assembly_recipe.json",
        "kaynak": str(kaynak),
        "noktalar": noktalar,
        "neden": "uretim_recetesi_dogrulanmadi",
    }


def _kareler(kaynak, limit):
    import cv2 as cv

    if kaynak.is_file() and kaynak.suffix.lower() in GORUNTU:
        goruntu = cv.imread(str(kaynak))
        if goruntu is None:
            return []
        return [(kaynak.stem, goruntu, 1000)]
    if kaynak.is_dir():
        dosyalar = sorted(yol for yol in kaynak.iterdir() if yol.suffix.lower() in GORUNTU)[:limit]
        kareler = []
        for sira, yol in enumerate(dosyalar):
            goruntu = cv.imread(str(yol))
            if goruntu is None:
                continue
            kareler.append((yol.stem, goruntu, 1000 + sira * 1000))
        return kareler
    if kaynak.is_file() and kaynak.suffix.lower() in VIDEO:
        cap = cv.VideoCapture(str(kaynak))
        if not cap.isOpened():
            return []
        kareler = []
        sira = 0
        while sira < limit:
            ok, goruntu = cap.read()
            if not ok or goruntu is None:
                break
            zaman = int(cap.get(cv.CAP_PROP_POS_MSEC) or (sira * 1000))
            if kareler and zaman <= kareler[-1][2]:
                zaman = kareler[-1][2] + 1
            kareler.append(("frame_{0:03d}".format(sira + 1), goruntu, zaman if zaman > 0 else 1000 + sira * 1000))
            sira += 1
        cap.release()
        return kareler
    return []


def _bos(neden, kaynak):
    return {
        "resmi_sonuc": False,
        "sentetik": False,
        "o1_olcumu": False,
        "physical_data_collected": False,
        "yolo": False,
        "kaynak": str(kaynak),
        "noktalar": [],
        "neden": neden,
    }


def main():
    ayristirici = argparse.ArgumentParser()
    ayristirici.add_argument("--kaynak", required=True)
    ayristirici.add_argument("--limit", type=int, default=8)
    arg = ayristirici.parse_args()
    rapor = calistir(arg.kaynak, arg.limit)
    hedef = KOK / "cikti" / "gercek-ucdan.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"neden": rapor["neden"], "nokta": len(rapor["noktalar"]), "resmi_sonuc": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
