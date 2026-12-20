"""Ayrı değerlendirme raporları. Resmî sonuc.json yazılmaz.

    py -3 src/evaluation/rapor.py
"""

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.mantik import calistir as mantik_calistir
from evaluation.sentetik import olc, olc_ek, olustur
from evaluation.yolo_ucdan import calistir as yolo_calistir


KOK = Path(__file__).resolve().parents[2]


def topla():
    olustur()
    mantik = mantik_calistir()
    sentetik = olc()
    ek = olc_ek()
    try:
        yolo = yolo_calistir()
    except Exception as exc:
        yolo = {"resmi_sonuc": False, "yolo": True, "hata": str(exc), "neden": "yolo_calismadi"}
    fiziksel = {
        "resmi_sonuc": False,
        "physical_data_collected": False,
        "neden": "fiziksel_montaj_verisi_yok",
        "tp": None,
        "fp": None,
        "fn": None,
        "micro_f1": None,
    }
    return {
        "resmi_sonuc": False,
        "mantik": _ozet(mantik),
        "sentetik": _ozet(sentetik),
        "ek_senaryolar": ek,
        "yolo": yolo,
        "fiziksel": fiziksel,
        "protokol": {
            "kapsam_disi_fn": True,
            "aciklama": "A yalnız E01, B E01 ve E02 üretir. Beklenen E03/E04 A ve B için FN sayılır. Protokol bütün kodları aynı evrende toplar.",
        },
    }


def _ozet(rapor):
    return {
        "resmi_sonuc": False,
        "deneyler": {
            ad: {
                "tp": rapor["deneyler"][ad]["tp"],
                "fp": rapor["deneyler"][ad]["fp"],
                "fn": rapor["deneyler"][ad]["fn"],
                "precision": rapor["deneyler"][ad]["precision"],
                "recall": rapor["deneyler"][ad]["recall"],
                "micro_f1": rapor["deneyler"][ad]["micro_f1"],
                "kodlar": rapor["deneyler"][ad]["kodlar"],
            }
            for ad in rapor["deneyler"]
        },
    }


def main():
    rapor = topla()
    hedef = KOK / "cikti" / "degerlendirme-ayri.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"resmi_sonuc": False, "mantik_C": rapor["mantik"]["deneyler"]["C"]["micro_f1"], "sentetik_C": rapor["sentetik"]["deneyler"]["C"]["micro_f1"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
