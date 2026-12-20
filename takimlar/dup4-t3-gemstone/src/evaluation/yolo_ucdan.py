"""Tek görüntüde YOLO → Observation → karar. Resmî Micro F1 değildir.

Eşik ve model dosyası değişmez. Kutu F1 bu dosyada yeniden ölçülmez.
"""

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import KararBaglanti
from vision.modul import GorselModul


KOK = Path(__file__).resolve().parents[2]


def calistir(goruntu=None):
    goruntu = Path(goruntu) if goruntu else KOK / "test-seti" / "goruntuler" / "p00_s16_0.jpg"
    recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    modul = GorselModul()
    cerceve = {
        "decision_point_id": "T01",
        "source": "representative",
        "image": {"width": 320, "height": 320, "path": str(goruntu.resolve())},
        "session_id": "yolo-ucdan",
        "event_type": "OBSERVE",
        "timestamp_ms": 1000,
        "frame_id": goruntu.stem,
    }
    satirlar = modul.gozlem(cerceve)
    from vision.adapter import uyarla

    gozlem = uyarla(satirlar, decision_point_id="T01", source="representative", image=cerceve["image"], session_id="yolo-ucdan", event_type="OBSERVE", timestamp_ms=1000, frame_id=goruntu.stem)
    karar = KararBaglanti(recete).karar(gozlem)
    return {
        "resmi_sonuc": False,
        "yolo": True,
        "sentetik_mantik": False,
        "model": "model/v19_best.onnx",
        "esik": 0.5,
        "dosya": goruntu.name,
        "gorunurluk": {parca["part_id"]: parca["visibility"] for parca in gozlem["parts"]},
        "kutu": {parca["part_id"]: parca["bbox"] is not None for parca in gozlem["parts"]},
        "assembly_state": {parca["part_id"]: parca["assembly_state"] for parca in karar["parts"]},
        "error_codes": list(karar["error_codes"]),
        "risk": karar["risk"],
        "gap_mm": {parca["part_id"]: parca["gap_mm"] for parca in gozlem["parts"]},
        "neden": "tek_kare_ve_dogrulanmamis_recete",
    }


def main():
    rapor = calistir()
    hedef = KOK / "cikti" / "yolo-ucdan.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False))


if __name__ == "__main__":
    main()
