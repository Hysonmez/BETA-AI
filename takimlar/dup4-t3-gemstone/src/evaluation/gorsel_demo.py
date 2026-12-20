"""Gerçek V19 çıkarımı ile görsel demonstrasyon. Temsilî JSON senaryosu değildir.

Gri 64x64 sentetik oturumlar bu dosyada çalışmaz. Sabit hata veya başarı yazılmaz.
Test reçetesi temsilîdir. Üretim reçetesi değişmez.

    py -3 src/evaluation/gorsel_demo.py --girdi test-seti/goruntuler --adet 8
"""

import argparse
import json
import sys
from pathlib import Path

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
from vision.runtime import tespit

UZANTI = {".jpg", ".jpeg", ".png"}
SENARYOLAR = (
    "dogru_montaj",
    "eksik_pul",
    "eksik_segman",
    "eksik_rulman",
    "eksik_mil",
    "eksik_kapak",
    "yanlis_konum",
    "yanlis_sira",
    "ortulu_parca",
    "duzeltme_sonrasi_yeniden_kontrol",
)


def _kareler(kok, adet):
    yollar = sorted(yol for yol in Path(kok).iterdir() if yol.is_file() and yol.suffix.lower() in UZANTI)
    if adet:
        yollar = yollar[:adet]
    return yollar


def _gozlem(modul, yol, indeks, olay="OBSERVE"):
    import cv2 as cv

    goruntu = cv.imread(str(yol))
    if goruntu is None:
        return None, None, None
    yukseklik, genislik = goruntu.shape[:2]
    zaman = (indeks + 1) * 1000 + (1 if olay == "RECHECK" else 0)
    cerceve = {
        "session_id": "gorsel-demo",
        "frame_id": yol.stem,
        "timestamp_ms": zaman,
        "event_type": olay,
        "image": {"width": genislik, "height": yukseklik, "path": str(yol.resolve())},
    }
    ham = modul.gozlem(cerceve, goruntu)
    kutular = tespit(modul.oturum(), goruntu, 0.5)
    gozlem = uyarla(
        ham,
        decision_point_id="D{0:04d}".format(indeks + 1) if olay == "OBSERVE" else "R{0:04d}".format(indeks + 1),
        source="representative",
        image=cerceve["image"],
        session_id="gorsel-demo",
        event_type=olay,
        timestamp_ms=zaman,
        frame_id=yol.stem,
    )
    return goruntu, kutular, gozlem


def calistir(girdi, adet=8, cikti=None):
    recete = test_recetesi()
    modul = GorselModul()
    kayitlar = []
    for indeks, yol in enumerate(_kareler(girdi, adet)):
        _goruntu, kutular, gozlem = _gozlem(modul, yol, indeks)
        if gozlem is None:
            kayitlar.append({"dosya": yol.name, "okundu": False, "neden": "goruntu_okunamadi"})
            continue
        bag = KararBaglanti(recete)
        karar = bag.karar(gozlem)
        plan = kurtar(recete, karar, ortam="test", plan_id="demo-" + yol.stem)
        _g2, _k2, yeniden_gozlem = _gozlem(modul, yol, indeks, "RECHECK")
        yeniden_karar = KararBaglanti(recete).karar(yeniden_gozlem)
        dogrulama = None
        if plan.mesaj is not None:
            dogrulama = dogrula_plani(recete, plan.mesaj, [yeniden_gozlem], yeniden_karar, ortam="test")
        kayitlar.append(
            {
                "dosya": yol.name,
                "okundu": True,
                "yolo": [
                    {
                        "sinif": aday["name"],
                        "guven": float(aday["confidence"]),
                        "kutu": aday["bbox"],
                        "yontem": aday.get("method"),
                    }
                    for aday in kutular
                ],
                "gozlem": [
                    {
                        "part_id": parca["part_id"],
                        "visibility": parca["visibility"],
                        "confidence": parca["confidence"],
                        "bbox": parca["bbox"],
                    }
                    for parca in gozlem["parts"]
                ],
                "karar": {
                    "decision_point_id": karar["decision_point_id"],
                    "error_codes": list(karar["error_codes"]),
                    "risk": karar["risk"],
                    "assembly_state": {parca["part_id"]: parca["assembly_state"] for parca in karar["parts"]},
                },
                "kurtarma": {"neden": plan.neden, "status": None if plan.mesaj is None else plan.mesaj.get("status")},
                "yeniden": {
                    "frame_id": yeniden_gozlem["frame_id"],
                    "event_type": yeniden_gozlem["event_type"],
                    "ayni_kare": yeniden_gozlem["frame_id"] == gozlem["frame_id"],
                    "dogrulama": None if dogrulama is None else {"neden": dogrulama.neden, "result": None if dogrulama.mesaj is None else dogrulama.mesaj.get("result")},
                },
            }
        )
    senaryo = {
        ad: {
            "sonuc": "yetersiz_kanit",
            "neden": "Sıralı fiziksel montaj görüntüsü yok. Kolaj veya tek kare senaryo kanıtı sayılmaz.",
        }
        for ad in SENARYOLAR
    }
    rapor = {
        "resmi_sonuc": False,
        "o1_olcumu": False,
        "mod": "gorsel_demonstrasyon",
        "yolo": True,
        "model": "model/v19_best.onnx",
        "min_conf": 0.5,
        "recete": recete.get("recipe_id"),
        "recete_rol": recete.get("role"),
        "recete_uyari": "Temsilî test reçetesi. Fiziksel doğrulama değildir. Üretim reçetesi değildir.",
        "sabit_sonuc": False,
        "kare": kayitlar,
        "senaryolar": senaryo,
    }
    hedef = Path(cikti) if cikti else KOK / "cikti" / "gorsel-demo.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rapor


def main():
    ayristirici = argparse.ArgumentParser()
    ayristirici.add_argument("--girdi", type=Path, default=KOK / "test-seti" / "goruntuler")
    ayristirici.add_argument("--adet", type=int, default=8)
    ayristirici.add_argument("--cikti", type=Path, default=None)
    argumanlar = ayristirici.parse_args()
    rapor = calistir(argumanlar.girdi, argumanlar.adet, argumanlar.cikti)
    print(json.dumps({"kare": len(rapor["kare"]), "recete": rapor["recete"], "uyari": rapor["recete_uyari"], "senaryo": {ad: kayit["sonuc"] for ad, kayit in rapor["senaryolar"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
