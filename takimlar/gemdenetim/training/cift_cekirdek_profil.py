"""T3-GEM-O1 (TI AM67A) üzerinde 1-Çekirdek vs 2-Çekirdek C7x+MMA ve Heterojen CIE-Lab profili.

Ölçer:
  1. Tek çekirdek C7x_1 (v1 — renk kolu kapalı)
  2. Tek çekirdek C7x_1 + eşzamanlı ARM A53 CIE-Lab renk kolu (v3 — gizli gecikme testi)
  3. Çift çekirdek C7x_1 + C7x_2 (core_number=1 & 2) + eşzamanlı ARM A53 CIE-Lab (yüksek verimli hat)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from auroc import auroc, esik_metrikleri, ortalama_kesinlik  # noqa: E402
from model import CiftCekirdekGemDenetim, GemDenetim, goruntu_oku  # noqa: E402
from sistem import IslemCpuOlcer, en_yuksek_sicaklik, islem_bellegi_mb, kart_bilgisi  # noqa: E402


def _test_yukle(test_seti: Path) -> tuple[list[np.ndarray], np.ndarray]:
    g_dir = test_seti / "goruntuler"
    ornekler = [(p, 0) for p in sorted((g_dir / "saglam").glob("*.jpg"))] + \
               [(p, 1) for p in sorted((g_dir / "kusurlu").glob("*.jpg"))]
    return [goruntu_oku(p) for p, _ in ornekler], np.array([e for _, e in ornekler], dtype=int)


def _tek_cekirdek_olc(model_dizini: Path, goruntuler: list[np.ndarray], y: np.ndarray,
                      renk_kolu: bool, ad: str) -> dict:
    m = GemDenetim(model_dizini, mod="tidl", ayrinti=False, renk_kolu=renk_kolu)
    m.skorla(goruntuler[0])  # ısınma
    cpu = IslemCpuOlcer()
    t0 = time.perf_counter()
    skorlar, model_ms, top_ms = [], [], []
    for g in goruntuler:
        s, _, sure = m.skorla(g)
        skorlar.append(s)
        model_ms.append(sure["model"])
        top_ms.append(sure["toplam"])
    gecen = time.perf_counter() - t0
    sc = np.array(skorlar)
    em = esik_metrikleri(y, sc, m.esik)
    sonuc = {
        "ad": ad, "cekirdek": 1, "renk_kolu": renk_kolu, "tidl": m.tidl_kullaniliyor,
        "auroc": round(float(auroc(y, sc)), 4), "ap": round(float(ortalama_kesinlik(y, sc)), 4),
        "f1": round(float(em["f1"]), 4), "precision": round(float(em["precision"]), 4),
        "recall": round(float(em["recall"]), 4), "fpr": round(float(em["yanlis_alarm_orani"]), 4),
        "fps_gercek": round(len(goruntuler) / gecen, 2),
        "gecikme_model_ms": round(float(np.mean(model_ms)), 2),
        "gecikme_toplam_ms": round(float(np.mean(top_ms)), 2),
        "cpu_yuzde": round(cpu.yuzde(), 1),
        "ram_tepe_mb": round(islem_bellegi_mb()["tepe_mb"] or 0.0, 1),
        "soc_c": round(en_yuksek_sicaklik() or 0.0, 1),
    }
    print(f"[{ad}] AUROC={sonuc['auroc']:.4f} F1={sonuc['f1']:.4f} Rec={sonuc['recall']*100:.1f}% "
          f"FPR={sonuc['fpr']*100:.1f}% | {sonuc['fps_gercek']:.2f} FPS (model {sonuc['gecikme_model_ms']} ms, "
          f"CPU {sonuc['cpu_yuzde']}%)", flush=True)
    m.kapat()
    del m
    gc.collect()
    return sonuc


def _cift_cekirdek_olc(model_dizini: Path, goruntuler: list[np.ndarray], y: np.ndarray,
                       renk_kolu: bool, ad: str) -> dict:
    try:
        cift = CiftCekirdekGemDenetim(model_dizini, cekirdekler=(1, 2), renk_kolu=renk_kolu)
        cift.toplu_skorla(goruntuler[:2])  # ısınma
        cpu = IslemCpuOlcer()
        sonuclar, gecen = cift.toplu_skorla(goruntuler)
        sc = np.array([r[0] for r in sonuclar])
        em = esik_metrikleri(y, sc, cift.esik)
        sonuc = {
            "ad": ad, "cekirdek": 2, "renk_kolu": renk_kolu,
            "tidl": cift.tidl_kullaniliyor,
            "auroc": round(float(auroc(y, sc)), 4), "ap": round(float(ortalama_kesinlik(y, sc)), 4),
            "f1": round(float(em["f1"]), 4), "precision": round(float(em["precision"]), 4),
            "recall": round(float(em["recall"]), 4), "fpr": round(float(em["yanlis_alarm_orani"]), 4),
            "fps_gercek": round(len(goruntuler) / gecen, 2),
            "toplam_sure_sn": round(gecen, 2),
            "cpu_yuzde": round(cpu.yuzde(), 1),
            "ram_tepe_mb": round(islem_bellegi_mb()["tepe_mb"] or 0.0, 1),
            "soc_c": round(en_yuksek_sicaklik() or 0.0, 1),
        }
        print(f"[{ad}] AUROC={sonuc['auroc']:.4f} F1={sonuc['f1']:.4f} | "
              f"{sonuc['fps_gercek']:.2f} FPS ({gecen:.2f} sn / {len(goruntuler)} kare, "
              f"CPU {sonuc['cpu_yuzde']}%)", flush=True)
        cift.kapat()
        del cift
        gc.collect()
        return sonuc
    except Exception as hata:  # noqa: BLE001
        print(f"[{ad}] HATA: {hata}", flush=True)
        return {"ad": ad, "hata": str(hata)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dizini", type=Path, default=TAKIM_DIZINI / "model")
    p.add_argument("--test-seti", type=Path, default=TAKIM_DIZINI / "test-seti")
    p.add_argument("--cikti-json", type=Path, default=TAKIM_DIZINI / "docs" / "v3_donanim_sonuc.json")
    a = p.parse_args()

    goruntuler, y = _test_yukle(a.test_seti)
    rapor = {"kart": kart_bilgisi(), "ornek_sayisi": len(goruntuler), "deneyler": []}

    rapor["deneyler"].append(_tek_cekirdek_olc(a.model_dizini, goruntuler, y, renk_kolu=False, ad="1xC7x_v1_yalniz_pdn"))
    rapor["deneyler"].append(_tek_cekirdek_olc(a.model_dizini, goruntuler, y, renk_kolu=True, ad="1xC7x_v3_pdn_ve_lab"))
    rapor["deneyler"].append(_cift_cekirdek_olc(a.model_dizini, goruntuler, y, renk_kolu=False, ad="2xC7x_v1_yalniz_pdn"))
    rapor["deneyler"].append(_cift_cekirdek_olc(a.model_dizini, goruntuler, y, renk_kolu=True, ad="2xC7x_v3_paralel_hat"))

    a.cikti_json.parent.mkdir(parents=True, exist_ok=True)
    a.cikti_json.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Kaydedildi: {a.cikti_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
