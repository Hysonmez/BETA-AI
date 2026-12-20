"""test-seti/ üzerinde modeli çalıştırır ve sonuc.json yazar (degerlendir.sh bu betiği çağırır).

Test seti sınıflandırma biçimindedir:
    test-seti/siniflar.txt            saglam, kusurlu (her satırda bir sınıf)
    test-seti/goruntuler/saglam/      kusursuz kumaş görüntüleri
    test-seti/goruntuler/kusurlu/     kusurlu kumaş görüntüleri

Birincil metrik görüntü düzeyi AUROC'tur. Ek metrikler (F1, precision, recall, aşama süreleri, CPU,
RAM, sıcaklık, TIDL kullanıldı mı) sonuc.json içindeki ek_metrikler alanına yazılır.

Kullanım:
    python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/sonuc.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auroc import auroc, en_iyi_f1, esik_metrikleri, ortalama_kesinlik  # noqa: E402
from model import MODEL_DIZINI, GemDenetim, goruntu_oku  # noqa: E402
from sistem import IslemCpuOlcer, en_yuksek_sicaklik, islem_bellegi_mb, kart_bilgisi  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def test_setini_oku(test_seti: Path, pozitif_sinif: str = "kusurlu") -> list[tuple[Path, int, str]]:
    """(dosya, etiket, sınıf) listesi; etiket 1 = pozitif (kusurlu)."""
    siniflar_yolu = test_seti / "siniflar.txt"
    if siniflar_yolu.is_file():
        siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines()
                    if s.strip() and not s.startswith("#")]
    else:
        siniflar = sorted(p.name for p in (test_seti / "goruntuler").iterdir() if p.is_dir())
    if pozitif_sinif not in siniflar:
        raise SystemExit(f"pozitif sınıf '{pozitif_sinif}' siniflar.txt'de yok: {siniflar}")
    ornekler = []
    for sinif in siniflar:
        klasor = test_seti / "goruntuler" / sinif
        for yol in sorted(klasor.glob("*")):
            if yol.suffix.lower() in UZANTILAR:
                ornekler.append((yol, int(sinif == pozitif_sinif), sinif))
    if not ornekler:
        raise SystemExit(f"{test_seti}/goruntuler altında görüntü bulunamadı")
    return ornekler


def yuzdelik(degerler, q: float) -> float:
    return float(np.percentile(np.asarray(degerler, dtype=np.float64), q))


def degerlendir(model: GemDenetim, ornekler: list, isinma: int = 10) -> dict:
    """Modeli tüm örneklerde çalıştırır; skorları, süreleri ve kaynak kullanımını döndürür."""
    ilk = goruntu_oku(ornekler[0][0])
    for _ in range(isinma):  # ilk çağrılar (bellek ayırma, önbellek) ölçüme katılmaz
        model.skorla(ilk)

    cpu = IslemCpuOlcer()
    sicaklik_bas = en_yuksek_sicaklik()
    skorlar, etiketler, sureler = [], [], {"onisleme": [], "model": [], "sonisleme": [], "toplam": []}
    duvar0 = time.perf_counter()
    for yol, etiket, _ in ornekler:
        rgb = goruntu_oku(yol)  # disk okuma ve JPEG çözme gecikmeye dahil edilmez (kamerada yok)
        skor, _, sure = model.skorla(rgb)
        skorlar.append(skor)
        etiketler.append(etiket)
        for ad, deger in sure.items():
            sureler[ad].append(deger)
    duvar = time.perf_counter() - duvar0
    return {
        "skorlar": skorlar, "etiketler": etiketler, "sureler": sureler, "duvar_sn": duvar,
        "cpu_yuzde": cpu.yuzde(), "bellek": islem_bellegi_mb(),
        "sicaklik_bas": sicaklik_bas, "sicaklik_son": en_yuksek_sicaklik(),
    }


def metrikleri_hesapla(model: GemDenetim, olcum: dict) -> dict:
    etiketler, skorlar, sureler = olcum["etiketler"], olcum["skorlar"], olcum["sureler"]
    esikte = esik_metrikleri(etiketler, skorlar, model.esik)
    f1_ust, _ = en_iyi_f1(etiketler, skorlar)
    ek = {
        "f1": esikte["f1"],
        "precision": esikte["precision"],
        "recall": esikte["recall"],
        "dogruluk": esikte["dogruluk"],
        "yanlis_alarm_orani": esikte["yanlis_alarm_orani"],
        "ortalama_kesinlik_ap": ortalama_kesinlik(etiketler, skorlar),
        "f1_en_iyi_esik_bilgi_amacli": f1_ust,
        "esik": model.esik,
        "tidl_kullanildi": int(model.tidl_kullaniliyor),
        "gecikme_model_ort_ms": float(np.mean(sureler["model"])),
        "gecikme_model_p95_ms": yuzdelik(sureler["model"], 95),
        "gecikme_onisleme_ort_ms": float(np.mean(sureler["onisleme"])),
        "gecikme_sonisleme_ort_ms": float(np.mean(sureler["sonisleme"])),
        "fps_yalniz_model": 1000.0 / float(np.mean(sureler["model"])),
        "soguk_baslangic_ms": model.soguk_baslangic_ms,
        "islem_cpu_yuzde": olcum["cpu_yuzde"],
    }
    bellek = olcum["bellek"]
    if bellek["tepe_mb"] is not None:
        ek["ram_tepe_mb"] = bellek["tepe_mb"]
        ek["ram_rss_mb"] = bellek["rss_mb"]
    if olcum["sicaklik_son"] is not None:
        ek["soc_sicaklik_c"] = olcum["sicaklik_son"]
    return {
        "metrik_adi": "AUROC (goruntu duzeyi)",
        "metrik_degeri": round(auroc(etiketler, skorlar), 4),
        "fps": round(1000.0 / float(np.mean(sureler["toplam"])), 2),
        "gecikme_ort_ms": round(float(np.mean(sureler["toplam"])), 3),
        "gecikme_p95_ms": round(yuzdelik(sureler["toplam"], 95), 3),
        "ornek_sayisi": len(skorlar),
        "ek_metrikler": {ad: round(float(deger), 4) for ad, deger in ek.items()},
    }


def main() -> int:
    ayristirici = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ayristirici.add_argument("--test-seti", type=Path, required=True)
    ayristirici.add_argument("--sonuc", type=Path, required=True, help="yazılacak sonuc.json")
    ayristirici.add_argument("--model-dizini", type=Path, default=MODEL_DIZINI)
    ayristirici.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    ayristirici.add_argument("--artifacts", type=Path, help="TIDL derleme çıktıları (varsayılan: normalizasyon.json)")
    ayristirici.add_argument("--pozitif-sinif", default="kusurlu")
    ayristirici.add_argument("--isinma", type=int, default=10)
    ayristirici.add_argument("--skor-csv", type=Path, help="görüntü başına skorların yazılacağı CSV")
    a = ayristirici.parse_args()

    ornekler = test_setini_oku(a.test_seti, a.pozitif_sinif)
    model = GemDenetim(a.model_dizini, mod=a.mod, artifacts=a.artifacts)
    print(f"Sağlayıcı: {model.saglayici} | örnek: {len(ornekler)} | soğuk başlangıç: {model.soguk_baslangic_ms:.0f} ms",
          flush=True)

    olcum = degerlendir(model, ornekler, a.isinma)
    sonuc = metrikleri_hesapla(model, olcum)
    model.kapat()

    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if a.skor_csv:
        with open(a.skor_csv, "w", newline="", encoding="utf-8") as dosya:
            yazici = csv.writer(dosya)
            yazici.writerow(["dosya", "sinif", "etiket", "skor", "karar_kusurlu"])
            for (yol, etiket, sinif), skor in zip(ornekler, olcum["skorlar"]):
                yazici.writerow([yol.name, sinif, etiket, f"{skor:.6f}", int(model.karar(skor))])
        (a.skor_csv.parent / "kart_bilgisi.json").write_text(
            json.dumps(kart_bilgisi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ek = sonuc["ek_metrikler"]
    print(f"{sonuc['metrik_adi']} = {sonuc['metrik_degeri']:.4f} | F1 = {ek['f1']:.3f} | "
          f"FPS = {sonuc['fps']:.1f} | gecikme ort/p95 = {sonuc['gecikme_ort_ms']:.2f}/{sonuc['gecikme_p95_ms']:.2f} ms | "
          f"TIDL = {'evet' if model.tidl_kullaniliyor else 'HAYIR'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
