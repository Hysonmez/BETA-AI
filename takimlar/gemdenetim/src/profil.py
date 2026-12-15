"""Kart performans profili: aynı test setinde farklı yapılandırmaları (TIDL INT8, TIDL karma 16-bit,
yalnız CPU) karşılaştırır ve docs/profil.json + docs/profil.md yazar.

Her yapılandırma için ölçülenler:
  - doğruluk: AUROC, F1 (eşikte)
  - gecikme: ön işleme / model / son işleme / uçtan uca (ort, p50, p95, p99, en kötü)
  - FPS (yalnız model ve uçtan uca), soğuk başlangıç (oturum açma + TIDL başlatma)
  - işlem CPU %, sistem çekirdek başına CPU %, RAM (RSS ve tepe), SoC sıcaklığı (önce/sonra)
  - isteğe bağlı: hızlandırıcı (C7x/MMA) yükü için harici bir ölçüm komutunun çıktısı

Ölçüm, değerlendirmeyi (degerlendir.sh) yavaşlatmamak için ayrı bir betiktir. Kart ortak kullanıldığı
için ölçümden önce kartın boşta olduğunu (top) kontrol edin; her yapılandırma --tekrar kez ölçülür.

Örnek (kartta, root):
    source /opt/t3-edgeai-env
    python3 src/profil.py --test-seti test-seti \\
        --yapilandirma int8=tidl:model/artifacts/int8 karma16=tidl:model/artifacts/karma16 cpu=cpu \\
        --tekrar 3 --kare 300
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auroc import auroc, esik_metrikleri  # noqa: E402
from degerlendir import test_setini_oku  # noqa: E402
from model import MODEL_DIZINI, GemDenetim, goruntu_oku  # noqa: E402
from sistem import (IslemCpuOlcer, SistemCpuOlcer, islem_bellegi_mb, kart_bilgisi,  # noqa: E402
                    sicakliklar, sistem_bellegi_mb)

TAKIM_DIZINI = Path(__file__).resolve().parent.parent


def dagilim(degerler) -> dict:
    d = np.asarray(degerler, dtype=np.float64)
    return {"ort": float(d.mean()), "p50": float(np.percentile(d, 50)), "p95": float(np.percentile(d, 95)),
            "p99": float(np.percentile(d, 99)), "en_kotu": float(d.max()), "std": float(d.std())}


def klasor_boyutu_mb(yol: Path) -> float | None:
    if not yol.exists():
        return None
    if yol.is_file():
        return yol.stat().st_size / 2**20
    return sum(p.stat().st_size for p in yol.rglob("*") if p.is_file()) / 2**20


def bir_olcum(model: GemDenetim, goruntuler: list, etiketler: list, kare: int, isinma: int) -> dict:
    kare = max(kare, len(goruntuler))  # doğruluk her zaman test setinin tamamıyla ölçülür
    for i in range(isinma):
        model.skorla(goruntuler[i % len(goruntuler)])
    sistem_cpu = SistemCpuOlcer()
    islem_cpu = IslemCpuOlcer()
    sicaklik_once = sicakliklar()
    sureler = {"onisleme": [], "model": [], "sonisleme": [], "toplam": []}
    skorlar = []
    duvar0 = time.perf_counter()
    for i in range(kare):
        skor, _, sure = model.skorla(goruntuler[i % len(goruntuler)])
        if i < len(goruntuler):
            skorlar.append(skor)
        for ad, deger in sure.items():
            sureler[ad].append(deger)
    duvar = time.perf_counter() - duvar0
    n = min(len(skorlar), len(etiketler))
    sonuc = {
        "kare": kare,
        "gecikme_ms": {ad: dagilim(d) for ad, d in sureler.items()},
        "fps_uctan_uca": kare / duvar,
        "fps_yalniz_model": 1000.0 / float(np.mean(sureler["model"])),
        "islem_cpu_yuzde": islem_cpu.yuzde(),
        "sistem_cpu_yuzde": sistem_cpu.olc(),
        "bellek": islem_bellegi_mb(),
        "sicaklik_once_c": sicaklik_once,
        "sicaklik_sonra_c": sicakliklar(),
    }
    if n and 0 < sum(etiketler[:n]) < n:
        sonuc["auroc"] = auroc(etiketler[:n], skorlar[:n])
        sonuc["f1"] = esik_metrikleri(etiketler[:n], skorlar[:n], model.esik)["f1"]
    return sonuc


def ortalama_al(olcumler: list[dict]) -> dict:
    """Tekrarların özetini çıkarır (ana sayılar için ortalama ve en küçük–en büyük)."""
    def topla(fn):
        degerler = [fn(o) for o in olcumler]
        return {"ort": float(np.mean(degerler)), "min": float(np.min(degerler)), "max": float(np.max(degerler))}
    ozet = {
        "gecikme_model_ort_ms": topla(lambda o: o["gecikme_ms"]["model"]["ort"]),
        "gecikme_model_p95_ms": topla(lambda o: o["gecikme_ms"]["model"]["p95"]),
        "gecikme_toplam_ort_ms": topla(lambda o: o["gecikme_ms"]["toplam"]["ort"]),
        "gecikme_toplam_p99_ms": topla(lambda o: o["gecikme_ms"]["toplam"]["p99"]),
        "gecikme_onisleme_ort_ms": topla(lambda o: o["gecikme_ms"]["onisleme"]["ort"]),
        "gecikme_sonisleme_ort_ms": topla(lambda o: o["gecikme_ms"]["sonisleme"]["ort"]),
        "fps_uctan_uca": topla(lambda o: o["fps_uctan_uca"]),
        "fps_yalniz_model": topla(lambda o: o["fps_yalniz_model"]),
        "islem_cpu_yuzde": topla(lambda o: o["islem_cpu_yuzde"]),
    }
    if all(o["bellek"]["tepe_mb"] is not None for o in olcumler):
        ozet["ram_tepe_mb"] = topla(lambda o: o["bellek"]["tepe_mb"])
    if all("auroc" in o for o in olcumler):
        ozet["auroc"] = topla(lambda o: o["auroc"])
        ozet["f1"] = topla(lambda o: o["f1"])
    return ozet


def markdown_tablosu(sonuclar: dict) -> str:
    ad_listesi = list(sonuclar["yapilandirmalar"])
    satirlar = ["| Ölçüm | " + " | ".join(ad_listesi) + " |", "|---|" + "---|" * len(ad_listesi)]

    def satir(baslik, anahtar, bicim="{:.2f}"):
        hucreler = []
        for ad in ad_listesi:
            ozet = sonuclar["yapilandirmalar"][ad].get("ozet", {})
            hucreler.append(bicim.format(ozet[anahtar]["ort"]) if anahtar in ozet else "–")
        satirlar.append(f"| {baslik} | " + " | ".join(hucreler) + " |")

    def ham_satir(baslik, fn):
        satirlar.append(f"| {baslik} | " + " | ".join(fn(sonuclar["yapilandirmalar"][ad]) for ad in ad_listesi) + " |")

    ham_satir("Sağlayıcı", lambda y: y.get("saglayici", "–"))
    satir("AUROC", "auroc", "{:.4f}")
    satir("F1 (eşikte)", "f1", "{:.3f}")
    satir("Model gecikmesi ort (ms)", "gecikme_model_ort_ms")
    satir("Model gecikmesi p95 (ms)", "gecikme_model_p95_ms")
    satir("Ön işleme ort (ms)", "gecikme_onisleme_ort_ms")
    satir("Son işleme ort (ms)", "gecikme_sonisleme_ort_ms")
    satir("Uçtan uca ort (ms)", "gecikme_toplam_ort_ms")
    satir("Uçtan uca p99 (ms)", "gecikme_toplam_p99_ms")
    satir("FPS (yalnız model)", "fps_yalniz_model", "{:.1f}")
    satir("FPS (uçtan uca)", "fps_uctan_uca", "{:.1f}")
    satir("İşlem CPU % (100 = 1 çekirdek)", "islem_cpu_yuzde", "{:.0f}")
    satir("RAM tepe (MB)", "ram_tepe_mb", "{:.0f}")
    ham_satir("Soğuk başlangıç (ms)", lambda y: f"{y['soguk_baslangic_ms']:.0f}" if "soguk_baslangic_ms" in y else "–")
    return "\n".join(satirlar) + "\n"


def main() -> int:
    ayristirici = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ayristirici.add_argument("--test-seti", type=Path, default=TAKIM_DIZINI / "test-seti")
    ayristirici.add_argument("--model-dizini", type=Path, default=MODEL_DIZINI)
    ayristirici.add_argument("--yapilandirma", nargs="+", default=["tidl=tidl", "cpu=cpu"],
                             help="ad=mod[:artifacts_klasoru], ör. int8=tidl:model/artifacts/int8 cpu=cpu")
    ayristirici.add_argument("--kare", type=int, default=300, help="yapılandırma başına ölçülen kare")
    ayristirici.add_argument("--isinma", type=int, default=20)
    ayristirici.add_argument("--tekrar", type=int, default=3)
    ayristirici.add_argument("--hizlandirici-komutu",
                             help="ölçüm sırasında arka planda çalıştırılacak yük izleme komutu "
                                  "(ör. TI perf_stats); çıktısı profil.json'a eklenir")
    ayristirici.add_argument("--cikti", type=Path, default=TAKIM_DIZINI / "docs" / "profil.json")
    a = ayristirici.parse_args()

    ornekler = test_setini_oku(a.test_seti)
    goruntuler = [goruntu_oku(yol) for yol, _, _ in ornekler]
    etiketler = [etiket for _, etiket, _ in ornekler]
    onnx_bilgi = json.loads((a.model_dizini / "normalizasyon.json").read_text(encoding="utf-8"))
    model_bilgisi_yolu = a.model_dizini / "model_bilgisi.json"

    sonuclar = {
        "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kart": kart_bilgisi(),
        "sistem_bellegi": sistem_bellegi_mb(),
        "test_seti_ornek": len(ornekler),
        "model": {
            "onnx_mb": klasor_boyutu_mb(a.model_dizini / onnx_bilgi.get("onnx", "gemdenetim_s.onnx")),
            "artifacts_mb": klasor_boyutu_mb(a.model_dizini / "artifacts"),
            **(json.loads(model_bilgisi_yolu.read_text(encoding="utf-8")) if model_bilgisi_yolu.is_file() else {}),
        },
        "yapilandirmalar": {},
    }

    for tanim in a.yapilandirma:
        ad, _, govde = tanim.partition("=")
        mod, _, artifacts = (govde or ad).partition(":")
        artifacts_yolu = (TAKIM_DIZINI / artifacts) if artifacts and not Path(artifacts).is_absolute() else (
            Path(artifacts) if artifacts else None)
        print(f"\n=== {ad}: mod={mod} artifacts={artifacts_yolu or '-'}", flush=True)
        kayit: dict = {"mod": mod, "artifacts": str(artifacts_yolu) if artifacts_yolu else None, "olcumler": []}
        izleyici = None
        if a.hizlandirici_komutu:
            izleyici = subprocess.Popen(shlex.split(a.hizlandirici_komutu), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True)
        try:
            for tekrar in range(a.tekrar):
                model = GemDenetim(a.model_dizini, mod=mod, artifacts=artifacts_yolu, ayrinti=(tekrar == 0))
                kayit.update(saglayici=model.saglayici, tidl=model.tidl_kullaniliyor, uyari=model.uyari)
                kayit.setdefault("soguk_baslangic_listesi_ms", []).append(model.soguk_baslangic_ms)
                olcum = bir_olcum(model, goruntuler, etiketler, a.kare, a.isinma)
                kayit["olcumler"].append(olcum)
                print(f"  tekrar {tekrar + 1}: model {olcum['gecikme_ms']['model']['ort']:.2f} ms | "
                      f"uçtan uca {olcum['fps_uctan_uca']:.1f} FPS | CPU {olcum['islem_cpu_yuzde']:.0f} % | "
                      f"AUROC {olcum.get('auroc', float('nan')):.4f}", flush=True)
                del model
        finally:
            if izleyici is not None:
                izleyici.terminate()
                try:
                    kayit["hizlandirici_izleme_ciktisi"] = izleyici.communicate(timeout=5)[0][-20000:]
                except subprocess.TimeoutExpired:
                    izleyici.kill()
        kayit["soguk_baslangic_ms"] = float(np.mean(kayit["soguk_baslangic_listesi_ms"]))
        kayit["ozet"] = ortalama_al(kayit["olcumler"])
        sonuclar["yapilandirmalar"][ad] = kayit

    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    a.cikti.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tablo = markdown_tablosu(sonuclar)
    a.cikti.with_suffix(".md").write_text(
        f"# Kart performans profili ({sonuclar['tarih']})\n\nKart: {sonuclar['kart'].get('kart')} · "
        f"{sonuclar['kart'].get('isletim_sistemi')} · onnxruntime {sonuclar['kart'].get('onnxruntime')}\n\n"
        f"{tablo}", encoding="utf-8")
    print("\n" + tablo)
    print(f"Yazıldı: {a.cikti} ve {a.cikti.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
