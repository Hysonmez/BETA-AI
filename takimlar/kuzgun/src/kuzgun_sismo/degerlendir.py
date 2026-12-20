"""test-seti/ üzerinde değerlendirme: P/S seçimi metrikleri, gecikme, STA/LTA ve CPU karşılaştırması.

Kullanım (takım klasöründen):
    PYTHONPATH=src python3 -m kuzgun_sismo.degerlendir --test-seti test-seti --cikti cikti

Çıktılar: <cikti>/sonuc.json (olcum/README.md biçimi) ve <cikti>/tahminler.csv (örnek başına seçimler).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import ayarlar, karar, metrik, onislem, sta_lta
from .calistirici import Calistirici, altgraf_sayisi
from .surekli import kayit_tara
from .veri import test_setini_oku

ISINMA = 5


def _yuzdelik(degerler: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(degerler), q)) if degerler else 0.0


def modeli_calistir(calistirici: Calistirici, ornekler, girdiler):
    """Her örnek için (olasılık, model_ms, uctan_uca_ms, ti_ölçümü) döndürür."""
    for _ in range(ISINMA):
        calistirici.calistir(girdiler[0])
    sonuclar = []
    for ornek, _ in zip(ornekler, girdiler):
        bas = time.perf_counter()
        x = onislem.model_girdisi(ornek.ivme_mg)
        logit, model_ms = calistirici.zamanla(x)
        olasilik = onislem.softmax_siniflar(logit)
        secimler = karar.pencere_kararlari(olasilik)
        uctan_uca_ms = (time.perf_counter() - bas) * 1000.0
        sonuclar.append((olasilik, secimler, model_ms, uctan_uca_ms, calistirici.ti_olcumu()))
    return sonuclar


def c7x_durumu(ana, artifacts) -> list[str]:
    """Hızlandırıcının kullanılıp kullanılmadığını, günlükte gözden kaçmayacak biçimde anlatan satırlar."""
    if ana.tidl_aktif:
        return [f"[kuzgun] C7x/MMA KULLANILDI: evet ({altgraf_sayisi(artifacts)} TIDL alt grafı, "
                f"sonuc.json ek_metrikler.tidl_aktif = 1)"]
    neden = ana.tidl_hatasi or "TIDLExecutionProvider bu ortamda yok (root ve `source /opt/t3-edgeai-env` gerekli)"
    return [
        "!" * 78,
        "!! UYARI: C7x/MMA HIZLANDIRICISI KULLANILAMADI. MODEL A53 CPU'DA ÇALIŞTI.",
        "!! Gecikme ve FPS CPU değerleridir. sonuc.json ek_metrikler.tidl_aktif = 0.",
        f"!! Neden: {neden[:200]}",
        "!! Doğru sonuçlar (aynı model, aynı test seti) README'deki 'Jüri için' kutusunda.",
        "!" * 78,
    ]


def _say(sayac: metrik.FazSayaci, gercek, tahmin) -> tuple[bool, tuple[int, int, int]]:
    """Pencereyi sayaca ekler; eşleşmeyi ve bu pencerenin (dp, yp, yn) katkısını döndürür (bootstrap için)."""
    once = (sayac.dp, sayac.yp, sayac.yn)
    eslesti = sayac.ekle(gercek, tahmin)
    return eslesti, (sayac.dp - once[0], sayac.yp - once[1], sayac.yn - once[2])


def faz_metrikleri(ornekler, sonuclar):
    p, s = metrik.FazSayaci(), metrik.FazSayaci()
    p_eslesme, pga, gurultu_alarm, gurultu_sayisi = [], [], 0, 0
    p_pencere, s_pencere, uyari = [], [], []
    for ornek, (_, (p_sec, s_sec), *_rest) in zip(ornekler, sonuclar):
        p_es, p_say = _say(p, ornek.p_sn, p_sec.zaman_sn if p_sec else None)
        _, s_say = _say(s, ornek.s_sn, s_sec.zaman_sn if s_sec else None)
        p_pencere.append(p_say)
        s_pencere.append(s_say)
        if ornek.deprem and ornek.p_sn is not None:
            p_eslesme.append(p_es)
            pga.append(ornek.pga_mg)
            # Uyarı süresi: doğru seçilen P'den gerçek S varışına kalan süre (pencere düzeyinde, üst sınır;
            # canlı akışta buna P'den sonraki tespit gecikmesi eklenir)
            if p_es and ornek.s_sn is not None:
                uyari.append(ornek.s_sn - p_sec.zaman_sn)
        if not ornek.deprem:
            gurultu_sayisi += 1
            gurultu_alarm += int(p_sec is not None)
    return p, s, p_eslesme, pga, gurultu_alarm, gurultu_sayisi, p_pencere, s_pencere, uyari


def sayilari_dogrula(sozluk: dict) -> dict:
    """ek_metrikler'deki her değer sonlu bir sayı olmalı. Bunlar isteğe bağlı olduğundan sonlu olmayan bir değer
    bütün değerlendirmeyi düşürmez: uyarıyla atlanır (ana metrik ve gecikme bundan etkilenmez)."""
    temiz = {}
    for ad, deger in sozluk.items():
        if isinstance(deger, bool) or not isinstance(deger, (int, float)) or not math.isfinite(deger):
            print(f"[kuzgun] UYARI: sayı olmayan ek metrik atlandı: {ad}={deger!r}", file=sys.stderr)
            continue
        temiz[ad] = round(float(deger), 6)
    return temiz


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seti", default="test-seti")
    ap.add_argument("--model", default=ayarlar.MODEL_YOLU)
    ap.add_argument("--artifacts", default=ayarlar.ARTIFACT_DIZINI)
    ap.add_argument("--cikti", default="cikti")
    ap.add_argument("--saglayici", choices=("otomatik", "tidl", "cpu"), default="otomatik")
    ap.add_argument("--cpu-karsilastirma", action="store_true",
                    help="aynı test setini yalnız CPU ile de çalıştırıp hız/doğruluk farkını raporla")
    args = ap.parse_args(argv)

    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    ornekler = test_setini_oku(args.test_seti)
    girdiler = [onislem.model_girdisi(o.ivme_mg) for o in ornekler]
    print(f"[kuzgun] {len(ornekler)} örnek okundu "
          f"({sum(o.deprem for o in ornekler)} deprem, {sum(not o.deprem for o in ornekler)} gürültü)")

    ana = Calistirici(args.model, args.artifacts, saglayici=args.saglayici)
    print(f"[kuzgun] sağlayıcı: {ana.saglayici}  etkin: {ana.etkin_saglayicilar}  "
          f"TIDL alt graf: {altgraf_sayisi(args.artifacts) if ana.tidl_aktif else 0}")
    for satir in c7x_durumu(ana, args.artifacts):
        print(satir, file=sys.stderr if not ana.tidl_aktif else sys.stdout, flush=True)

    sonuclar = modeli_calistir(ana, ornekler, girdiler)
    p, s, p_eslesme, pga, gurultu_alarm, gurultu_sayisi, p_pencere, s_pencere, uyari = \
        faz_metrikleri(ornekler, sonuclar)
    model_ms = [r[2] for r in sonuclar]
    uctan_ms = [r[3] for r in sonuclar]
    c7x_ms = [r[4]["c7x_islem_ms"] for r in sonuclar if r[4].get("c7x_islem_ms")]

    # Temel yöntem: STA/LTA (CPU, sinyal işleme)
    sl = metrik.FazSayaci()
    sl_pencere = [_say(sl, ornek.p_sn, sta_lta.p_secimi(ornek.ivme_mg))[1] for ornek in ornekler]

    ek = {
        "p_kesinlik": p.kesinlik,
        "p_duyarlilik": p.duyarlilik,
        "p_mutlak_hata_ort_s": p.ortalama_hata_sn,
        "s_f1": s.f1,
        "s_kesinlik": s.kesinlik,
        "s_duyarlilik": s.duyarlilik,
        "s_mutlak_hata_ort_s": s.ortalama_hata_sn,
        "yanlis_alarm_saat": metrik.yanlis_alarm_saatlik(gurultu_alarm, gurultu_sayisi),
        "gurultu_penceresi_alarm_orani": gurultu_alarm / gurultu_sayisi if gurultu_sayisi else 0.0,
        "sta_lta_p_f1": sl.f1,
        "sta_lta_p_kesinlik": sl.kesinlik,
        "sta_lta_p_duyarlilik": sl.duyarlilik,
        "uctan_uca_gecikme_ort_ms": float(np.mean(uctan_ms)),
        "uctan_uca_gecikme_p95_ms": _yuzdelik(uctan_ms, 95),
        "tidl_aktif": int(ana.tidl_aktif),
        "c7x_altgraf_sayisi": altgraf_sayisi(args.artifacts) if ana.tidl_aktif else 0,
        **metrik.pga_duyarliliklari(pga, p_eslesme),
        **metrik.mmi_duyarliliklari(pga, p_eslesme),
    }
    if uyari:
        ek.update({
            "uyari_suresi_medyan_s": float(np.median(uyari)),
            "uyari_suresi_p10_s": _yuzdelik(uyari, 10),
            "uyari_suresi_p90_s": _yuzdelik(uyari, 90),
            "uyari_suresi_ornek": len(uyari),
        })
    # %95 güven aralıkları: pencereler yeniden örneklenir; STA/LTA farkı aynı örneklemlerde (eşli) hesaplanır
    ga_p = metrik.bootstrap_f1(p_pencere, sl_pencere)
    ga_s = metrik.bootstrap_f1(s_pencere)
    ek.update({
        "p_f1_ga95_alt": ga_p["alt"], "p_f1_ga95_ust": ga_p["ust"],
        "p_f1_sta_lta_farki_ga95_alt": ga_p["fark_alt"], "p_f1_sta_lta_farki_ga95_ust": ga_p["fark_ust"],
        "s_f1_ga95_alt": ga_s["alt"], "s_f1_ga95_ust": ga_s["ust"],
    })
    if c7x_ms:
        ek["c7x_islem_ort_ms"] = float(np.mean(c7x_ms))

    # Sürekli kart kaydı (test-seti/surekli/*.npz): canlı demonun mantığıyla saatlik yanlış alarm
    surekli = sorted((Path(args.test_seti) / "surekli").glob("*.npz"))
    if surekli:
        taramalar = [kayit_tara(str(yol), ana, 0.5, ayarlar.P_ESIK, ayarlar.S_ESIK) for yol in surekli]
        dakika = sum(r["taranan_dk"] for r in taramalar)
        olay = sum(r["olay"] for r in taramalar)
        ek["surekli_kayit_dk"] = dakika
        ek["surekli_yanlis_alarm_sayisi"] = olay
        ek["surekli_yanlis_alarm_saat"] = olay / (dakika / 60) if dakika else 0.0
        print(f"[kuzgun] sürekli kayıt: {dakika:.1f} dk, {olay} yanlış alarm "
              f"(saatte {ek['surekli_yanlis_alarm_saat']:.2f})", file=sys.stderr)

    if args.cpu_karsilastirma and ana.tidl_aktif:
        cpu = Calistirici(args.model, saglayici="cpu")
        cpu_sonuclar = modeli_calistir(cpu, ornekler, girdiler)
        cp, cs, *_ = faz_metrikleri(ornekler, cpu_sonuclar)
        cpu_ms = [r[2] for r in cpu_sonuclar]
        fark = [float(np.abs(a[0] - b[0]).max()) for a, b in zip(sonuclar, cpu_sonuclar)]
        ek.update({
            "cpu_gecikme_ort_ms": float(np.mean(cpu_ms)),
            "cpu_gecikme_p95_ms": _yuzdelik(cpu_ms, 95),
            "cpu_p_f1": cp.f1,
            "cpu_s_f1": cs.f1,
            "hizlanma_kat": float(np.mean(cpu_ms) / np.mean(model_ms)),
            "tidl_cpu_olasilik_farki_maks": float(np.max(fark)),
        })

    # Ölçüm aracı konsolda yalnız metrik_adi ve değerini basar: CPU'ya düşüş orada da görünsün
    metrik_adi = f"P dalgasi F1 (+-{ayarlar.TOLERANS_SN:g} s)"
    if not ana.tidl_aktif:
        metrik_adi += " [CPU: TIDL/C7x kullanilamadi, README 'Juri icin']"
    sonuc = {
        "metrik_adi": metrik_adi,
        "metrik_degeri": round(float(p.f1), 6),
        "fps": round(1000.0 / float(np.mean(uctan_ms)), 3),
        "gecikme_ort_ms": round(float(np.mean(model_ms)), 4),
        "gecikme_p95_ms": round(_yuzdelik(model_ms, 95), 4),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": sayilari_dogrula(ek),
    }
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(cikti / "tahminler.csv", "w", encoding="utf-8", newline="") as dosya:
        yaz = csv.writer(dosya)
        yaz.writerow(["dosya_adi", "p_gercek_sn", "p_tahmin_sn", "p_olasilik", "s_gercek_sn", "s_tahmin_sn",
                      "s_olasilik", "model_ms"])
        for ornek, (_, (p_sec, s_sec), m_ms, *_r) in zip(ornekler, sonuclar):
            yaz.writerow([ornek.ad, ornek.p_sn if ornek.p_sn is not None else -1,
                          round(p_sec.zaman_sn, 3) if p_sec else -1, round(p_sec.olasilik, 4) if p_sec else 0,
                          ornek.s_sn if ornek.s_sn is not None else -1,
                          round(s_sec.zaman_sn, 3) if s_sec else -1, round(s_sec.olasilik, 4) if s_sec else 0,
                          round(m_ms, 3)])

    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    # Günlüğün sonunda da: uzun çıktıda başta yazılan uyarı kaybolmasın
    for satir in c7x_durumu(ana, args.artifacts):
        print(satir, file=sys.stderr if not ana.tidl_aktif else sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
