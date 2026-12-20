"""O1: salt okunur HDC2010 ön kontrolü, sabit on pencere veya kayıp izleme."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import tempfile
import time

from src.akis import EGITIM, KayipIzleyici, trend30, uyarilari_acikla
from src.izleme import MODEL, paket_oku, sabitle
from src.kaynak import Hdc2010, SAPMA_SINIRI, SaatHatasi
from src.puanla import p95

TSI = timezone(timedelta(hours=3))
PENCERE = 10


def tarih(sn):
    return datetime.fromtimestamp(sn, TSI).isoformat(timespec="seconds")


def dagilim(degerler):
    if not degerler:
        return None
    return dict(n=len(degerler), min=min(degerler), ort=fmean(degerler),
                p95=p95(degerler), maks=max(degerler))


def sensor_ozeti(k, gecerli, basla):
    # İki başarılı okuma arasındaki gerçek süreye aradaki kayıp saniyeler de girer.
    anlar = [an for an, o in gecerli]
    return {
        "sure_sn": time.monotonic() - basla,
        "gecerli_okuma": len(gecerli),
        "aralik_sn": dagilim([b-a for a, b in zip(anlar, anlar[1:])]),
        "maks_sapma_ms": k.en_buyuk_sapma * 1000,
        "sicaklik_C": dagilim([o.temp for _, o in gecerli]),
        "nem_RH": dagilim([o.rh for _, o in gecerli]),
        "farkli_cift": len({(o.temp, o.rh) for _, o in gecerli}),
    }


def kontrol(k, paket):
    basla = time.monotonic()
    okunan = []
    for _ in range(10):
        o = k.oku()
        okunan.append((k.son_an, o))
        print(f"{tarih(o.saniye)}  {o.temp:.3f} °C  {o.rh:.3f} %RH  "
              f"sapma {k.son_sapma*1000:.1f} ms", flush=True)
    for ad, i, v in (("sıcaklık", 0, o.temp), ("nem", 10, o.rh)):
        alt, ust = paket["min"][i], paket["max"][i]
        if not alt <= v <= ust:
            print(f"UYARI: Son {ad} eğitim aralığı dışında ({alt:.3f}–{ust:.3f}).")
    if any(not (0 < v.temp < 60 and 20 < v.rh < 80) for _, v in okunan):
        print("UYARI: HDC2010 tipik RH doğruluk bölgesi sınırında/dışında okuma var.")
    print("10/10 geçerli okuma. Görünen TSİ'yi kontrol edin; harici saat doğrulanmadı.")
    return sensor_ozeti(k, okunan, basla)


def karsilastir(sabit, trend, gelecek):
    hatalar = dict(zip(("model", "son"), sabit.karsilastir(gelecek[-1])))
    hatalar["trend30"] = abs(trend - gelecek[-1].rh)
    icinde = [alt <= o.rh <= ust
              for (alt, ust), o in zip(sabit.araliklar, gelecek, strict=True)]
    return {"gercek30": gelecek[-1].rh, "mutlak_hata": hatalar,
            "kapsama30": icinde[-1], "nokta_kapsama": fmean(icinde),
            "egri_kapsama": all(icinde)}


def prova(k, paket, yaz):
    """Zaman ızgarası sabittir. Hatalı pencereler kaydedilir, yerine yenisi alınmaz."""
    basla = time.monotonic()
    gecerli, sonuclar, sureler = [], [], []
    uyarilar = Counter()
    for no in range(1, PENCERE + 1):
        ilk = k.saniye
        blok, hatalar = [], []
        s = trend = None
        for i in range(90):
            sn, hedef = ilk + i, k.hedef
            try:
                o = k.oku()
                if o.saniye != sn:
                    raise ValueError("Okuma hedef saniyeyle uyuşmuyor.")
            except (OSError, ValueError) as hata:
                o = None
                hatalar.append({"i": i, "neden": str(hata)})
            else:
                gecerli.append((k.son_an, o))
            blok.append(o)
            yaz("okuma", no=no, i=i, saniye=sn, hedef_mono=hedef, bitis_mono=k.son_an,
                sistem_sn=k.son_saat, sapma_sn=k.son_sapma,
                temp=o.temp if o else None, rh=o.rh if o else None,
                hata=None if o else hatalar[-1]["neden"])
            if i != 59:
                continue

            # Tahmin kaydı diske çıktıktan sonra ilk +1 okumasına geçilir.
            if hatalar:
                yaz("tahmin_yok", no=no, neden="60 ardışık gerçek ölçüm yok")
                continue
            g = tuple(blok)
            baslangic_ns = time.perf_counter_ns()
            s = sabitle(g, paket)
            ms = (time.perf_counter_ns() - baslangic_ns) / 1e6
            sureler.append(ms)
            trend = trend30(g)
            an = time.monotonic()
            if an >= k.hedef:
                hatalar.append({"i": i, "neden": "Tahmin +1 hedefinden önce tamamlanamadı."})
            uyarilar.update(s.uyarilar)
            mesajlar = list(uyarilari_acikla(g, s, paket, canli=True))
            yaz("sabit", no=no, t=s.t, hedef30=s.t+30, sabitleme_mono=an,
                sonraki_hedef_mono=k.hedef, model30=s.rh30, son=s.son, trend30=trend,
                egri=s.egri, araliklar=s.araliklar, gecikme_ms=ms, uyarilar=mesajlar)
            print(f"{no}/{PENCERE}  {tarih(s.t)}  +30 sabit: model {s.rh30:.4f}  "
                  f"son {s.son:.4f}  trend {trend:.4f}", flush=True)
            for mesaj in mesajlar:
                print("UYARI:", mesaj, flush=True)

        if hatalar:
            yaz("gecersiz", no=no, hatalar=hatalar)
            print(f"{no}/{PENCERE} GEÇERSİZ: {len(hatalar)} hata; {hatalar[0]['neden']}", flush=True)
        else:
            sonuc = karsilastir(s, trend, blok[60:])
            sonuclar.append(sonuc)
            yaz("gecerli", no=no, **sonuc)
            print(f"{no}/{PENCERE} GEÇERLİ: +30 ölçüm {sonuc['gercek30']:.4f} %RH", flush=True)

    n = len(sonuclar)
    ozet = dict(sensor_ozeti(k, gecerli, basla), planlanan=PENCERE, gecerli=n, gecersiz=PENCERE-n,
                gecersiz_okuma=90*PENCERE-len(gecerli), uyarilar=dict(uyarilar),
                egitim_disi_pencere=uyarilar[EGITIM], gecikme_ms=dagilim(sureler),
                hata_RH_puani=None, kapsama_yuzde=None)
    if n:
        ozet["hata_RH_puani"] = {}
        for ad in ("model", "son", "trend30"):
            d = [r["mutlak_hata"][ad] for r in sonuclar]
            ozet["hata_RH_puani"][ad] = {"mae": fmean(d), "p95": p95(d)}
        ozet["kapsama_yuzde"] = {ad: 100 * fmean(r[ad] for r in sonuclar)
                                 for ad in ("kapsama30", "nokta_kapsama", "egri_kapsama")}
    return ozet


def izle(k, paket):
    izleyici = KayipIzleyici(paket)
    while True:
        sn = k.saniye
        try:
            o = k.oku()
        except (SaatHatasi, PermissionError):
            raise
        except OSError as hata:
            if k.son_sapma > SAPMA_SINIRI:
                raise SaatHatasi("Kayıp saniyesinin saati doğrulanamadı.") from hata
            o = None
            print(f"{tarih(sn)}  OKUMA YOK: {hata}", flush=True)
        durum, rh = izleyici.adim(sn, o)
        deger = "" if rh is None else f"{rh:.4f} %RH"
        ayrinti = f"geçmiş {len(izleyici.gecmis)}/60"
        if izleyici.sabit:
            s = izleyici.sabit
            ayrinti = f"+{sn-s.t} s  " + " / ".join(s.uyarilar)
            if EGITIM in s.uyarilar:
                ayrinti += " • Bu koşullarda güvenilirlik doğrulanmadı."
        print(tarih(sn), durum, deger, ayrinti, flush=True)


def prova_dizini():
    kok = Path(__file__).resolve().parents[2]
    gecici = Path(tempfile.gettempdir()).resolve()
    if gecici.is_relative_to(kok):
        raise ValueError("Geçici dizin depo içinde; prova başlatılmadı.")
    return Path(tempfile.mkdtemp(prefix="team1010-", dir=gecici))


def goster(s):
    print(f"Süre {s['sure_sn']:.2f} s • geçerli okuma {s['gecerli_okuma']} • "
          f"en büyük sapma {s['maks_sapma_ms']:.1f} ms")
    for ad, birim in (("aralik_sn", "s aralık"), ("sicaklik_C", "°C"), ("nem_RH", "%RH")):
        d = s[ad]
        if d:
            print(f"{d['min']:.4f}–{d['maks']:.4f} {birim} (ortalama {d['ort']:.4f})")
    if s["farkli_cift"] == 1:
        print("UYARI: Değerler sabit kaldı; sensörün güncellendiği doğrulanamadı.")
    if "gecerli" not in s:
        return
    print(f"Ön prova: {s['gecerli']} geçerli, {s['gecersiz']} geçersiz pencere, "
          f"{s['gecersiz_okuma']} geçersiz okuma.")
    print(f"Eğitim aralığı uyarısı: {s['egitim_disi_pencere']} pencere.")
    if s["gecikme_ms"]:
        d = s["gecikme_ms"]
        print(f"Çıkarım ({d['n']} çağrı): ortalama {d['ort']:.3f} ms, P95 {d['p95']:.3f} ms")
    if not s["gecerli"]:
        print("Puan ve kapsama hesaplanamadı.")
        return
    print("Uyarılar dahil tüm geçerli pencereler, +30 s, RH yüzde puanı:")
    for ad, h in s["hata_RH_puani"].items():
        print(f"{ad}: MAE {h['mae']:.4f}, P95 {h['p95']:.4f}")
    k = s["kapsama_yuzde"]
    print(f"Deneysel kapsama: +30 %{k['kapsama30']:.2f}, nokta %{k['nokta_kapsama']:.2f}, "
          f"tüm eğri %{k['egri_kapsama']:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    grup = p.add_mutually_exclusive_group(required=True)
    grup.add_argument("--kontrol", action="store_true", help="10 okuma ve saat kontrolü")
    grup.add_argument("--prova", action="store_true", help="10 × 90 saniye, etkileşimsiz")
    grup.add_argument("--izle", action="store_true", help="Gerçek okuma kaybını izle; Ctrl+C ile bitir")
    a = p.parse_args()
    try:
        paket = paket_oku()
        k = Hdc2010()
        print(k.kart, k.kaynak, k.yol.name, "ti,hdc2010", flush=True)
        if a.izle:
            return izle(k, paket)
        if a.kontrol:
            ozet = kontrol(k, paket)
        else:
            dizin = prova_dizini()
            print(f"Ön prova: {dizin} • 10 pencere • yaklaşık 15 dakika", flush=True)
            bilgi = dict(kart=k.kart, kaynak=k.kaynak, baslangic=tarih(k.saniye),
                         model_sha256=sha256(MODEL.read_bytes()).hexdigest())
            with (dizin / "akis.jsonl").open("x", encoding="utf-8") as f:
                def yaz(olay, **veri):
                    print(json.dumps(dict(olay=olay, **veri), ensure_ascii=False, allow_nan=False),
                          file=f, flush=True)

                yaz("baslangic", **bilgi)
                ozet = dict(bilgi, **prova(k, paket, yaz))
            with (dizin / "ozet.json").open("x", encoding="utf-8") as f:
                json.dump(ozet, f, ensure_ascii=False, allow_nan=False, indent=2)
            print("Kayıt:", dizin / "ozet.json", "ve akis.jsonl")
        goster(ozet)
        if ozet.get("gecersiz"):
            p.exit(1, "Geçersiz pencere var. Sayı ve nedenler kaydedildi.\n")
    except (OSError, ValueError) as hata:
        p.exit(1, f"HATA • BİLİNMİYOR: {hata}\nKaynak değiştirilmedi.\n")
    except KeyboardInterrupt:
        p.exit(130, "Durduruldu. Tamamlanmamış prova sonucu kullanılamaz.\n")


if __name__ == "__main__":
    main()
