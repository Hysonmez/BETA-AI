#!/usr/bin/env python3
"""kayitlar.csv'yi eğitim / doğrulama / test olarak böler; bolme.csv ve docs/veri-atiflari.csv yazar.

Test: KAYDEDEN bazında ayrık. Bir kaydeden (aynı kişinin farklı yazımları ve ortak kayıtları tek
grupta birleştirilir) ya tamamen testte ya tamamen dışındadır. Test grupları açgözlü seçilir:
her sınıf için en az --test-hedef kayıt, eğitimde her sınıfa en az --egitim-en-az kayıt kalır,
--test-tarihi sonrası yüklenen kayıtlar (Perch 2.0 eğitim verisinde olamayacak) tercih edilir,
çok büyük kaydedenler (eğitimin omurgası) teste alınmaz.

Doğrulama: eğitim kaydedenlerinden KAYIT bazında ayrılır (kaydeden ayrımı mümkün değil: eğitimin
çoğu iki kaydedenden). Yalnız erken durdurma / ayar için; asıl ölçüm test setidir.

Deterministik: rastgelelik yok, aynı girdi aynı bölmeyi verir.
"""
import argparse
import collections
import csv
import hashlib
import re
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
TAKIM = BURADA.parent.parent
ATIF = TAKIM / "docs" / "veri-atiflari.csv"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def kisi_anahtari(ad):
    """Kelime sırası ve ayraçlardan bağımsız kişi anahtarı ('Grange Philippe' = 'Philippe_Grange')."""
    return " ".join(sorted(re.sub(r"[\s_.-]+", " ", ad).casefold().split()))


def kaydeden_gruplari(satirlar):
    """Ortak kayıtları (ör. 'A, B') birleştirerek kaydeden → grup eşlemesi (union-find)."""
    ebeveyn = {}

    def bul(x):
        ebeveyn.setdefault(x, x)
        while ebeveyn[x] != x:
            ebeveyn[x] = ebeveyn[ebeveyn[x]]
            x = ebeveyn[x]
        return x

    kisiler = {}
    for s in satirlar:
        parcalar = [p for p in re.split(r"\s*(?:,|;|&|/|\band\b|\bet\b|\bve\b)\s*", s["kaydeden"]) if p.strip()]
        anahtarlar = [kisi_anahtari(p) for p in parcalar] or [kisi_anahtari(s["kaydeden"])]
        for k in anahtarlar[1:]:
            ebeveyn[bul(k)] = bul(anahtarlar[0])
        bul(anahtarlar[0])
        kisiler[s["xc_no"]] = anahtarlar[0]
    return {no: bul(k) for no, k in kisiler.items()}


def sira(no):
    """Kayıtlar için sabit, rastgele görünümlü sıra (RNG yerine)."""
    return hashlib.sha256(no.encode()).hexdigest()


def test_sec(satirlar, grup, a):
    n = collections.defaultdict(collections.Counter)    # grup -> sınıf -> kayıt sayısı
    agirlik = collections.defaultdict(collections.Counter)
    for s in satirlar:
        g = grup[s["xc_no"]]
        n[g][s["tur"]] += 1
        agirlik[g][s["tur"]] += 1.0 if s["yuklenme"] >= a.test_tarihi else 0.5
    kalan = collections.Counter(s["tur"] for s in satirlar)   # eğitimde kalacak
    ihtiyac = {c: a.test_hedef for c in kalan}
    secilen = []
    while True:
        en_iyi = None
        for g in sorted(n):
            toplam = sum(n[g].values())
            if g in secilen or toplam > a.test_kaydeden_ust:
                continue
            if any(kalan[c] - v < a.egitim_en_az for c, v in n[g].items()):
                continue
            kazanc = sum(min(ihtiyac[c], v) * agirlik[g][c] / v for c, v in n[g].items() if ihtiyac[c] > 0)
            if kazanc > 0 and (en_iyi is None or kazanc / toplam ** 0.5 > en_iyi[0]):
                en_iyi = (kazanc / toplam ** 0.5, g)
        if en_iyi is None:
            break
        g = en_iyi[1]
        secilen.append(g)
        for c, v in n[g].items():
            kalan[c] -= v
            ihtiyac[c] = max(0, ihtiyac[c] - v)
    eksik = {c: v for c, v in ihtiyac.items() if v > 0}
    return set(secilen), eksik


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-hedef", type=int, default=4, help="sınıf başına en az test kaydı")
    p.add_argument("--egitim-en-az", type=int, default=8, help="test sonrası sınıf başına en az eğitim kaydı")
    p.add_argument("--test-kaydeden-ust", type=int, default=150, help="bundan çok kaydı olan kaydeden teste girmez")
    p.add_argument("--test-tarihi", default="2025-09-01")
    p.add_argument("--dogrulama-orani", type=float, default=0.12)
    p.add_argument("--egitim-son-en-az", type=int, default=7, help="doğrulama sonrası sınıf başına en az eğitim kaydı")
    a = p.parse_args()

    with open(BURADA / "kayitlar.csv", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    grup = kaydeden_gruplari(satirlar)
    birlesen = collections.defaultdict(set)
    for s in satirlar:
        birlesen[grup[s["xc_no"]]].add(s["kaydeden"])
    for g, adlar in sorted(birlesen.items()):
        if len(adlar) > 1:
            log(f"  birleştirilen kaydeden yazımları: {sorted(adlar)}")

    test_gruplari, eksik = test_sec(satirlar, grup, a)
    bolum = {s["xc_no"]: "test" if grup[s["xc_no"]] in test_gruplari else "egitim" for s in satirlar}

    # Doğrulama: eğitim kayıtlarından, sınıf başına oran kadar (en az 1), eğitimde yeterli kayıt kalırsa.
    sinifa_gore = collections.defaultdict(list)
    for s in satirlar:
        if bolum[s["xc_no"]] == "egitim":
            sinifa_gore[s["tur"]].append(s["xc_no"])
    for c, nolar in sinifa_gore.items():
        istenen = max(1, round(a.dogrulama_orani * len(nolar)))
        istenen = min(istenen, max(0, len(nolar) - a.egitim_son_en_az))
        for no in sorted(nolar, key=sira)[:istenen]:
            bolum[no] = "dogrulama"

    with open(BURADA / "bolme.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["xc_no", "tur", "bolum", "kaydeden_grubu"])
        for s in satirlar:
            w.writerow([s["xc_no"], s["tur"], bolum[s["xc_no"]], grup[s["xc_no"]]])

    # Atıflar: kullanılan her kayıt. Test kliplerinin kendisi test-seti/ oluşturulurken kesinleşir.
    gecici = []
    if ATIF.exists():
        with open(ATIF, encoding="utf-8") as f:
            gecici = [r for r in csv.DictReader(f) if "geçici" in r.get("kullanim", "")]
    with open(ATIF, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["xc_no", "tur", "kaydeden", "lisans", "url", "kullanim"])
        w.writeheader()
        w.writerows(gecici)
        for s in satirlar:
            w.writerow({"xc_no": s["xc_no"], "tur": s["kaynak_tur"], "kaydeden": s["kaydeden"],
                        "lisans": s["lisans"], "url": s["url"], "kullanim": bolum[s["xc_no"]]})

    # Özet
    sayim = collections.Counter((bolum[s["xc_no"]], s["tur"]) for s in satirlar)
    siniflar = sorted({s["tur"] for s in satirlar})
    for b in ("egitim", "dogrulama", "test"):
        ks = [s for s in satirlar if bolum[s["xc_no"]] == b]
        sure = sum(int(s["uzunluk_sn"]) for s in ks) / 3600
        yeni = sum(s["yuklenme"] >= a.test_tarihi for s in ks)
        degerler = [sayim[b, c] for c in siniflar]
        log(f"{b:10s} {len(ks):5d} kayıt {sure:5.1f} saat, {len({grup[s['xc_no']] for s in ks}):3d} kaydeden grubu, "
            f"sınıf başına kayıt min {min(degerler)} / medyan {sorted(degerler)[len(degerler) // 2]}, "
            f"{a.test_tarihi} sonrası yüklenen %{100 * yeni / max(1, len(ks)):.0f}")
    if eksik:
        log(f"Test hedefinin altında kalan sınıflar (eksik kayıt): {eksik}")
    log(f"Yazıldı: {BURADA / 'bolme.csv'}, {ATIF}")


if __name__ == "__main__":
    main()
