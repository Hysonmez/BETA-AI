#!/usr/bin/env python3
"""kayitlar.csv'yi eğitim / doğrulama / test olarak böler; bolme.csv ve docs/veri-atiflari.csv yazar.

Kaynaklar: Xeno-canto (kayitlar.csv) bölünür. inat_egitim_kayitlar.csv varsa komşu ülkelerin
iNaturalist kayıtları (seçili türler) tümüyle EĞİTİME eklenir; Xeno-canto test kaydedenleriyle aynı
kişiye ait olanlar alınmaz. Asıl test seti iNaturalist Türkiye'dir (inat_indir.py); buradaki
Xeno-canto testi ikincil, aynı kaynak içi ölçümdür.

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

from ortak import ATIF, BURADA, atif_yaz, gbif_tur_anahtari, kisi_anahtari, log, veri_dizini

AYRAC = r"\s*(?:,|;|&|/|\band\b|\bet\b|\bve\b)\s*"


def kisi_parcalari(kaydeden):
    return [kisi_anahtari(p) for p in re.split(AYRAC, kaydeden) if p.strip()] or [kisi_anahtari(kaydeden)]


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
        anahtarlar = kisi_parcalari(s["kaydeden"])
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


def inat_egitim(satirlar, bolum, a):
    """Komşu ülke iNaturalist kayıtlarından seçili türlere ait, Xeno-canto test kişisi olmayanlar."""
    f = BURADA / "inat_egitim_kayitlar.csv"
    if not f.exists() or not a.inat_egitim:
        return []
    with open(BURADA / "turler.csv", encoding="utf-8") as fh:
        sinif = {gbif_tur_anahtari(r["tur"], veri_dizini() / "meta" / "gbif_tur"): r["tur"] for r in csv.DictReader(fh)}
    test_kisileri = {k for s in satirlar if bolum[s["xc_no"]] == "test" for k in kisi_parcalari(s["kaydeden"])}
    with open(f, encoding="utf-8") as fh:
        adaylar = [dict(r, sinif=sinif[int(r["gbif_tur_key"])]) for r in csv.DictReader(fh)
                   if int(r["gbif_tur_key"]) in sinif]
    alinan = [r for r in adaylar if kisi_anahtari(r["gozlemci"]) not in test_kisileri]
    if len(alinan) < len(adaylar):
        log(f"Xeno-canto test kaydedeni olduğu için alınmayan iNat eğitim kaydı: {len(adaylar) - len(alinan)}")
    return alinan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-hedef", type=int, default=4, help="sınıf başına en az test kaydı")
    p.add_argument("--egitim-en-az", type=int, default=8, help="test sonrası sınıf başına en az eğitim kaydı")
    p.add_argument("--test-kaydeden-ust", type=int, default=150, help="bundan çok kaydı olan kaydeden teste girmez")
    p.add_argument("--test-tarihi", default="2025-09-01")
    p.add_argument("--dogrulama-orani", type=float, default=0.12)
    p.add_argument("--egitim-son-en-az", type=int, default=7, help="doğrulama sonrası sınıf başına en az eğitim kaydı")
    p.add_argument("--inat-egitim", action=argparse.BooleanOptionalAction, default=True,
                   help="komşu ülke iNaturalist kayıtlarını eğitime ekle (inat_egitim_kayitlar.csv)")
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

    inat = inat_egitim(satirlar, bolum, a)

    with open(BURADA / "bolme.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kaynak", "kayit_no", "tur", "bolum", "kaydeden_grubu"])
        for s in satirlar:
            w.writerow(["xeno-canto", s["xc_no"], s["tur"], bolum[s["xc_no"]], grup[s["xc_no"]]])
        for r in inat:
            w.writerow(["inaturalist", r["kayit_no"], r["sinif"], "egitim", kisi_anahtari(r["gozlemci"])])

    # Atıflar: kullanılan her Xeno-canto kaydı (diğer kaynakların ve geçici test satırları korunur).
    atif_yaz("xeno-canto", [{"kaynak": "xeno-canto", "kayit_no": s["xc_no"], "tur": s["kaynak_tur"],
                             "kaydeden": s["kaydeden"], "lisans": s["lisans"], "url": s["url"],
                             "kullanim": bolum[s["xc_no"]]} for s in satirlar],
             koru=lambda r: "geçici" in r["kullanim"])
    if a.inat_egitim and (BURADA / "inat_egitim_kayitlar.csv").exists():
        atif_yaz("inaturalist", [{"kaynak": "inaturalist", "kayit_no": r["kayit_no"], "tur": r["sinif"],
                                  "kaydeden": r["gozlemci"], "lisans": r["lisans"], "url": r["inat_url"],
                                  "kullanim": "egitim"} for r in inat],
                 koru=lambda r: r["kullanim"] != "egitim")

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
    if inat:
        n = collections.Counter(r["sinif"] for r in inat)
        degerler = [n[c] for c in siniflar if c != "kus_yok"]
        log(f"iNat eğitim {len(inat):5d} kayıt, {len({kisi_anahtari(r['gozlemci']) for r in inat})} gözlemci, "
            f"ülke {dict(collections.Counter(r['ulke'] for r in inat))}, sınıf başına min {min(degerler)} / "
            f"medyan {sorted(degerler)[len(degerler) // 2]}, iNat kaydı olmayan sınıf {sum(v == 0 for v in degerler)}")
    if eksik:
        log(f"Test hedefinin altında kalan sınıflar (eksik kayıt): {eksik}")
    log(f"Yazıldı: {BURADA / 'bolme.csv'}, {ATIF}")


if __name__ == "__main__":
    main()
