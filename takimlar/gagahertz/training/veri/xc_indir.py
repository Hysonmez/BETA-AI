#!/usr/bin/env python3
"""Xeno-canto'dan EĞİTİM verisini seçer ve indirir (iNaturalist test verisi: inat_indir.py).

Kaynak ülkeler: Türkiye, Yunanistan, Bulgaristan, Gürcistan, Kıbrıs, Ermenistan.
Lisans: CC0, CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-NC-SA. ND (türetme yok) alınmaz. Ham ses repoya girmez.

Adımlar (her biri önbellekli, yarıda kalırsa aynı komutla kaldığı yerden devam eder):

  meta   API v3'ten kayıt bilgilerini (JSON) çeker: altı ülkenin kuş kayıtları ve "kuş yok" sınıfı
         için kuş dışı doğa sesleri (altı ülke + dünya genelinde CC0/CC-BY). inat_kayitlar.csv varsa
         ayrıca: GBIF'te Türkiye kuş gözlem sayıları (yaygınlık) ve Türkiye'de en yaygın türlerden
         iNat test kaydı yeterli olanların Avrupa geneli Xeno-canto kayıtları (tamamlama için).
  sec    Türleri ve kayıtları seçer; tur_adaylari.csv, turler.csv ve kayitlar.csv yazar.
         --secim yayginlik (varsayılan): Türkiye'de en yaygın --yaygin-ilk tür içinden iNat Türkiye
           test kaydı yeterli olanlar, yaygınlık sırasıyla. Altı ülkenin kayıtlarının hepsi alınır;
           türün kaydı --hedef-kayit'tan azsa Avrupa geneli kayıtlarla tamamlanır (kalite ve kaydeden
           çeşitliliği öncelikli, deterministik).
         --secim test: Türkiye'de Xeno-canto kaydı olan türlerden, önce iNat test kaydı olanlar,
           sonra kaydeden çeşitliliği (yalnız altı ülke; eski davranış).
  indir  kayitlar.csv'deki sesleri veri dizinine indirir.

Anahtar XC_API_KEY ortam değişkeninden okunur; hiçbir yere yazılmaz, loglanmaz.
Veri dizini: --veri-dizini, yoksa GAGAHERTZ_VERI, yoksa ~/.cache/gagahertz/veri.

Örnek:
  python3 training/veri/inat_indir.py meta        # test sayıları için (önce)
  python3 training/veri/xc_indir.py meta
  python3 training/veri/xc_indir.py sec --tur-sayisi 50
  python3 training/veri/xc_indir.py indir
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import itertools
import json
import os
import re
import sys
import time
import urllib.parse

from ortak import (BURADA, LISANS_TURLERI, gbif_tur_anahtari, http_al, json_onbellekli, kisi_anahtari,
                   lisans_tam, lisans_turu, log, veri_dizini)

API = "https://xeno-canto.org/api/3/recordings"
GBIF_ARAMA = "https://api.gbif.org/v1/occurrence/search"
AVRUPA_SAYFA = 500
# Sütun kodu -> Xeno-canto ülke adı (cnt: etiketi ve kayıtlardaki 'cnt' alanı)
ULKELER = {"TR": "Turkey", "GR": "Greece", "BG": "Bulgaria", "GE": "Georgia", "CY": "Cyprus", "AM": "Armenia"}
ULKE_KODU = {v: k for k, v in ULKELER.items()}
# "Kuş yok" sınıfı için kuş olmayan doğa sesleri (soundscape'ler kuş içerdiği için alınmaz).
KUS_DISI_GRUPLAR = ("grasshoppers", "frogs", "bats", '"land mammals"')
KUS_YOK = "kus_yok"
KALITELER = {"A", "B", "C", "D"}  # E (en kötü) ve derecelendirilmemiş kayıtlar alınmaz
HARIC = BURADA / "haric.txt"      # sunucuda artık bulunmayan (404) kayıtlar; sec bunları atlar

KAYIT_ALANLARI = ["xc_no", "tur", "grup", "kaynak_tur", "ingilizce_ad", "kaydeden", "kaydeden_anahtari",
                  "lisans", "lisans_url", "url", "dosya_url", "uzunluk_sn", "kalite", "yuklenme",
                  "kayit_tarihi", "ulke", "ornekleme_hz", "arka_plan_turleri"]


def api_anahtari():
    k = os.environ.get("XC_API_KEY", "").strip()
    if not k:
        sys.exit("XC_API_KEY ortam değişkeni tanımlı değil (https://xeno-canto.org/account).")
    return k


def sorgu_adi(sorgu):
    return re.sub(r"[^a-z0-9]+", "_", sorgu.lower()).strip("_")


def kus_sorgulari():
    return [f"grp:birds cnt:{u.lower()}" for u in ULKELER.values()]


def kus_disi_sorgular():
    bolgesel = [f"grp:{g} cnt:{u.lower()}" for g in KUS_DISI_GRUPLAR for u in ULKELER.values()]
    dunya = [f"grp:{g} lic:{l}" for g in KUS_DISI_GRUPLAR for l in ("pd", "by")]
    return bolgesel + dunya


def sorgu_cek(sorgu, dizin, anahtar, sayfa_boyu=None):
    """Sorgunun tüm sayfalarını dizin/<ad>_pN.json olarak önbelleğe alır."""
    sayfa, toplam = 1, 1
    while sayfa <= toplam:
        dosya = dizin / f"{sorgu_adi(sorgu)}_p{sayfa}.json"
        prm = {"query": sorgu, "page": sayfa, "key": anahtar}
        if sayfa_boyu:
            prm["per_page"] = sayfa_boyu
        q = urllib.parse.urlencode(prm)
        veri = json_onbellekli(f"{API}?{q}", dosya)
        if "error" in veri:
            dosya.unlink()
            raise RuntimeError(f"API hatası ({sorgu}): {veri.get('message')}")
        toplam = max(1, int(veri["numPages"]))
        sayfa += 1
    log(f"  {sorgu}: {toplam} sayfa")


def sorgu_kayitlari(dizin, sorgu):
    kayitlar = {}
    for f in sorted(dizin.glob(f"{sorgu_adi(sorgu)}_p*.json")):
        for x in json.loads(f.read_text())["recordings"]:
            kayitlar[x["id"]] = x
    return list(kayitlar.values())


def uzunluk_sn(s):
    sn = 0
    for p in s.split(":"):
        sn = sn * 60 + int(p)
    return sn


def tur_adi(x):
    return f"{x['gen']} {x['sp']}"


def haric_kayitlar():
    if not HARIC.exists():
        return set()
    return {s.split("#")[0].strip() for s in HARIC.read_text().splitlines()} - {""}


def uygun_kus(x):
    return (bool(x.get("file")) and lisans_turu(x["lic"]) is not None
            and x.get("method") == "field recording" and x.get("q") in KALITELER
            and x.get("sp") not in ("mystery", "") and x.get("gen") != "Sonus")


def tr_yayginlik(d):
    """GBIF'te Türkiye kuş gözlemleri (tüm veri kümeleri): [(GBIF tür anahtarı, gözlem sayısı, ad)],
    çoktan aza. Önbellekli: aynı önbellekle aynı sıra."""
    q = urllib.parse.urlencode({"country": "TR", "classKey": 212, "limit": 0, "facet": "speciesKey",
                                "facetLimit": 400})
    veri = json_onbellekli(f"{GBIF_ARAMA}?{q}", d / "gbif_tr_yayginlik.json")
    sonuc = []
    for c in veri["facets"][0]["counts"]:
        k = int(c["name"])
        ad = json_onbellekli(f"https://api.gbif.org/v1/species/{k}", d / "gbif_tur_ad" / f"{k}.json", bekle=0.1)
        sonuc.append((k, int(c["count"]), ad.get("canonicalName") or ad.get("species")))
    return sorted(sonuc, key=lambda x: -x[1])


def xc_adlari(d):
    """GBIF tür anahtarı -> altı ülke kayıtlarında Xeno-canto'nun kullandığı ad (taksonomi farkları için)."""
    adlar = {}
    for s in kus_sorgulari():
        for x in sorgu_kayitlari(d, s):
            k = gbif_tur_anahtari(tur_adi(x), d / "gbif_tur")
            if k:
                adlar.setdefault(k, tur_adi(x))
    return adlar


def avrupa_sorgusu(ad):
    g, s = ad.split()[:2]
    return f"gen:{g} sp:{s} area:europe"


def avrupa_adaylari(d, a):
    """Avrupa kayıtları çekilecek/kullanılacak türler: [(anahtar, Türkiye gözlem sayısı, XC adı, sıra)]."""
    inat = inat_test_sayilari() or {}
    adlar = xc_adlari(d)
    sonuc = []
    for sira, (k, n, ad) in enumerate(tr_yayginlik(d)[:a.yaygin_ilk], 1):
        t, g = inat.get(k, (0, 0))
        if ad and t >= a.en_az_test and g >= a.en_az_test_gozlemci:
            sonuc.append((k, n, adlar.get(k, ad), sira))
    return sonuc


def komut_meta(a):
    anahtar = api_anahtari()
    d = veri_dizini(a.veri_dizini) / "meta"
    log("Kayıt bilgileri çekiliyor:")
    for s in kus_sorgulari() + kus_disi_sorgular():
        sorgu_cek(s, d, anahtar)
    if not (BURADA / "inat_kayitlar.csv").exists():
        log("inat_kayitlar.csv yok: yaygınlık ve Avrupa kayıtları atlandı (önce inat_indir.py meta).")
        return
    adaylar = avrupa_adaylari(d, a)
    log(f"Avrupa geneli kayıtlar ({len(adaylar)} tür):")
    for k, n, ad, sira in adaylar:
        sorgu_cek(avrupa_sorgusu(ad), d / "avrupa", anahtar, AVRUPA_SAYFA)


def inat_test_sayilari():
    """inat_kayitlar.csv'den GBIF tür anahtarı -> (ses dosyası sayısı, gözlemci sayısı)."""
    f = BURADA / "inat_kayitlar.csv"
    if not f.exists():
        log("Uyarı: inat_kayitlar.csv yok; iNat test sütunları eklenmeyecek (önce inat_indir.py meta).")
        return None
    sayim, gozlemci = collections.Counter(), collections.defaultdict(set)
    with open(f, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["gbif_tur_key"]:
                sayim[int(r["gbif_tur_key"])] += 1
                gozlemci[int(r["gbif_tur_key"])].add(kisi_anahtari(r["gozlemci"]))
    return {k: (v, len(gozlemci[k])) for k, v in sayim.items()}


def kisiler(kaydeden):
    return {kisi_anahtari(p) for p in re.split(r"\s*(?:,|;|&|/)\s*", kaydeden) if p.strip()}


def inat_gozlemcileri():
    f = BURADA / "inat_kayitlar.csv"
    if not f.exists():
        return set()
    with open(f, encoding="utf-8") as fh:
        return {kisi_anahtari(r["gozlemci"]) for r in csv.DictReader(fh)}


def kalite_sirasi(x):
    return "ABCD".index(x["q"])


def tamamla(mevcut, avrupa, hedef, en_uzun_sn):
    """Altı ülke kayıtları (mevcut) hedefin altındaysa Avrupa kayıtlarından ekler: önce kalite, kaydedenler
    arasında sırayla (çeşitlilik), kaydeden içinde sabit (hash) sıra. Deterministik."""
    eksik = hedef - len(mevcut)
    if eksik <= 0:
        return []
    var = {x["id"] for x in mevcut}
    aday = [x for x in avrupa if x["id"] not in var and uzunluk_sn(x["length"]) <= en_uzun_sn]
    anahtar = lambda x: (kalite_sirasi(x), hashlib.sha256(x["id"].encode()).hexdigest())
    gruplar = collections.defaultdict(list)
    for x in aday:
        gruplar[kisi_anahtari(x["rec"])].append(x)
    sirali = sorted((sorted(v, key=anahtar) for v in gruplar.values()), key=lambda v: anahtar(v[0]))
    secilen = []
    for katman in itertools.zip_longest(*sirali):
        secilen += sorted((x for x in katman if x), key=anahtar)
    return secilen[:eksik]


def yayginlik_secimi(a, d, kus, uygun):
    """--secim yayginlik: (satırlar, seçili türlerin kayıtları)."""
    inat = inat_test_sayilari()
    if inat is None:
        sys.exit("inat_kayitlar.csv yok (önce inat_indir.py meta).")
    alti = collections.defaultdict(list)
    for x in kus.values():
        if uygun(x):
            k = gbif_tur_anahtari(tur_adi(x), d / "gbif_tur")
            if k:
                alti[k].append(x)
    satirlar, kayitlar = [], []
    for k, n_tr, ad, sira in avrupa_adaylari(d, a):
        avr = [x for x in sorgu_kayitlari(d / "avrupa", avrupa_sorgusu(ad))
               if uygun(x) and gbif_tur_anahtari(tur_adi(x), d / "gbif_tur") == k]
        if not avr and not alti[k]:
            log(f"  Uyarı: {ad} için Xeno-canto kaydı yok (taksonomi adı farklı olabilir; önce meta).")
        ek = tamamla(alti[k], avr, a.hedef_kayit, a.avrupa_en_uzun_sn)
        kl = alti[k] + ek
        kaydedenler = {kisi_anahtari(x["rec"]) for x in kl}
        t, g = inat[k]
        satir = {"tur": ad, "ingilizce_ad": (kl or avr or [{"en": ""}])[0]["en"], "yayginlik_sira": sira,
                 "gbif_tr_gozlem": n_tr, "kayit": len(kl), "kaydeden": len(kaydedenler),
                 "dakika": round(sum(uzunluk_sn(x["length"]) for x in kl) / 60, 1)}
        lis = collections.Counter(lisans_turu(x["lic"]) for x in kl)
        ulk = collections.Counter(ULKE_KODU.get(x["cnt"]) for x in alti[k])
        satir.update({l: lis[l] for l in LISANS_TURLERI})
        satir.update({c: ulk[c] for c in ULKELER})
        satir.update({"avrupa_ek": len(ek), "avrupa_havuz": len(avr), "inat_tr_test": t, "inat_tr_gozlemci": g})
        uygun_tur = len(kl) >= a.en_az_kayit and len(kaydedenler) >= a.en_az_kaydeden
        satir["secildi"] = "X" if uygun_tur and sum(bool(r["secildi"]) for r in satirlar) < a.tur_sayisi else ""
        satirlar.append(satir)
        if satir["secildi"]:
            kayitlar += kl
    log(f"Aday tür (ilk {a.yaygin_ilk} yaygın, iNat test >= {a.en_az_test} kayıt / {a.en_az_test_gozlemci} gözlemci): "
        f"{len(satirlar)}; seçilen: {sum(bool(r['secildi']) for r in satirlar)}")
    ek = [r for r in satirlar if r["secildi"]]
    log(f"Avrupa'dan eklenen kayıt: {sum(r['avrupa_ek'] for r in ek)} "
        f"({sum(r['avrupa_ek'] > 0 for r in ek)} tür); hedefin altında kalan tür: "
        f"{[r['tur'] for r in ek if r['kayit'] < a.hedef_kayit]}")
    return satirlar, kayitlar


def komut_sec(a):
    d = veri_dizini(a.veri_dizini) / "meta"
    haric = haric_kayitlar()
    tr = sorgu_kayitlari(d, f"grp:birds cnt:{ULKELER['TR'].lower()}")
    if not tr:
        sys.exit("Önce 'meta' adımını çalıştırın.")
    tr_sayim = collections.Counter(tur_adi(x) for x in tr)
    kus = {}
    for s in kus_sorgulari():
        for x in sorgu_kayitlari(d, s):
            kus[x["id"]] = x
    # Test (iNaturalist) gözlemcileri eğitime girmez: kaydeden bazında ayrıklık.
    test_kisileri = inat_gozlemcileri()
    adaylar = [x for x in kus.values() if uygun_kus(x) and tur_adi(x) in tr_sayim and x["id"] not in haric]
    cikan = [x for x in adaylar if kisiler(x["rec"]) & test_kisileri]
    adaylar = [x for x in adaylar if not kisiler(x["rec"]) & test_kisileri]
    log(f"iNat test gözlemcisi olduğu için eğitimden çıkarılan Xeno-canto kaydı (altı ülke): {len(cikan)}")
    if a.secim == "yayginlik":
        satirlar, kayitlar = yayginlik_secimi(
            a, d, kus, lambda x: uygun_kus(x) and x["id"] not in haric and not kisiler(x["rec"]) & test_kisileri)
        tur_dosyalari_yaz(satirlar)
    else:
        kayitlar = test_oncelikli_secim(a, d, adaylar, tr_sayim)
    kayitlari_yaz(a, d, kayitlar, haric, test_kisileri)


def tur_dosyalari_yaz(satirlar):
    with open(BURADA / "tur_adaylari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    secilen = sorted((r for r in satirlar if r["secildi"]), key=lambda r: r["tur"])
    with open(BURADA / "turler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in satirlar[0] if k != "secildi"], extrasaction="ignore")
        w.writeheader()
        w.writerows(secilen)
    return secilen


def test_oncelikli_secim(a, d, adaylar, tr_sayim):
    inat = inat_test_sayilari()

    gruplar = collections.defaultdict(list)
    for x in adaylar:
        gruplar[tur_adi(x)].append(x)
    satirlar = []
    for tur, kl in gruplar.items():
        kaydedenler = {kisi_anahtari(x["rec"]) for x in kl}
        if len(kl) < a.en_az_kayit or len(kaydedenler) < a.en_az_kaydeden:
            continue
        lis = collections.Counter(lisans_turu(x["lic"]) for x in kl)
        ulk = collections.Counter(ULKE_KODU.get(x["cnt"]) for x in kl)
        satir = {"tur": tur, "ingilizce_ad": kl[0]["en"], "kayit": len(kl), "kaydeden": len(kaydedenler),
                 "dakika": round(sum(uzunluk_sn(x["length"]) for x in kl) / 60, 1)}
        satir.update({l: lis[l] for l in LISANS_TURLERI})
        satir.update({k: ulk[k] for k in ULKELER})
        if inat is not None:
            n, g = inat.get(gbif_tur_anahtari(tur, d / "gbif_tur"), (0, 0))
            satir.update({"inat_tr_test": n, "inat_tr_gozlemci": g, "test_kaydi_yok": "" if n else "X"})
        satirlar.append(satir)
    # Önce iNat Türkiye test kaydı olan türler (test edilebilsin), sonra kaydeden çeşitliliği
    # (genelleme ve grup bölme için), sonra kayıt sayısı.
    def oncelik(r):
        test_var = a.test_oncelikli and inat is not None and r["inat_tr_test"] > 0
        return (not test_var, -r["kaydeden"], -r["kayit"], r["tur"])
    satirlar.sort(key=oncelik)
    for i, r in enumerate(satirlar):
        r["secildi"] = "X" if i < a.tur_sayisi else ""
    log(f"Ölçütü sağlayan tür: {len(satirlar)}; seçilen: {min(len(satirlar), a.tur_sayisi)}")
    secili = {r["tur"] for r in tur_dosyalari_yaz(satirlar)}
    return [x for x in adaylar if tur_adi(x) in secili]


def kayitlari_yaz(a, d, kayitlar, haric, test_kisileri):
    # Sınıf adı: turler.csv'deki ad (Avrupa kayıtlarında Xeno-canto adı aynı türün farklı yazımı olabilir).
    with open(BURADA / "turler.csv", encoding="utf-8") as f:
        sinif = {gbif_tur_anahtari(r["tur"], d / "gbif_tur"): r["tur"] for r in csv.DictReader(f)}
    sinif_adi = lambda x: sinif.get(gbif_tur_anahtari(tur_adi(x), d / "gbif_tur"), tur_adi(x))
    # Kuş dışı kayıtlar: arka planında başka tür (kuş olabilir) işaretli olanlar ve çok uzunlar alınmaz.
    kus_disi = {}
    for s in kus_disi_sorgular():
        for x in sorgu_kayitlari(d, s):
            if (x.get("file") and lisans_turu(x["lic"]) and not x.get("also") and x.get("grp") != "birds"
                    and not kisiler(x["rec"]) & test_kisileri
                    and uzunluk_sn(x["length"]) <= a.kus_disi_en_uzun_sn and x["id"] not in haric):
                kus_disi[x["id"]] = x
    # Üst sınır: gruplar arasında sırayla, grup içinde sabit (hash) sırayla seç. Deterministik.
    gruplu = collections.defaultdict(list)
    for x in kus_disi.values():
        gruplu[x["grp"]].append(x)
    sirali = [sorted(v, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest()) for _, v in sorted(gruplu.items())]
    secili_disi = [x for x in itertools.chain.from_iterable(itertools.zip_longest(*sirali)) if x][:a.kus_disi_en_cok]
    log(f"Kuş dışı aday {len(kus_disi)} kayıt; üst sınırla {len(secili_disi)} alındı")
    kus_disi = {x["id"]: x for x in secili_disi}
    kayitlar = sorted(kayitlar + list(kus_disi.values()), key=lambda x: int(x["id"]))
    with open(BURADA / "kayitlar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KAYIT_ALANLARI)
        w.writeheader()
        for x in kayitlar:
            w.writerow({
                "xc_no": x["id"], "tur": sinif_adi(x) if x["grp"] == "birds" else KUS_YOK,
                "grup": x["grp"], "kaynak_tur": tur_adi(x), "ingilizce_ad": x["en"], "kaydeden": x["rec"],
                "kaydeden_anahtari": kisi_anahtari(x["rec"]), "lisans": lisans_tam(x["lic"]),
                "lisans_url": x["lic"], "url": f"https://xeno-canto.org/{x['id']}", "dosya_url": x["file"],
                "uzunluk_sn": uzunluk_sn(x["length"]), "kalite": x["q"], "yuklenme": x["uploaded"],
                "kayit_tarihi": x["date"], "ulke": x["cnt"], "ornekleme_hz": x["smp"],
                "arka_plan_turleri": ";".join(x.get("also") or [])})
    sure = sum(uzunluk_sn(x["length"]) for x in kayitlar) / 3600
    log(f"turler.csv: {len(sinif)} tür; kayitlar.csv: {len(kayitlar)} kayıt "
        f"({len(kus_disi)} kuş dışı: {dict(collections.Counter(x['grp'] for x in kus_disi.values()))}), {sure:.1f} saat")


def indir_bir(satir, hedef):
    f = hedef / f"XC{satir['xc_no']}.mp3"
    if f.exists() and f.stat().st_size > 0:
        return "var"
    veri = http_al(satir["dosya_url"], zaman_asimi=300)
    tmp = f.with_suffix(".part")
    tmp.write_bytes(veri)
    tmp.rename(f)
    time.sleep(0.5)
    return "indi"


def komut_indir(a):
    hedef = veri_dizini(a.veri_dizini) / "ses"
    hedef.mkdir(parents=True, exist_ok=True)
    with open(BURADA / "kayitlar.csv", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    sayac, yok = collections.Counter(), []
    with concurrent.futures.ThreadPoolExecutor(a.paralel) as ex:
        isler = {ex.submit(indir_bir, s, hedef): s for s in satirlar}
        for i, fut in enumerate(concurrent.futures.as_completed(isler), 1):
            try:
                sayac[fut.result()] += 1
            except FileNotFoundError:
                sayac["yok"] += 1
                yok.append(isler[fut]["xc_no"])
            except Exception as e:  # noqa: BLE001 - tek dosyanın hatası tüm işi durdurmasın
                sayac["hata"] += 1
                log(f"  XC{isler[fut]['xc_no']}: {e}")
            if i % 200 == 0 or i == len(satirlar):
                log(f"  {i}/{len(satirlar)} {dict(sayac)}")
    if yok:
        with open(HARIC, "a", encoding="utf-8") as f:
            for n in sorted(yok, key=int):
                f.write(f"{n}  # sunucuda yok (404)\n")
        log(f"{len(yok)} kayıt sunucuda yok; {HARIC.name}'ye eklendi. 'sec' adımını yeniden çalıştırın.")
    if sayac["hata"]:
        log("Bazı dosyalar inmedi; komutu yeniden çalıştırmak yalnız eksikleri indirir.")
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri-dizini", help="ham veri dizini (repo dışında)")
    alt = p.add_subparsers(dest="komut", required=True)
    m = alt.add_parser("meta", help="kayıt bilgilerini çek")
    s = alt.add_parser("sec", help="türleri ve kayıtları seç")
    for x in (m, s):
        x.add_argument("--yaygin-ilk", type=int, default=150, help="GBIF Türkiye gözlem sayısına göre ilk N tür")
        x.add_argument("--en-az-test", type=int, default=3, help="türün en az iNat Türkiye test kaydı")
        x.add_argument("--en-az-test-gozlemci", type=int, default=2, help="türün en az iNat Türkiye test gözlemcisi")
    s.add_argument("--secim", choices=["yayginlik", "test"], default="yayginlik")
    s.add_argument("--hedef-kayit", type=int, default=100,
                   help="yayginlik: altı ülke kaydı bundan azsa Avrupa kayıtlarıyla bu sayıya tamamlanır")
    s.add_argument("--avrupa-en-uzun-sn", type=int, default=300, help="bundan uzun Avrupa kaydı eklenmez")
    s.add_argument("--tur-sayisi", type=int, default=50)
    s.add_argument("--en-az-kayit", type=int, default=15)
    s.add_argument("--en-az-kaydeden", type=int, default=3)
    s.add_argument("--kus-disi-en-uzun-sn", type=int, default=600,
                   help="bundan uzun kuş dışı kayıtlar alınmaz (ör. saatlerce süren yarasa kaydı)")
    s.add_argument("--test-oncelikli", action=argparse.BooleanOptionalAction, default=True,
                   help="iNat Türkiye test kaydı olan türleri önce seç")
    s.add_argument("--kus-disi-en-cok", type=int, default=800, help='"kuş yok" sınıfı için en çok kuş dışı kayıt')
    i = alt.add_parser("indir", help="sesleri indir")
    i.add_argument("--paralel", type=int, default=3)
    a = p.parse_args()
    {"meta": komut_meta, "sec": komut_sec, "indir": komut_indir}[a.komut](a)


if __name__ == "__main__":
    main()
