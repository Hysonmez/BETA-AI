#!/usr/bin/env python3
"""iNaturalist ses gözlemleri (GBIF occurrence API, anahtarsız): Türkiye TEST, komşular EĞİTİM.

Üç küme (--kume):
  test    Türkiye (TR) kuşları → inat_kayitlar.csv. Test setinin kaynağıdır; hiçbiri eğitime girmez.
          xc_indir.py bu dosyadaki gözlemcilerin Xeno-canto kayıtlarını eğitimden çıkarır.
  kusdisi Türkiye (TR) kuş dışı hayvan sesleri (böcek, amfibi, memeli...) → inat_kusdisi_kayitlar.csv.
          Test setindeki "kuş yok" (kus_yok) sınıfının kaynağıdır; hiçbiri eğitime girmez.
          Tür düzeyinde tanımlanmamış gözlemler de alınır (sınıf zaten kus_yok).
  egitim  Yunanistan, Bulgaristan, Kıbrıs, Gürcistan, Ermenistan → inat_egitim_kayitlar.csv.
          Telefonla alınmış kayıtlar: eğitimde Xeno-canto (yönlü mikrofon) ile test (iNat, telefon)
          arasındaki kayıt ortamı farkını azaltır. Türkiye test gözlemcilerinin kayıtları alınmaz
          (kaydeden ayrıklığı); önce 'test' kümesinin meta adımı çalışmalıdır.

Sorgu: country=<ülke>, mediaType=Sound, datasetKey=50c9509d-... (iNaturalist Research-grade
Observations), classKey=212 (Aves); kusdisi kümesinde classKey yerine kingdomKey=1 (Animalia)
ve Aves sonradan çıkarılır.
DİKKAT: GBIF'teki 'license' GÖZLEMİN lisansıdır; ses dosyasının lisansı ayrıdır ve çoğu zaman
farklıdır (ör. gözlem CC-BY, ses CC-BY-NC-ND; ya da gözlem CC-BY-NC, ses CC-BY). Bu yüzden gözlem
lisansıyla süzülmez (--gozlem-lisansi-cc0-by ile istenirse süzülür); her ses dosyası kendi lisansına
göre süzülür: CC0, CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-NC-SA (ND alınmaz: klip kesmek türetmedir).
Kesin konum (koordinat) hiçbir çıktıya yazılmaz.

Adımlar:
  meta   GBIF sayfalarını önbelleğe alır, kümenin CSV'sini yazar (tüm türler).
  indir  Sesleri indirir, 32 kHz mono 16-bit WAV'a çevirir (ffmpeg, yalnız PC'de) ve seçili türlerin
         (turler.csv) kayıtlarını docs/veri-atiflari.csv'ye 'test' ya da 'egitim' olarak ekler.

Örnek:
  python3 training/veri/inat_indir.py meta                  # test (TR), önce bu
  python3 training/veri/inat_indir.py --kume egitim meta
  python3 training/veri/inat_indir.py --kume egitim indir
"""
import argparse
import collections
import csv
import re
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

from ortak import (BURADA, TEST_LISANSLARI, atif_yaz, gbif_tur_anahtari, http_al, json_onbellekli,
                   kisi_anahtari, lisans_tam, lisans_turu, log, veri_dizini)

GBIF = "https://api.gbif.org/v1/occurrence/search"
SORGU = {"mediaType": "Sound", "datasetKey": "50c9509d-22c7-4a22-a47d-8c48425ef4a7",
         "classKey": "212"}
GOZLEM_LISANSLARI = ["CC0_1_0", "CC_BY_4_0"]
KUMELER = {"test": (["TR"], "inat_kayitlar.csv"),
           "kusdisi": (["TR"], "inat_kusdisi_kayitlar.csv"),
           "egitim": (["GR", "BG", "CY", "GE", "AM"], "inat_egitim_kayitlar.csv")}
AVES = 212
KUS_YOK = "kus_yok"


def kume_satiri_mi(kume, r):
    """docs/veri-atiflari.csv'deki iNat satırı bu kümenin mi? (Yeniden yazarken diğerleri korunur.)"""
    if kume == "kusdisi":
        return r["kullanim"] == "test" and r["tur"] == KUS_YOK
    if kume == "test":
        return r["kullanim"] == "test" and r["tur"] != KUS_YOK
    return r["kullanim"] == kume


def sorgu(kume):
    s = dict(SORGU)
    if kume == "kusdisi":
        del s["classKey"]
        s["kingdomKey"] = "1"
    return s
SAYFA = 300
UZANTI = {"audio/mpeg": "mp3", "audio/vnd.wave": "wav", "audio/wav": "wav", "audio/x-wav": "wav",
          "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/ogg": "ogg", "audio/flac": "flac"}
ALANLAR = ["kayit_no", "gbif_key", "tur", "gbif_tur_key", "gozlemci", "lisans", "lisans_url", "inat_url",
           "ses_url", "ses_bicimi", "tarih", "ulke", "sinif"]


def gozlemci_anahtarlari(dosya):
    if not dosya.exists():
        return None
    with open(dosya, encoding="utf-8") as f:
        return {kisi_anahtari(r["gozlemci"]) for r in csv.DictReader(f)}


def komut_meta(a):
    d = veri_dizini(a.veri_dizini) / "inat" / "meta"
    ulkeler, cikti = KUMELER[a.kume]
    haric_kisiler = set()
    if a.kume == "egitim":
        haric_kisiler = gozlemci_anahtarlari(BURADA / KUMELER["test"][1])
        if haric_kisiler is None:
            sys.exit("Önce test kümesi: inat_indir.py meta")
    ad = "cc0_by" if a.gozlem_lisansi_cc0_by else "tum"
    if a.kume == "kusdisi":
        ad = f"kusdisi_{ad}"  # test kümesiyle aynı ülke: önbellek adı çakışmasın
    gozlemler = {}
    for ulke in ulkeler:
        params = list(sorgu(a.kume).items()) + [("country", ulke)]
        if a.gozlem_lisansi_cc0_by:
            params += [("license", l) for l in GOZLEM_LISANSLARI]
        ofset, n = 0, len(gozlemler)
        while True:
            q = urllib.parse.urlencode(params + [("limit", SAYFA), ("offset", ofset)])
            veri = json_onbellekli(f"{GBIF}?{q}", d / f"{ulke.lower()}_{ad}_o{ofset}.json")
            for x in veri["results"]:
                gozlemler[x["key"]] = x
            if veri["endOfRecords"] or not veri["results"]:
                break
            ofset += SAYFA
        log(f"GBIF {ulke}: {len(gozlemler) - n} gözlem (bildirilen toplam {veri['count']})")

    satirlar, ret = [], collections.Counter()
    for x in gozlemler.values():
        if a.kume == "kusdisi" and x.get("classKey") == AVES:
            ret["kuş (Aves)"] += 1
            continue
        for m in x.get("media", []):
            if m.get("type") != "Sound":
                continue
            if lisans_turu(m.get("license")) not in TEST_LISANSLARI:
                ret[f"ses lisansı {lisans_tam(m.get('license')) or m.get('license')}"] += 1
                continue
            if not x.get("speciesKey") and a.kume != "kusdisi":
                ret["tür düzeyinde tanımlanmamış"] += 1
                continue
            gozlemci = m.get("creator") or m.get("rightsHolder") or x.get("recordedBy", "")
            if kisi_anahtari(gozlemci) in haric_kisiler:
                ret["Türkiye test gözlemcisi"] += 1
                continue
            # Ses kimliği: static.inaturalist.org/sounds/<id>.<uzantı> (references bazen SoundCloud adresi).
            kim = re.search(r"/sounds/(\d+)", m.get("identifier") or "")
            if not kim:
                ret["iNat ses kimliği yok"] += 1
                continue
            ses_id = kim.group(1)
            satirlar.append({
                "kayit_no": ses_id, "gbif_key": x["key"], "tur": x.get("species") or x.get("scientificName", ""),
                "gbif_tur_key": x.get("speciesKey") or x.get("taxonKey", ""), "sinif": x.get("class", ""),
                "gozlemci": gozlemci,
                "lisans": lisans_tam(m["license"]), "lisans_url": m["license"],
                "inat_url": x.get("references", ""), "ses_url": m["identifier"], "ses_bicimi": m.get("format", ""),
                "tarih": (x.get("eventDate") or "")[:10], "ulke": x.get("countryCode", "")})
    satirlar.sort(key=lambda r: int(r["kayit_no"]))
    with open(BURADA / cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR)
        w.writeheader()
        w.writerows(satirlar)
    log(f"{cikti}: {len(satirlar)} ses dosyası, {len({r['gbif_key'] for r in satirlar})} gözlem, "
        f"{len({r['gbif_tur_key'] for r in satirlar})} tür, {len({kisi_anahtari(r['gozlemci']) for r in satirlar})} gözlemci")
    log(f"Alınmayan ses dosyaları: {dict(ret)}")


def secili_tur_anahtarlari(meta_dizini):
    """turler.csv'deki türlerin GBIF anahtarı -> bizim sınıf adımız."""
    f = BURADA / "turler.csv"
    if not f.exists():
        sys.exit("turler.csv yok; önce xc_indir.py sec.")
    with open(f, encoding="utf-8") as fh:
        return {gbif_tur_anahtari(r["tur"], meta_dizini / "gbif_tur"): r["tur"] for r in csv.DictReader(fh)}


def wav_yap(kaynak, hedef):
    tmp = hedef.with_name(hedef.stem + ".part.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(kaynak), "-ac", "1", "-ar", "32000",
                    "-sample_fmt", "s16", "-map_metadata", "-1", str(tmp)], check=True)
    tmp.rename(hedef)


def komut_indir(a):
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg bulunamadı (yalnız PC'de gerekir).")
    kok = veri_dizini(a.veri_dizini)
    ham, wav = kok / "inat" / "ham", kok / "inat" / "wav"
    ham.mkdir(parents=True, exist_ok=True)
    wav.mkdir(parents=True, exist_ok=True)
    with open(BURADA / KUMELER[a.kume][1], encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    if a.kume == "kusdisi":
        sinif = None
    else:
        sinif = secili_tur_anahtarlari(kok / "meta")
    sayac = collections.Counter()
    for r in satirlar:
        h = wav / f"inat{r['kayit_no']}.wav"
        if h.exists():
            sayac["var"] += 1
            continue
        uzanti = UZANTI.get(r["ses_bicimi"]) or Path(urllib.parse.urlparse(r["ses_url"]).path).suffix.lstrip(".") or "ses"
        k = ham / f"inat{r['kayit_no']}.{uzanti}"
        try:
            if not k.exists():
                veri = http_al(r["ses_url"], zaman_asimi=300)
                k.with_suffix(".part").write_bytes(veri)
                k.with_suffix(".part").rename(k)
            wav_yap(k, h)
            sayac["indi"] += 1
        except Exception as e:  # noqa: BLE001
            sayac["hata"] += 1
            log(f"  inat{r['kayit_no']}: {e}")
    log(f"Ses: {dict(sayac)} -> {wav}")

    # Atıflar: yalnız seçili türlerin kayıtları (kusdisi: tümü, sınıf kus_yok); diğer kümelerin satırları korunur.
    if sinif is None:
        test = satirlar
        etiket = {r["kayit_no"]: KUS_YOK for r in test}
    else:
        test = [r for r in satirlar if int(r["gbif_tur_key"]) in sinif]
        etiket = {r["kayit_no"]: sinif[int(r["gbif_tur_key"])] for r in test}
    kullanim = "egitim" if a.kume == "egitim" else "test"
    atif_yaz("inaturalist", [{
        "kaynak": "inaturalist", "kayit_no": r["kayit_no"], "tur": etiket[r["kayit_no"]],
        "kaydeden": r["gozlemci"], "lisans": r["lisans"], "url": r["inat_url"], "kullanim": kullanim} for r in test],
        koru=lambda r: not kume_satiri_mi(a.kume, r))
    log(f"Atıf ({a.kume}): {len(test)} kayıt, {len(set(etiket.values()))} sınıf")

    # Eğitimden ayrıklık denetimi: iNat gözlemcisi Xeno-canto eğitim kaydedenleriyle çakışıyor mu?
    xc = BURADA / "kayitlar.csv"
    if a.kume in ("test", "kusdisi") and xc.exists():
        with open(xc, encoding="utf-8") as f:
            xc_kisiler = {kisi_anahtari(p) for r in csv.DictReader(f)
                          for p in re.split(r"\s*(?:,|;|&|/)\s*", r["kaydeden"])}
        cakisan = sorted({r["gozlemci"] for r in test if kisi_anahtari(r["gozlemci"]) in xc_kisiler})
        log(f"Xeno-canto kaydedenleriyle ad çakışması: {len(cakisan)} gözlemci"
            + (" — bu kayıtları test setinden çıkarın ya da eğitim tarafında hariç tutun." if cakisan else ""))
    if sayac["hata"]:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri-dizini", help="ham veri dizini (repo dışında)")
    p.add_argument("--kume", choices=sorted(KUMELER), default="test",
                   help="test: Türkiye kuşları (varsayılan); kusdisi: Türkiye kuş dışı (kus_yok testi); egitim: komşu ülkeler")
    alt = p.add_subparsers(dest="komut", required=True)
    m = alt.add_parser("meta", help="GBIF'ten kayıt bilgileri")
    m.add_argument("--gozlem-lisansi-cc0-by", action="store_true",
                   help="GBIF'te gözlem lisansını da CC0/CC-BY ile sınırla (ses lisansı süzgeci her zaman uygulanır)")
    alt.add_parser("indir", help="sesleri indir, WAV'a çevir, atıf ekle")
    a = p.parse_args()
    {"meta": komut_meta, "indir": komut_indir}[a.komut](a)


if __name__ == "__main__":
    main()
