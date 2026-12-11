#!/usr/bin/env python3
"""iNaturalist Türkiye kuş sesi gözlemlerinden TEST verisi (GBIF occurrence API, anahtarsız).

Hiçbir iNaturalist kaydı eğitime girmez: bu betiğin çıktıları yalnız test setini kurmak için
kullanılır; xc_indir.py / bol.py / eğitim betikleri bunları okumaz (xc_indir.py yalnız tür başına
sayıyı tabloya yazar).

Sorgu: country=TR, mediaType=Sound, datasetKey=50c9509d-... (iNaturalist Research-grade
Observations), classKey=212 (Aves), license=CC0_1_0 ve CC_BY_4_0.
DİKKAT: GBIF'teki 'license' GÖZLEMİN lisansıdır; ses dosyasının lisansı ayrıdır ve çoğu zaman
farklıdır (ör. gözlem CC-BY, ses CC-BY-NC-ND). Bu yüzden her ses dosyası ayrıca kendi lisansına
göre süzülür: yalnız CC0 ve CC-BY sesler alınır (repoya klip olarak girecekleri için).
Kesin konum (koordinat) hiçbir çıktıya yazılmaz.

Adımlar:
  meta   GBIF sayfalarını önbelleğe alır, training/veri/inat_kayitlar.csv yazar (tüm türler).
  indir  Sesleri indirir, 32 kHz mono 16-bit WAV'a çevirir (ffmpeg, yalnız PC'de) ve seçili türlerin
         (turler.csv) kayıtlarını docs/veri-atiflari.csv'ye 'test' olarak ekler.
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
SORGU = {"country": "TR", "mediaType": "Sound", "datasetKey": "50c9509d-22c7-4a22-a47d-8c48425ef4a7",
         "classKey": "212"}
GOZLEM_LISANSLARI = ["CC0_1_0", "CC_BY_4_0"]
SAYFA = 300
UZANTI = {"audio/mpeg": "mp3", "audio/vnd.wave": "wav", "audio/wav": "wav", "audio/x-wav": "wav",
          "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/ogg": "ogg", "audio/flac": "flac"}
ALANLAR = ["kayit_no", "gbif_key", "tur", "gbif_tur_key", "gozlemci", "lisans", "lisans_url", "inat_url",
           "ses_url", "ses_bicimi", "tarih"]


def komut_meta(a):
    d = veri_dizini(a.veri_dizini) / "inat" / "meta"
    params = list(SORGU.items())
    if not a.gozlem_lisansi_filtresiz:
        params += [("license", l) for l in GOZLEM_LISANSLARI]
    ad = "tum" if a.gozlem_lisansi_filtresiz else "cc0_by"
    gozlemler, ofset = {}, 0
    while True:
        q = urllib.parse.urlencode(params + [("limit", SAYFA), ("offset", ofset)])
        veri = json_onbellekli(f"{GBIF}?{q}", d / f"{ad}_o{ofset}.json")
        for x in veri["results"]:
            gozlemler[x["key"]] = x
        if veri["endOfRecords"] or not veri["results"]:
            break
        ofset += SAYFA
    log(f"GBIF: {len(gozlemler)} gözlem (bildirilen toplam {veri['count']})")

    satirlar, ret = [], collections.Counter()
    for x in gozlemler.values():
        for m in x.get("media", []):
            if m.get("type") != "Sound":
                continue
            if lisans_turu(m.get("license")) not in TEST_LISANSLARI:
                ret[f"ses lisansı {lisans_tam(m.get('license')) or m.get('license')}"] += 1
                continue
            if not x.get("speciesKey"):
                ret["tür düzeyinde tanımlanmamış"] += 1
                continue
            ses_id = (m.get("references") or "").rstrip("/").rsplit("/", 1)[-1]
            satirlar.append({
                "kayit_no": ses_id, "gbif_key": x["key"], "tur": x["species"], "gbif_tur_key": x["speciesKey"],
                "gozlemci": m.get("creator") or m.get("rightsHolder") or x.get("recordedBy", ""),
                "lisans": lisans_tam(m["license"]), "lisans_url": m["license"],
                "inat_url": x.get("references", ""), "ses_url": m["identifier"], "ses_bicimi": m.get("format", ""),
                "tarih": (x.get("eventDate") or "")[:10]})
    satirlar.sort(key=lambda r: int(r["kayit_no"]))
    with open(BURADA / "inat_kayitlar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR)
        w.writeheader()
        w.writerows(satirlar)
    log(f"inat_kayitlar.csv: {len(satirlar)} ses dosyası, {len({r['gbif_key'] for r in satirlar})} gözlem, "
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
    with open(BURADA / "inat_kayitlar.csv", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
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

    # Atıflar: yalnız seçili türlerin (test setine aday) kayıtları.
    test = [r for r in satirlar if int(r["gbif_tur_key"]) in sinif]
    atif_yaz("inaturalist", [{
        "kaynak": "inaturalist", "kayit_no": r["kayit_no"], "tur": sinif[int(r["gbif_tur_key"])],
        "kaydeden": r["gozlemci"], "lisans": r["lisans"], "url": r["inat_url"], "kullanim": "test"} for r in test])
    log(f"Atıf: {len(test)} kayıt (seçili {len(set(sinif.values()))} türün {len({r['gbif_tur_key'] for r in test})}'i)")

    # Eğitimden ayrıklık denetimi: iNat gözlemcisi Xeno-canto eğitim kaydedenleriyle çakışıyor mu?
    xc = BURADA / "kayitlar.csv"
    if xc.exists():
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
    alt = p.add_subparsers(dest="komut", required=True)
    m = alt.add_parser("meta", help="GBIF'ten kayıt bilgileri")
    m.add_argument("--gozlem-lisansi-filtresiz", action="store_true",
                   help="GBIF gözlem lisansı filtresini kaldır (ses lisansı süzgeci yine uygulanır)")
    alt.add_parser("indir", help="sesleri indir, WAV'a çevir, atıf ekle")
    a = p.parse_args()
    {"meta": komut_meta, "indir": komut_indir}[a.komut](a)


if __name__ == "__main__":
    main()
