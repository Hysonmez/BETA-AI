#!/usr/bin/env python3
"""Xeno-canto'dan açık lisanslı (yalnız CC0 ve CC-BY) kuş kayıtlarını seçer ve indirir.

Adımlar (her biri önbellekli, yarıda kalırsa aynı komutla kaldığı yerden devam eder):

  meta   API v3'ten kayıt bilgilerini (JSON) çeker: Türkiye kuş kayıtları (tür listesi için),
         Avrupa/Asya/Afrika'daki CC0 + CC-BY kuş kayıtları ve "kuş yok" sınıfı için dünya genelindeki
         CC0 + CC-BY çekirge, kurbağa, yarasa ve kara memelisi kayıtları.
  sec    Türkiye'de kaydı olan türlerden, yeterli açık lisanslı kaydı ve kaydedeni olanları seçer;
         training/veri/turler.csv ve training/veri/kayitlar.csv dosyalarını yazar.
  indir  kayitlar.csv'deki sesleri veri dizinine indirir (ham ses repoya girmez).

Anahtar XC_API_KEY ortam değişkeninden okunur; hiçbir yere yazılmaz, loglanmaz.
Veri dizini: --veri-dizini, yoksa GAGAHERTZ_VERI, yoksa ~/.cache/gagahertz/veri.

Örnek:
  python3 training/veri/xc_indir.py meta
  python3 training/veri/xc_indir.py sec --tur-sayisi 50
  python3 training/veri/xc_indir.py indir
"""
import argparse
import collections
import concurrent.futures
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://xeno-canto.org/api/3/recordings"
ALANLAR = ("europe", "asia", "africa")
LISANS_ETIKETLERI = ("pd", "by")  # pd = CC0, by = CC-BY
TR_SORGUSU = "grp:birds cnt:turkey"
UA = "xc-indir/1.0 (python-urllib)"
BURADA = Path(__file__).resolve().parent
HARIC = BURADA / "haric.txt"  # sunucuda artık bulunmayan (404) kayıtlar; sec bunları atlar
# "Kuş yok" sınıfı için kuş olmayan doğa sesleri (dünya geneli; soundscape'ler kuş içerdiği için alınmaz).
KUS_DISI_GRUPLAR = ("grasshoppers", "frogs", "bats", '"land mammals"')
KUS_YOK = "kus_yok"
KALITELER = {"A", "B", "C", "D"}  # E (en kötü) ve derecelendirilmemiş kayıtlar alınmaz

KAYIT_ALANLARI = ["xc_no", "tur", "grup", "kaynak_tur", "ingilizce_ad", "kaydeden", "kaydeden_anahtari", "lisans",
                  "lisans_url", "url", "dosya_url", "uzunluk_sn", "kalite", "yuklenme", "kayit_tarihi",
                  "ulke", "ornekleme_hz", "arka_plan_turleri"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def veri_dizini(arg):
    return Path(arg or os.environ.get("GAGAHERTZ_VERI") or Path.home() / ".cache/gagahertz/veri")


def api_anahtari():
    k = os.environ.get("XC_API_KEY", "").strip()
    if not k:
        sys.exit("XC_API_KEY ortam değişkeni tanımlı değil (https://xeno-canto.org/account).")
    return k


def http_al(url, deneme=5, zaman_asimi=120):
    son = None
    for i in range(deneme):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=zaman_asimi) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            son = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 403, 404):
                break
            time.sleep(2 ** i)
    # Hata mesajında anahtar görünmesin diye adresi değil yalnız hatayı yaz.
    if isinstance(son, urllib.error.HTTPError) and son.code == 404:
        raise FileNotFoundError("404")
    raise RuntimeError(f"istek başarısız: {type(son).__name__}: {getattr(son, 'code', '')} {getattr(son, 'reason', son)}")


def sorgu_adi(sorgu):
    return re.sub(r"[^a-z0-9]+", "_", sorgu.lower()).strip("_")


def sorgu_cek(sorgu, dizin, anahtar):
    """Sorgunun tüm sayfalarını dizin/<ad>_pN.json olarak önbelleğe alır."""
    ad = sorgu_adi(sorgu)
    dizin.mkdir(parents=True, exist_ok=True)
    sayfa, toplam = 1, 1
    while sayfa <= toplam:
        f = dizin / f"{ad}_p{sayfa}.json"
        if not f.exists():
            q = urllib.parse.urlencode({"query": sorgu, "page": sayfa, "key": anahtar})
            veri = json.loads(http_al(f"{API}?{q}"))
            if "error" in veri:
                raise RuntimeError(f"API hatası ({sorgu}): {veri.get('message')}")
            tmp = f.with_suffix(".part")
            tmp.write_text(json.dumps(veri, ensure_ascii=False))
            tmp.rename(f)
            time.sleep(1)
        toplam = max(1, int(json.loads(f.read_text())["numPages"]))
        sayfa += 1
    log(f"  {sorgu}: {toplam} sayfa")
    return ad


def sorgu_kayitlari(dizin, ad):
    kayitlar = {}
    for f in sorted(dizin.glob(f"{ad}_p*.json")):
        for x in json.loads(f.read_text())["recordings"]:
            kayitlar[x["id"]] = x
    return list(kayitlar.values())


def acik_sorgular():
    return [f"grp:birds area:{a} lic:{l}" for a in ALANLAR for l in LISANS_ETIKETLERI]


def kus_disi_sorgular():
    return [f"grp:{g} lic:{l}" for g in KUS_DISI_GRUPLAR for l in LISANS_ETIKETLERI]


def lisans_kisa(url):
    if "publicdomain/zero" in url:
        return "CC0"
    m = re.search(r"/licenses/by/([0-9.]+)/", url)
    return f"CC-BY-{m.group(1)}" if m else None


def kaydeden_anahtari(ad):
    """Aynı kişinin farklı yazımlarını birleştirir (ör. 'Ad Soyad' / 'Ad_Soyad')."""
    return re.sub(r"[\s_.-]+", " ", ad).strip().casefold()


def uzunluk_sn(s):
    sn = 0
    for p in s.split(":"):
        sn = sn * 60 + int(p)
    return sn


def tur_adi(x):
    return f"{x['gen']} {x['sp']}"


def uygun_mu(x):
    return (bool(x.get("file")) and lisans_kisa(x["lic"]) is not None
            and x.get("method") == "field recording" and x.get("q") in KALITELER
            and x.get("sp") not in ("mystery", "") and x.get("gen") != "Sonus")


def komut_meta(a):
    anahtar = api_anahtari()
    d = veri_dizini(a.veri_dizini) / "meta"
    log("Kayıt bilgileri çekiliyor:")
    for s in [TR_SORGUSU] + acik_sorgular() + kus_disi_sorgular():
        sorgu_cek(s, d, anahtar)


def haric_kayitlar():
    if not HARIC.exists():
        return set()
    return {s.split("#")[0].strip() for s in HARIC.read_text().splitlines()} - {""}


def komut_sec(a):
    d = veri_dizini(a.veri_dizini) / "meta"
    haric = haric_kayitlar()
    tr = sorgu_kayitlari(d, sorgu_adi(TR_SORGUSU))
    if not tr:
        sys.exit("Önce 'meta' adımını çalıştırın.")
    tr_sayim = collections.Counter(tur_adi(x) for x in tr)
    acik = {}
    for s in acik_sorgular():
        for x in sorgu_kayitlari(d, sorgu_adi(s)):
            acik[x["id"]] = x
    adaylar = [x for x in acik.values() if uygun_mu(x) and tur_adi(x) in tr_sayim and x["id"] not in haric]

    gruplar = collections.defaultdict(list)
    for x in adaylar:
        gruplar[tur_adi(x)].append(x)
    satirlar = []
    for tur, kl in gruplar.items():
        kaydedenler = {kaydeden_anahtari(x["rec"]) for x in kl}
        if len(kl) >= a.en_az_kayit and len(kaydedenler) >= a.en_az_kaydeden:
            satirlar.append({
                "tur": tur, "ingilizce_ad": kl[0]["en"], "kayit": len(kl), "kaydeden": len(kaydedenler),
                "dakika": round(sum(uzunluk_sn(x["length"]) for x in kl) / 60, 1),
                "eylul2025_sonrasi": sum(x["uploaded"] >= a.test_tarihi for x in kl),
                "tr_xc_kayit": tr_sayim[tur]})
    # Önce kaydeden çeşitliliği (genelleme ve grup bölme için), sonra kayıt sayısı.
    satirlar.sort(key=lambda r: (-r["kaydeden"], -r["kayit"], r["tur"]))
    log(f"Ölçütü sağlayan tür: {len(satirlar)}; seçilen: {min(len(satirlar), a.tur_sayisi)}")
    satirlar = sorted(satirlar[:a.tur_sayisi], key=lambda r: r["tur"])
    secili = {r["tur"] for r in satirlar}

    with open(BURADA / "turler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    kayitlar = [x for x in adaylar if tur_adi(x) in secili]
    # Kuş dışı kayıtlar: arka planında başka tür (kuş olabilir) işaretli olanlar alınmaz.
    kus_disi = {}
    for s in kus_disi_sorgular():
        for x in sorgu_kayitlari(d, sorgu_adi(s)):
            if (x.get("file") and lisans_kisa(x["lic"]) and not x.get("also") and x.get("grp") != "birds"
                    and uzunluk_sn(x["length"]) <= a.kus_disi_en_uzun_sn and x["id"] not in haric):
                kus_disi[x["id"]] = x
    kayitlar = sorted(kayitlar + list(kus_disi.values()), key=lambda x: int(x["id"]))
    with open(BURADA / "kayitlar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KAYIT_ALANLARI)
        w.writeheader()
        for x in kayitlar:
            w.writerow({
                "xc_no": x["id"], "tur": tur_adi(x) if x["grp"] == "birds" else KUS_YOK,
                "grup": x["grp"], "kaynak_tur": tur_adi(x), "ingilizce_ad": x["en"], "kaydeden": x["rec"],
                "kaydeden_anahtari": kaydeden_anahtari(x["rec"]), "lisans": lisans_kisa(x["lic"]),
                "lisans_url": x["lic"], "url": f"https://xeno-canto.org/{x['id']}", "dosya_url": x["file"],
                "uzunluk_sn": uzunluk_sn(x["length"]), "kalite": x["q"], "yuklenme": x["uploaded"],
                "kayit_tarihi": x["date"], "ulke": x["cnt"], "ornekleme_hz": x["smp"],
                "arka_plan_turleri": ";".join(x.get("also") or [])})
    sure = sum(uzunluk_sn(x["length"]) for x in kayitlar) / 3600
    log(f"turler.csv: {len(satirlar)} tür; kayitlar.csv: {len(kayitlar)} kayıt "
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
    sayac = collections.Counter()
    yok = []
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
            if i % 100 == 0 or i == len(satirlar):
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
    alt.add_parser("meta", help="kayıt bilgilerini çek")
    s = alt.add_parser("sec", help="türleri ve kayıtları seç")
    s.add_argument("--tur-sayisi", type=int, default=50)
    s.add_argument("--en-az-kayit", type=int, default=15)
    s.add_argument("--en-az-kaydeden", type=int, default=3)
    s.add_argument("--kus-disi-en-uzun-sn", type=int, default=600,
                   help="bundan uzun kuş dışı kayıtlar alınmaz (ör. saatlerce süren yarasa kaydı)")
    s.add_argument("--test-tarihi", default="2025-09-01",
                   help="bu tarihten sonra yüklenen kayıtlar test için tercih edilir (Perch 2.0 sonrası)")
    i = alt.add_parser("indir", help="sesleri indir")
    i.add_argument("--paralel", type=int, default=3)
    a = p.parse_args()
    {"meta": komut_meta, "sec": komut_sec, "indir": komut_indir}[a.komut](a)


if __name__ == "__main__":
    main()
