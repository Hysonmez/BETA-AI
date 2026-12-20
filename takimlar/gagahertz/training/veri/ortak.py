"""Veri betiklerinin ortak yardımcıları (yalnız Python standart kütüphanesi)."""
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

BURADA = Path(__file__).resolve().parent
TAKIM = BURADA.parent.parent
ATIF = TAKIM / "docs" / "veri-atiflari.csv"
ATIF_ALANLARI = ["kaynak", "kayit_no", "tur", "kaydeden", "lisans", "url", "kullanim"]
UA = "veri-indir/1.0 (python-urllib)"

# İzin verilen lisans türleri (sırası tablolardaki sütun sırasıdır). ND (türetme yok) hiçbir yerde
# kullanılmaz: klip kesmek türetmedir. Repoya giren test klipleri de bu lisanslarla dağıtılır:
# yarışma ticari değildir (NC uygun), her klibin atfı ve lisansı docs/veri-atiflari.csv'dedir,
# SA klipler kendi lisanslarıyla kalır.
LISANS_TURLERI = ["CC0", "CC-BY", "CC-BY-SA", "CC-BY-NC", "CC-BY-NC-SA"]
TEST_LISANSLARI = set(LISANS_TURLERI)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def veri_dizini(arg=None):
    return Path(arg or os.environ.get("GAGAHERTZ_VERI") or Path.home() / ".cache/gagahertz/veri")


def lisans_turu(url):
    """Creative Commons adresinden lisans türü (sürümsüz); izin verilmeyen ya da bilinmeyen → None."""
    if not url:
        return None
    if "publicdomain/zero" in url:
        return "CC0"
    m = re.search(r"/licenses/([a-z-]+)/", url)
    if not m:
        return None
    tur = "CC-" + m.group(1).upper()
    return tur if tur in LISANS_TURLERI else None


def lisans_tam(url):
    """Sürümlü kısa ad (ör. CC-BY-NC-SA-4.0); CC0 için CC0."""
    tur = lisans_turu(url)
    m = re.search(r"/(?:licenses/[a-z-]+|publicdomain/zero)/([0-9.]+)/", url or "")
    return f"{tur}-{m.group(1)}" if tur and tur != "CC0" and m else tur


def kisi_anahtari(ad):
    """Kelime sırası, büyük/küçük harf ve ayraçlardan bağımsız kişi anahtarı."""
    return " ".join(sorted(re.sub(r"[\s_.-]+", " ", ad or "").casefold().split()))


def http_al(url, deneme=5, zaman_asimi=120):
    son = None
    for i in range(deneme):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=zaman_asimi) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            son = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 403, 404, 410):
                break
            time.sleep(2 ** i)
    if isinstance(son, urllib.error.HTTPError) and son.code in (404, 410):
        raise FileNotFoundError(str(son.code))
    # Adres anahtar içerebilir: mesajda yalnız hata türü ve kodu.
    raise RuntimeError(f"istek başarısız: {type(son).__name__}: {getattr(son, 'code', '')} {getattr(son, 'reason', son)}")


def json_onbellekli(url, dosya, bekle=1.0):
    """URL'nin JSON yanıtını dosyaya önbellekler (yarıda kalmaya dayanıklı)."""
    dosya = Path(dosya)
    if not dosya.exists():
        veri = json.loads(http_al(url))
        dosya.parent.mkdir(parents=True, exist_ok=True)
        tmp = dosya.with_suffix(".part")
        tmp.write_text(json.dumps(veri, ensure_ascii=False))
        tmp.rename(dosya)
        time.sleep(bekle)
    return json.loads(dosya.read_text())


def gbif_tur_anahtari(ad, onbellek):
    """Bilimsel adı GBIF omurga taksonomisindeki kabul edilen tür anahtarına eşler (önbellekli).

    Xeno-canto ve iNaturalist farklı taksonomi kullanabilir (ör. Curruca/Sylvia communis); ikisi de
    GBIF'in kabul edilen anahtarına indirgenerek karşılaştırılır.
    """
    # kingdom=Animalia: aynı adlı bitki cinsleriyle karışmasın (ör. Chloris chloris; yalnız class=Aves
    # ile GBIF "Multiple equal matches" döndürüyor).
    q = urllib.parse.urlencode({"name": ad, "kingdom": "Animalia", "class": "Aves", "strict": "true"})
    d = json_onbellekli(f"https://api.gbif.org/v1/species/match?{q}",
                        Path(onbellek) / f"{re.sub(r'[^a-z0-9]+', '_', ad.lower())}_a.json", bekle=0.2)
    if d.get("matchType") == "NONE":
        return None
    if d.get("rank") in ("SUBSPECIES", "VARIETY"):
        return d.get("speciesKey")
    return d.get("acceptedUsageKey") or d.get("speciesKey") or d.get("usageKey")


def atif_yaz(kaynak, satirlar, koru=lambda r: False):
    """docs/veri-atiflari.csv'de verilen kaynağın satırlarını yenileriyle değiştirir; diğer
    kaynakların satırları (ve koru(r) doğru olanlar) olduğu gibi kalır."""
    eski = []
    if ATIF.exists():
        with open(ATIF, encoding="utf-8") as f:
            eski = [r for r in csv.DictReader(f) if r.get("kaynak") != kaynak or koru(r)]
    with open(ATIF, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ATIF_ALANLARI)
        w.writeheader()
        w.writerows(eski)
        w.writerows(satirlar)
