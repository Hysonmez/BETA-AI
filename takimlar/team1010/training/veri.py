"""Yalnız bu Zenodo sürümünün sabit takvimini ve son üç sütununu kullan."""

from collections import Counter
from datetime import date, datetime, timedelta
from hashlib import md5, sha256
from pathlib import Path

from src.tahmin import gecerli

MD5 = "4bd83b968232d6868c85d39cd6556d66"
SHA256 = "8acb2d683c9292cef1f2eea5f2f6e803d098bf5411c07d97f9a3fb331aa9fd0d"
BAS = datetime(2019, 12, 20, 17, 28, 41)
KAL = date(2019, 12, 29)
DOGRULAMA = date(2019, 12, 30)
TEST = date(2020, 1, 1)
SON = date(2020, 1, 3)
GUN = timedelta(days=1)
AYRIM = {"egitim": (BAS.date(), KAL), "kalibrasyon": (KAL, DOGRULAMA),
         "dogrulama": (DOGRULAMA, TEST)}


def dosya_bul(yol=None):
    if yol:
        return Path(yol)
    for dizin in (Path.home() / "Downloads", Path.cwd()):
        if (dizin / "processed-data.csv").is_file():
            return dizin / "processed-data.csv"
    raise FileNotFoundError("İndirilenler'de processed-data.csv bulunamadı. --veri ile yolu verin.")


def saat(satir):
    t = datetime.fromisoformat(satir.rsplit(b",", 1)[1].strip().decode("ascii"))
    if t.microsecond or t.tzinfo:
        raise ValueError("Beklenen: saniye çözünürlüğünde, saat dilimsiz time.")
    return t


def dogrula(yol):
    """Bütünlük ve zaman taraması. Burada sensör sütunlarını çözme."""
    m, s = md5(usedforsecurity=False), sha256()
    gunler, aralik = Counter(), Counter()
    onceki = None
    with yol.open("rb") as f:
        baslik = next(f)
        if baslik.strip().split(b",")[-3:] != [b"rh", b"temp", b"time"]:
            raise ValueError("Zenodo v1 sütunları bulunamadı.")
        m.update(baslik)
        s.update(baslik)
        for satir in f:
            m.update(satir)
            s.update(satir)
            t = saat(satir)
            gunler[t.date()] += 1
            if onceki is not None:
                aralik[int((t - onceki).total_seconds())] += 1
            onceki = t
    if (m.hexdigest(), s.hexdigest()) != (MD5, SHA256):
        raise ValueError("Dosya özeti Zenodo v1 ile eşleşmiyor. Deney durduruldu.")
    tam = [g for g, n in gunler.items() if n == 86400]
    if tam[-5:] != [KAL + i * GUN for i in range(5)]:
        raise ValueError("Son beş tam gün protokolle uyuşmuyor.")
    return {"satir": sum(gunler.values()), "tam_gun": len(tam), "aralik_sn": dict(aralik),
            "yinelenen": aralik[0], "bosluk": sum(n for d, n in aralik.items() if d > 1),
            "ters": sum(n for d, n in aralik.items() if d < 0), "md5": MD5, "sha256": SHA256}


def sinirlar(gun, bitis):
    ilk = BAS.hour * 3600 + BAS.minute * 60 + BAS.second if gun == BAS.date() else 0
    son = 86400 - (90 if gun + GUN == bitis and bitis != SON else 0)
    return ilk, son


def gun_oku(yol, baslangic, bitis):
    """Her takvim saniyesi tek bir hücre. Eksik veya çifte okuma None kalır."""
    gun = baslangic
    ilk, son = sinirlar(gun, bitis)
    dizi = [None] * (son - ilk)
    goruldu = bytearray(len(dizi))
    onceki = None
    with yol.open("rb") as f:
        next(f)
        for satir in f:
            t = saat(satir)
            if t.date() < baslangic:
                continue
            if onceki is not None and t < onceki:
                raise ValueError("Sırası bozuk zaman; satırlar yeniden sıralanmadı.")
            onceki = t
            while t.date() > gun:
                yield gun, ilk, dizi
                gun += GUN
                if gun >= bitis:
                    return
                ilk, son = sinirlar(gun, bitis)
                dizi = [None] * (son - ilk)
                goruldu = bytearray(len(dizi))
            i = t.hour * 3600 + t.minute * 60 + t.second - ilk
            if not 0 <= i < len(dizi):
                continue
            if goruldu[i]:
                dizi[i] = None
                continue
            goruldu[i] = 1
            _, rh, temp, _ = satir.rsplit(b",", 3)
            try:
                kayit = (float(temp), float(rh))
            except ValueError:
                continue
            if gecerli(kayit):
                dizi[i] = kayit
    yield gun, ilk, dizi


def pencereler(dizi, adim):
    for i in range(0, len(dizi) - 89, adim):
        blok = dizi[i:i + 90]
        if None in blok:
            continue
        yield i, blok[:60], tuple(rh for _, rh in blok[60:])


def bolum(yol, ad, sayac):
    """Geliştirme yolu test tarihini seçenek olarak kabul etmez."""
    adim = 5 if ad == "egitim" else 90
    for gun, ilk, dizi in gun_oku(yol, *AYRIM[ad]):
        sayac["eksik_saniye"] += dizi.count(None)
        sayac["aday"] += max(0, (len(dizi) - 90) // adim + 1)
        for i, gecmis, hedef in pencereler(dizi, adim):
            sayac["kullanilan"] += 1
            yield gun.isoformat(), ilk + i, gecmis, hedef
