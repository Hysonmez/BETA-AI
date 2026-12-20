"""Kontrollü gizleme: t anında çıkarım; sonraki 30 okuma yalnız karşılaştırma için."""

import argparse
from collections import deque
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from select import select
import sys
from time import sleep

from src.akis import trend30, uyarilari_acikla
from src.izleme import Olcum, Okuyucu, paket_oku, sabitle
from src.kaynak import Dosya, Hdc2010

TSI = timezone(timedelta(hours=3))
RAKAM = {
    "0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711",
    "5": "74717", "6": "74757", "7": "71111", "8": "75757", "9": "75717", ".": "00002",
}


class YapayTest:
    kaynak = "YAPAY TEST • SENSÖR YOK"
    kart = "birim testi"

    def __init__(self):
        self.an = iter(range(90))

    def oku(self):
        sn = next(self.an)
        return Olcum(sn, 21.0, 60.0 + abs(sn % 40 - 20) / 20)


def buyuk(rh):
    sayi = f"{rh:.2f}"
    return "\n".join("  " + "  ".join(
        "".join("█" if int(RAKAM[c][i]) & bit else " " for bit in (4, 2, 1))
        for c in sayi) for i in range(5))


def cizgi(degerler, alt, ust):
    return "".join("▁▂▃▄▅▆▇█"[round(7 * (v - alt) / (ust - alt)) if ust > alt else 3]
                   for v in degerler)


def saat(sn, canli):
    if canli:
        return datetime.fromtimestamp(sn, TSI).strftime("%H:%M:%S TSİ")
    return f"{sn:03} s"


def hata_metni(deger):
    return "<0.0001" if 0 < deger < 0.0001 else f"{deger:.4f}"


def ekrana(*satirlar):
    if sys.stdout.isatty():
        print("\033[2J\033[H\033[1m" + satirlar[0] + "\033[0m")
    else:
        print(satirlar[0])
    print(*satirlar[1:], sep="\n", flush=True)


def girdiyi_temizle():
    # Canlı mod yalnız Linux terminalinde. HAZIR öncesinde yazılanı kullanma.
    import termios
    try:
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except termios.error as hata:
        raise OSError("Canlı terminal girişi hazırlanamadı.") from hata


def enter():
    if not select([sys.stdin], [], [], 0)[0]:
        return False
    satir = sys.stdin.readline()
    if not satir:
        raise EOFError("Terminal girişi kapandı.")
    return satir in ("\n", "\r\n")


def gorunen(sabit, an, olcum=None):
    """Kesinti anında gerçek değer iletme. Sonradan da tahmini ölçüm diye döndürme."""
    if olcum is not None:
        if olcum.saniye != an:
            raise ValueError("Ölçüm saati uyuşmuyor.")
        return "gerçek", olcum.rh
    tahmin = sabit.deger(an)
    return ("tahmin", tahmin) if tahmin is not None else ("bilinmiyor", None)


def yaz(yol, kaynak, sabit, sakli, *, trend, mesajlar):
    """Yalnız deney sonunda ve kullanıcı çıktı yolu seçmişse yaz."""
    with yol.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kaynak", "t", "saniye", "durum", "rh", "alt", "ust", "son_referans",
                    "trend30", "uyari"])
        durum = "yapay" if kaynak == YapayTest.kaynak else "gerçek"
        w.writerow([kaynak, sabit.t, sabit.t, durum, sabit.son, "", "", "", "", ""])
        for h in range(1, 31):
            an = sabit.t + h
            tur, v = gorunen(sabit, an)
            w.writerow([kaynak, sabit.t, an, tur, v, *sabit.araliklar[h-1], sabit.son,
                        trend if h == 30 else "", " / ".join(mesajlar)])
            o = sakli.get(an)
            w.writerow([kaynak, sabit.t, an, durum if o else "bilinmiyor",
                        o.rh if o else "", "", "", "", "", ""])


def demo(k: Okuyucu, paket, hizli=False, cikti=None, panel=False):
    canli = isinstance(k, Hdc2010)
    baslik = f"KAYIP PENCERE  |  {k.kaynak}  |  {k.kart}"
    gecmis = deque(maxlen=60)
    ekran = None
    if panel:
        from src.panel import Panel
        ekran = Panel(k.kaynak, k.kart, buyuk, hata_metni)
    goster = ekran.yedek if ekran else ekrana

    def oku():
        if not canli and not hizli:
            sleep(1)
        return k.oku()

    while True:
        o = oku()
        if gecmis and o.saniye != gecmis[-1].saniye + 1:
            raise ValueError("Ön veride boşluk veya yinelenen saniye; tahmin yok.")
        if canli and len(gecmis) == 59:
            girdiyi_temizle()
        gecmis.append(o)
        hazir = len(gecmis) == 60
        if not hizli and not (ekran and ekran.hazirlik(gecmis, saat(o.saniye, canli), canli, cizgi)):
            goster(baslik, f"{saat(o.saniye, canli)}  |  {o.temp:.2f} °C  |  ÖLÇÜM %RH",
                   f"{o.rh:.2f} %RH" if panel else buyuk(o.rh), f"Geçmiş: {len(gecmis)}/60 • 1 Hz",
                   "HAZIR • 30 s kontrollü gizleme için yalnız ENTER" if hazir and canli
                   else "Sıcaklık ve bağıl nem toplanıyor.")
        if hazir and (not canli or enter()):
            break

    # Beklerken kayan geçmiş; Enter'dan sonra yalnız bu çağrı tahmin üretir.
    g = tuple(gecmis)
    s = sabitle(g, paket)
    trend = trend30(g)
    mesajlar = tuple(uyarilari_acikla(g, s, paket, canli))
    alt, ust = s.araliklar[-1]
    sabit = [
        f"t: {saat(s.t, canli)}  |  SON ÖLÇÜM {s.son:.4f} %RH  •  {o.temp:.2f} °C",
        f"t+30: {saat(s.t + 30, canli)}  |  SABİT TAHMİN {s.rh30:.4f} %RH",
        # Panelin metin yedeğinde aynı tahmini beş satırda tekrar etme.
        *([] if panel else [buyuk(s.rh30)]),
        f"Deneysel aralık {alt:.3f} – {ust:.3f}   |   +30 trend {trend:.4f} %RH",
        *("UYARI • " + u for u in mesajlar),
    ]
    sakli = {}
    try:
        for h in range(1, 31):
            if (not hizli or h == 1) and not (ekran and ekran.gizleme(
                    s, trend, mesajlar, h, saat(s.t, canli), saat(s.t + 30, canli))):
                goster(baslik, "KONTROLLÜ GİZLEME  |  Sonraki okumalar karşılaştırma için saklı",
                       *sabit, f"Kalan: {31-h:02} s  |  +{h:02} s TAHMİN {s.deger(s.t+h):.4f} %RH",
                       "Ölçümler ve üç mutlak hata süre sonunda açılacak.")
            gercek = oku()
            if gercek.saniye != s.t + h:
                raise ValueError("Karşılaştırma saati atlandı; yerine değer konulmadı.")
            sakli[gercek.saniye] = gercek
    finally:
        if cikti:
            yaz(cikti, k.kaynak, s, sakli, trend=trend, mesajlar=mesajlar)

    model_hata, son_hata = s.karsilastir(gercek)
    olculen = tuple(v.rh for v in sakli.values())
    en_az, en_cok = min(olculen + s.egri), max(olculen + s.egri)
    zaman = []
    if canli:
        zaman.append(f"Okuma aralığı {k.en_kisa:.3f}–{k.en_uzun:.3f} s"
                     f"  |  En büyük saat sapması {k.en_buyuk_sapma*1000:.1f} ms")
    tur = "YAPAY" if isinstance(k, YapayTest) else "GERÇEK"
    if ekran:
        hatalar = (model_hata, son_hata, abs(trend - gercek.rh))
        grafikler = [
            f"1–30 s   Ortak ölçek {en_az:.3f} – {en_cok:.3f} %RH",
            f"{tur:<8}" + cizgi(olculen, en_az, en_cok),
            "TAHMİN  " + cizgi(s.egri, en_az, en_cok),
        ]
        if not ekran.sonuc(s, trend, mesajlar, gercek.rh, hatalar, tur, grafikler,
                           zaman, saat(s.t + 30, canli)):
            ekran.kisa_sonuc(sabit, gercek.rh, hatalar, tur, zaman)
        return s, sakli
    ekrana(baslik, "KONTROLLÜ GİZLEME BİTTİ • 30 karşılaştırma değeri açıldı", *sabit,
           f"+30 {tur} ({k.kaynak})  {gercek.rh:.4f} %RH",
           f"Mutlak hata (puan) • MODEL {hata_metni(model_hata)}  |  SON {hata_metni(son_hata)}"
           f"  |  TREND {hata_metni(abs(trend - gercek.rh))}",
           f"1–30 s  •  Ortak ölçek {en_az:.3f} – {en_cok:.3f} %RH",
           f"{tur:<8}" + cizgi(olculen, en_az, en_cok),
           "TAHMİN  " + cizgi(s.egri, en_az, en_cok),
           "Tahmin ufku: 30 s. Gerçek okuma hatasında bu deney durur.", *zaman)
    return s, sakli


def main():
    p = argparse.ArgumentParser(description=__doc__)
    grup = p.add_mutually_exclusive_group(required=True)
    grup.add_argument("--canli", action="store_true", help="Yalnız O1 ve gerçek HDC2010")
    grup.add_argument("--dosya", type=Path, help="90 ardışık satır: saniye,temp,rh")
    grup.add_argument("--yapay-test", action="store_true", help="Sadece küçük işlev testi")
    p.add_argument("--hizli", action="store_true", help="Dosyada/testte saniye bekleme")
    p.add_argument("--panel", action="store_true", help="İsteğe bağlı renkli terminal görünümü")
    p.add_argument("--cikti", type=Path, help="İsteğe bağlı yeni CSV; depo dışına yazın")
    a = p.parse_args()
    if a.canli and a.hizli:
        p.error("Canlı okumada hızlandırma kapalı.")
    takim = Path(__file__).resolve().parent
    kok = takim.parents[1] if takim.parent.name == "takimlar" else takim
    if a.cikti and (a.cikti.exists() or a.cikti.resolve().is_relative_to(kok)):
        p.error("Depo dışında, mevcut olmayan bir CSV adı seçin.")
    try:
        paket = paket_oku()
        if a.dosya:
            with a.dosya.open(encoding="utf-8", newline="") as f:
                demo(Dosya(f), paket, a.hizli, a.cikti, panel=a.panel)
        elif a.canli:
            k = Hdc2010()
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise OSError("Canlı gösterim için etkileşimli bir terminal gerekli.")
            demo(k, paket, cikti=a.cikti, panel=a.panel)
            # Ekran kaydı sürerken kabuk isteminde hesap adı görünmesin.
            print("Sonuç ekranda. Çıkmak için Enter.", flush=True)
            sys.stdin.readline()
        else:
            demo(YapayTest(), paket, a.hizli, a.cikti, panel=a.panel)
    except (OSError, ValueError, EOFError, csv.Error) as hata:
        p.exit(1, f"HATA • BİLİNMİYOR: {hata}\nGeçerli karşılaştırma yok. Kaynak değiştirilmedi.\n")


if __name__ == "__main__":
    main()
