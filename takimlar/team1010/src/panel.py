"""İsteğe bağlı terminal görünümü. Algılayıcıyı okumaz ve tahmin üretmez."""

import os
import re
import shutil
import sys
from textwrap import wrap


TURKUAZ = "100;226;208"
MAVI = "146;183;255"
BEYAZ = "242;246;252"
GRI = "177;192;211"
CIZGI = "85;105;127"
SARI = "255;201;116"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def boy(metin):
    return len(ANSI.sub("", metin))


class Panel:
    """İçerik sığmazsa o kare için kısa metin görünümüne geçer."""

    def __init__(self, kaynak, kart, buyuk, hata_metni):
        self.kaynak = kaynak
        self.kart = kart
        self.buyuk = buyuk
        self.hata = hata_metni
        self.renkli = "NO_COLOR" not in os.environ
        self.terminal = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"

    def yedek(self, *satirlar):
        if self.terminal:
            print("\033[2J\033[H", end="")
        print(*satirlar, sep="\n", flush=True)

    def kisa_sonuc(self, sabit, gercek, hatalar, tur, zaman):
        # Dar ekranda grafik yerine kaynağa, üç hataya ve tüm uyarılara yer ayır.
        model, son, trend = map(self.hata, hatalar)
        self.yedek(
            f"{self.kaynak} | {self.kart}", "KAYIP PENCERE | KONTROLLÜ GİZLEME BİTTİ",
            *sabit, f"+30 {tur}  {gercek:.4f} %RH",
            f"Mutlak hata: MODEL {model}  SON {son}  TREND {trend} puan",
            "Tahmin ufku: 30 s. Gerçek okuma hatasında demo durur.", *zaman)

    def renk(self, metin, renk, kalin=False):
        if not self.renkli:
            return metin
        kip = "1;" if kalin else ""
        return f"\033[{kip}38;2;{renk}m{metin}\033[0m"

    def iki(self, sol, sag):
        return sol + " " * max(1, self.en - boy(sol) - boy(sag)) + sag

    def baslat(self, durum, renk):
        if not self.terminal:
            return False
        sutun, satir = shutil.get_terminal_size(fallback=(0, 0))
        if sutun < 80 or satir < 24:
            return False
        self.en = min(sutun - 4, 108)
        self.sol = " " * ((sutun - self.en) // 2)
        self.yuk = satir
        r = self.renk
        self.cizgi = r("─" * self.en, CIZGI)
        self.satir = [
            self.iki(r("KAYIP PENCERE", BEYAZ, True) + r("  /  Team1010", GRI),
                     r(durum, renk, True)),
            self.iki(r(self.kaynak, TURKUAZ, True), r(self.kart, GRI)),
            self.cizgi,
        ]
        return True

    def yan_yana(self, sol, sag):
        return sol + " " * max(1, self.en // 2 - boy(sol)) + sag

    def degerler(self, ad1, v1, ad2, v2, renk2=MAVI):
        r = self.renk
        self.satir.append(self.yan_yana(r(ad1, TURKUAZ, True), r(ad2, renk2, True)))
        # Geçerli -0.0 değerinin işaretini yalnızca rakamları çizerken kaldır.
        for a, b in zip(self.buyuk(v1 or 0.0).splitlines(), self.buyuk(v2 or 0.0).splitlines()):
            self.satir.append(self.yan_yana(r(a, TURKUAZ), r(b, renk2)))

    def yaz(self, mesajlar=()):
        for mesaj in mesajlar:
            for s in wrap("UYARI  " + mesaj, self.en, subsequent_indent="       "):
                self.satir.append(self.renk(s, SARI))
        # Çıkış istemi ve imleç için iki satır ayır. Uzun uyarıları kesme.
        if len(self.satir) > self.yuk - 2 or any(boy(s) > self.en for s in self.satir):
            return False
        govde = "\r\n".join(self.sol + s + "\033[K" for s in self.satir)
        sys.stdout.write("\033[H" + govde + "\033[J\r\n")
        sys.stdout.flush()
        return True

    def hazirlik(self, gecmis, zaman, canli, cizgi):
        n = len(gecmis)
        if not self.baslat("01 / 03   HAZIR" if n == 60 else "01 / 03   VERİ TOPLANIYOR", TURKUAZ):
            return False
        r, son = self.renk, gecmis[-1]
        # Büyük rakamlar işaretsizdir. Negatif sıcaklıkta klasik metni kullan.
        if son.temp < 0:
            return False
        self.degerler("BAĞIL NEM   %RH", son.rh, "SICAKLIK   °C", son.temp, BEYAZ)
        self.satir += [
            "", self.iki(r(f"Geçmiş  {n}/60  ·  1 Hz", BEYAZ, True), r(zaman, GRI)),
            r("█" * (self.en * n // 60), TURKUAZ) + r("░" * (self.en - self.en * n // 60), CIZGI),
        ]
        rh = [v.rh for v in gecmis]
        alt, ust = min(rh), max(rh)
        self.satir += [
            "", self.iki(r("Nem geçmişi", GRI), f"{alt:.3f} – {ust:.3f} %RH"),
            r(cizgi(rh, alt, ust), TURKUAZ),
            self.cizgi,
            "Son 60 ölçümle önümüzdeki 30 saniyenin nemi tahmin edilecek.",
        ]
        if canli and n == 60:
            self.satir.append(r("ENTER   30 saniyelik kontrollü gizlemeyi başlat", BEYAZ, True))
        return self.yaz()

    def gizleme(self, s, trend, mesajlar, h, zaman, hedef):
        if not self.baslat("02 / 03   KONTROLLÜ GİZLEME", MAVI):
            return False
        r = self.renk
        alt, ust = s.araliklar[-1]
        self.degerler("SON ÖLÇÜM   %RH", s.son, "+30 SABİT TAHMİN   %RH", s.rh30)
        self.satir += [
            self.yan_yana(f"{zaman}   ·   {s.son:.4f}", f"{hedef}   ·   {s.rh30:.4f}"),
            self.cizgi,
            self.iki(r(f"Kalan  {31-h:02} s", BEYAZ, True), f"+{h:02} s tahmini    {s.deger(s.t+h):.4f} %RH"),
            r("█" * (self.en * (h-1) // 30), MAVI) + r("░" * (self.en - self.en * (h-1) // 30), CIZGI),
            self.iki(f"Deneysel aralık   {alt:.3f} – {ust:.3f} %RH", f"Doğrusal trend   {trend:.4f} %RH"),
            "Yeni ölçümler gizli. Gerçek okuma hatasında demo durur.",
            self.cizgi,
        ]
        return self.yaz(mesajlar)

    def sonuc(self, s, trend, mesajlar, gercek, hatalar, tur, grafikler, zaman, hedef):
        if not self.baslat("03 / 03   KONTROLLÜ GİZLEME BİTTİ", TURKUAZ):
            return False
        r = self.renk
        self.degerler(f"+30 {tur}   %RH", gercek, "+30 SABİT TAHMİN   %RH", s.rh30)
        self.satir.append(self.yan_yana(f"{hedef}   ·   {gercek:.4f}", f"Model   ·   {s.rh30:.4f}"))
        if self.yuk >= 27:
            self.satir.append(self.cizgi)
        self.satir.append(r(self.iki("YÖNTEM           TAHMİN         MUTLAK HATA",
                                     "Kısa çubuk = düşük hata"), GRI, True))
        # Her yöntemin tahmini ve mutlak hatası aynı satırda kalır.
        adlar = ("Model", "Son ölçüm", "Doğrusal trend")
        degerler = (s.rh30, s.son, trend)
        hata = [self.hata(x) for x in hatalar]
        en_iyi = self.hata(min(hatalar))
        genislik = self.en - 65
        en_buyuk = max(hatalar)
        # Aynı görünen hatalara (özellikle <0.0001) aynı çubuğu çiz.
        # Her grubun en uzun çubuğunu kullan, üç yöntemin ölçeğini koru.
        boylar = {}
        for fark, sayi in zip(hata, hatalar, strict=True):
            uzunluk = round(genislik * sayi / en_buyuk) if en_buyuk else 0
            boylar[fark] = max(boylar.get(fark, 0), uzunluk)
        for ad, deger, fark in zip(adlar, degerler, hata, strict=True):
            etiket = ""
            if fark == en_iyi:
                etiket = "En yakın" if hata.count(fark) == 1 else "Ayrışmıyor"
            dolu = boylar[fark]
            cubuk = r("━" * dolu, MAVI) + r("─" * (genislik - dolu), CIZGI)
            self.satir.append(self.iki(
                f"{ad:<17}{deger:8.4f} %RH   {fark:>8} puan       " + cubuk,
                r(etiket, TURKUAZ, True)))
        self.satir.append(self.cizgi)
        baslik, olculen, tahmin = grafikler
        alt, ust = s.araliklar[-1]
        self.satir += [
            r(self.iki(baslik, "Deneysel aralık (+30 s)"), GRI),
            self.iki(r(olculen, TURKUAZ), f"{alt:.3f} – {ust:.3f} %RH"),
            self.iki(r(tahmin, MAVI), "Gerçek okuma hatasında demo durur."),
        ]
        self.satir.extend(zaman)
        return self.yaz(mesajlar)
