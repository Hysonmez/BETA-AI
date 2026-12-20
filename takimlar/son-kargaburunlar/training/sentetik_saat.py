"""Sentetik analog saat görüntüsü üretici.

Her çağrıda rastgele tasarımlı bir ibreli saat çizer, rastgele bir saate ayarlar ve
kamera etkileri (perspektif, ışık, bulanıklık, gürültü, JPEG) ekler. Etiket, saatin
12:00'dan itibaren geçen dakikası olarak döner (0 <= t < 720, kesirli).

Kullanım:
    from sentetik_saat import SaatUretici
    uretici = SaatUretici(boyut=224)
    goruntu, t = uretici.ornek(np.random.default_rng(0))   # goruntu: HxWx3 uint8 (RGB)

Önizleme ızgarası:
    python sentetik_saat.py --onizleme onizleme.jpg --adet 36
"""
from __future__ import annotations

import argparse
import math

import cv2
import numpy as np

from ortak import acilardan_dakika, dairesel_hata, dakika_metin

HERSHEY = [
    cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX_SMALL,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX,  # el yazısı / süslü rakamlar
    cv2.FONT_HERSHEY_DUPLEX | cv2.FONT_ITALIC,
]
ROMEN = ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"]


def ibre_acilari(t_dakika: float) -> tuple[float, float]:
    """12 yönünden saat yönünde derece: (akrep, yelkovan)."""
    return (t_dakika / 720.0 * 360.0) % 360.0, ((t_dakika % 60.0) / 60.0 * 360.0) % 360.0


def _renk(rng, acik: bool | None = None) -> tuple[int, int, int]:
    if acik is None:
        return tuple(int(x) for x in rng.integers(0, 256, 3))
    taban = rng.integers(170, 256) if acik else rng.integers(0, 90)
    sapma = rng.integers(-25, 26, 3)
    return tuple(int(np.clip(taban + s, 0, 255)) for s in sapma)


def _uc(merkez, aci_derece, uzunluk):
    a = math.radians(aci_derece)
    return merkez[0] + uzunluk * math.sin(a), merkez[1] - uzunluk * math.cos(a)


def _ibre(img, merkez, aci, uzunluk, kalinlik, renk, bicim, kuyruk):
    """Bir ibre çizer. bicim: 'cizgi' | 'sivri' | 'kilic'."""
    ux, uy = _uc(merkez, aci, uzunluk)
    kx, ky = _uc(merkez, aci + 180, kuyruk)
    if bicim == "cizgi":
        cv2.line(img, (int(kx), int(ky)), (int(ux), int(uy)), renk,
                 max(1, int(kalinlik)), cv2.LINE_AA)
        return
    dik = math.radians(aci + 90)
    gx, gy = math.sin(dik) * kalinlik, -math.cos(dik) * kalinlik
    if bicim == "sivri":
        noktalar = [(kx + gx, ky + gy), (ux, uy), (kx - gx, ky - gy)]
    else:  # kilic: ortada genişleyen
        mx, my = _uc(merkez, aci, uzunluk * 0.35)
        noktalar = [(kx, ky), (mx + gx * 1.3, my + gy * 1.3), (ux, uy), (mx - gx * 1.3, my - gy * 1.3)]
    pts = np.array([[int(x), int(y)] for x, y in noktalar], np.int32)
    cv2.fillPoly(img, [pts], renk, cv2.LINE_AA)


class SaatUretici:
    def __init__(self, boyut: int = 224, cizim_boyutu: int = 320, kol_orani: float = 0.45):
        self.boyut = boyut
        self.N = cizim_boyutu  # kenar yumuşatma için büyük çiz, sonra küçült
        self.kol_orani = kol_orani  # örneklerin ne kadarı kol saati
        self._yyxx = None

    def _izgara(self):
        """0-1 aralığında (yy, xx) koordinat ızgarası; bir kez hesaplanıp saklanır."""
        if self._yyxx is None:
            self._yyxx = tuple(np.mgrid[0:self.N, 0:self.N].astype(np.float32) / self.N)
        return self._yyxx

    # ---------------------------------------------------------------- arka plan
    def _arka_plan(self, rng, sade: bool = False):
        """sade=True: düz duvar benzeri arka plan (oyma saatler gerçekte böyle duvarlarda asılı durur)."""
        N = self.N
        tur = rng.choice([0, 3]) if sade else rng.choice([0, 0, 1, 2, 3])
        if tur == 0:  # düz renk + gradyan
            a, b = np.array(_renk(rng), np.float32), np.array(_renk(rng), np.float32)
            yon = rng.uniform(0, 1, (N, 1, 1)) if rng.random() < 0.5 else np.linspace(0, 1, N)[:, None, None]
            img = (a * (1 - yon) + b * yon) * np.ones((N, N, 1), np.float32)
        elif tur == 1:  # bulanık gürültü dokusu (duvar, kumaş)
            k = int(rng.integers(10, 60))
            kucuk = rng.uniform(0, 255, (max(2, N // k), max(2, N // k), 3)).astype(np.float32)
            img = cv2.resize(kucuk, (N, N), interpolation=cv2.INTER_CUBIC)
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1, 8))
        elif tur == 2:  # rastgele dikdörtgen ve çizgiler (eşya dolu oda)
            img = np.full((N, N, 3), _renk(rng), np.float32)
            for _ in range(int(rng.integers(5, 25))):
                p1 = rng.integers(0, N, 2); p2 = rng.integers(0, N, 2)
                if rng.random() < 0.6:
                    cv2.rectangle(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), _renk(rng), -1)
                else:
                    cv2.line(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), _renk(rng),
                             int(rng.integers(1, 12)), cv2.LINE_AA)
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 4))
        else:  # ahşap / tuğla benzeri şerit doku
            img = np.full((N, N, 3), _renk(rng), np.float32)
            f = rng.uniform(5, 60)
            x = np.arange(N, dtype=np.float32)
            dalga = (np.sin(x / f + rng.uniform(0, 6)) * rng.uniform(10, 40))[None, :, None]
            img = img + dalga if rng.random() < 0.5 else img + dalga.transpose(1, 0, 2)
        if sade or rng.random() < 0.6:  # gerçek duvarlar çoğunlukla soluk renklidir: doygunluğu azalt
            gri = img.mean(axis=2, keepdims=True)
            k = rng.uniform(0.05, 0.5)
            img = gri + (img - gri) * k
            if sade:
                img = img * rng.uniform(0.3, 0.7) + rng.uniform(80, 170)
        return np.clip(img, 0, 255).astype(np.uint8)

    # ---------------------------------------------------------------- saat yüzü
    def _saat(self, rng, t):
        """Saati iki RGBA katman olarak çizer: gövde (kadran + çerçeve) ve öğeler (çentik, rakam, yazı, ibreler).

        Gövde 'dolu' (kadranlı) ya da 'ajur' (kadransız, arkası görünen oyma saat) olabilir; biçim daire ya da kare.
        RGBA çizim: renkler (B, G, R, 255) olarak verilir, alfa kanalı katmanın maskesi olur.
        """
        N = self.N
        govde = np.zeros((N, N, 4), np.uint8)
        oge = np.zeros((N, N, 4), np.uint8)
        c = (N / 2, N / 2)
        ci = (int(c[0]), int(c[1]))
        R = N * 0.47
        kare = rng.random() < 0.25
        ajur = rng.random() < 0.2
        koyu_yuz = rng.random() < (0.45 if not ajur else 0.0)
        yuz_renk = _renk(rng, acik=not koyu_yuz)
        if ajur:  # oyma saatlerde öğeler genelde koyu metal
            isaret_renk = _renk(rng, acik=False)
        else:
            isaret_renk = _renk(rng, acik=koyu_yuz)
        cerceve_renk = isaret_renk if (ajur or rng.random() < 0.3) else _renk(rng)
        cerceve = R * rng.uniform(0.03, 0.12)
        A = lambda renk: (*renk, 255)  # noqa: E731

        # Gövde
        if kare:
            r = int(R)
            cv2.rectangle(govde, (ci[0] - r, ci[1] - r), (ci[0] + r, ci[1] + r), A(cerceve_renk), -1)
            if not ajur:
                ri = int(R - cerceve)
                cv2.rectangle(govde, (ci[0] - ri, ci[1] - ri), (ci[0] + ri, ci[1] + ri), A(yuz_renk), -1)
            else:
                ri = int(R - cerceve)
                cv2.rectangle(govde, (ci[0] - ri, ci[1] - ri), (ci[0] + ri, ci[1] + ri), (0, 0, 0, 0), -1)
            ic = (R - cerceve) * 0.92
        else:
            cv2.circle(govde, ci, int(R), A(cerceve_renk), -1, cv2.LINE_AA)
            cv2.circle(govde, ci, int(R - cerceve), A(yuz_renk) if not ajur else (0, 0, 0, 0), -1, cv2.LINE_AA)
            ic = R - cerceve
        if ajur:  # oyma saat: iç halka + kollar
            ic_halka = ic * rng.uniform(0.45, 0.6)
            kal = max(2, int(ic * rng.uniform(0.03, 0.06)))
            cv2.circle(oge, ci, int(ic_halka), A(isaret_renk), kal, cv2.LINE_AA)
            for k in range(int(rng.choice([0, 4, 4, 12]))):
                p = _uc(c, k * (360 / 4 if k < 4 else 30), ic * 0.98)
                cv2.line(oge, ci, (int(p[0]), int(p[1])), A(isaret_renk), max(1, kal // 2), cv2.LINE_AA)
            cv2.circle(oge, ci, int(ic * rng.uniform(0.1, 0.2)), A(isaret_renk), -1, cv2.LINE_AA)
        elif rng.random() < 0.3:  # dekoratif iç halka (ayna halka vb.)
            cv2.circle(oge, ci, int(ic * rng.uniform(0.3, 0.55)), A(_renk(rng, acik=koyu_yuz)),
                       max(1, int(ic * rng.uniform(0.01, 0.04))), cv2.LINE_AA)

        # Çentikler
        if rng.random() < 0.8:
            dakika_centik = rng.random() < 0.5
            for i in range(60):
                buyuk = i % 5 == 0
                if not buyuk and not dakika_centik:
                    continue
                uzun = ic * (rng.uniform(0.08, 0.2) if buyuk else 0.04)
                kal = ic * (0.025 if buyuk else 0.008) * rng.uniform(0.7, 1.6)
                a = i * 6
                p1 = _uc(c, a, ic * 0.97); p2 = _uc(c, a, ic * 0.97 - uzun)
                if buyuk and rng.random() < 0.15:
                    cv2.circle(oge, (int(p2[0]), int(p2[1])), max(1, int(kal * 1.2)), A(isaret_renk), -1, cv2.LINE_AA)
                else:
                    cv2.line(oge, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), A(isaret_renk),
                             max(1, int(kal)), cv2.LINE_AA)

        # Rakamlar (ajur saatlerde büyük ve süslü olma eğiliminde)
        rakam_turu = rng.choice(["arap", "arap", "arap", "romen", "yok", "dortlu"])
        if ajur and rakam_turu == "yok":
            rakam_turu = "arap"
        if rakam_turu != "yok":
            font = HERSHEY[int(rng.integers(0, len(HERSHEY)))]
            buyukluk = rng.uniform(1.4, 2.4) if (ajur or rng.random() < 0.2) else rng.uniform(0.8, 1.3)
            olcek = ic / 160 * buyukluk
            kalinlik = max(1, int(ic / 90 * rng.uniform(0.6, 1.8) * (1.4 if buyukluk > 1.4 else 1)))
            yaricap = ic * (rng.uniform(0.7, 0.8) if buyukluk > 1.4 else rng.uniform(0.66, 0.8))
            for i in range(12):
                if rakam_turu == "dortlu" and i % 3:
                    continue
                metin = ROMEN[i] if rakam_turu == "romen" else str(12 if i == 0 else i)
                (w, h), _ = cv2.getTextSize(metin, font, olcek, kalinlik)
                x, y = _uc(c, i * 30, yaricap)
                cv2.putText(oge, metin, (int(x - w / 2), int(y + h / 2)), font, olcek, A(isaret_renk),
                            kalinlik, cv2.LINE_AA)
        if rng.random() < 0.35:  # marka / süs yazısı: bazen küçük üstte, bazen büyük altta
            harfler = list("ABCDEFGHIKLMNOPRSTUVYZ&")  # Hershey yazı tipleri yalnızca ASCII çizer
            metin = "".join(rng.choice(harfler, int(rng.integers(3, 9))))
            buyuk = rng.random() < 0.5
            olc = ic / (130 if buyuk else 400) * rng.uniform(0.7, 1.3)
            (w, h), _ = cv2.getTextSize(metin, HERSHEY[0], olc, max(1, int(ic / 120)))
            y = c[1] + ic * (rng.uniform(0.35, 0.6) if buyuk else -0.3)
            cv2.putText(oge, metin, (int(c[0] - w / 2), int(y)), HERSHEY[int(rng.integers(0, len(HERSHEY)))],
                        olc, A(_renk(rng, acik=koyu_yuz)), max(1, int(ic / (90 if buyuk else 250))), cv2.LINE_AA)

        # İbreler
        akrep_a, yelkovan_a = ibre_acilari(t)
        if rng.random() < (0.65 if ajur else 0.25):  # altın / gümüş metal ibre (oyma saatlerde yaygın)
            ibre_renk = tuple(int(v) for v in rng.choice([[60, 160, 200], [190, 190, 190], [235, 235, 235]]))
        else:
            ibre_renk = _renk(rng, acik=koyu_yuz) if rng.random() < 0.85 else _renk(rng)
        bicim = rng.choice(["cizgi", "sivri", "kilic"])
        yelkovan_uz = ic * rng.uniform(0.70, 0.92)
        if rng.random() < 0.3:  # akrep ve yelkovan birbirine yakın boy ve kalınlıkta
            akrep_uz = yelkovan_uz * rng.uniform(0.72, 0.88)
            akrep_kal = ic * rng.uniform(0.03, 0.06)
            yelkovan_kal = akrep_kal * rng.uniform(0.85, 1.05)
        else:
            akrep_uz = ic * rng.uniform(0.42, 0.62)
            akrep_kal = ic * rng.uniform(0.025, 0.06)
            yelkovan_kal = akrep_kal * rng.uniform(0.55, 0.9)
        kuyruk = rng.uniform(0, 0.18)
        if rng.random() < 0.35:  # ibrelerin kadrana düşen gölgesi
            gk = (ic * rng.uniform(0.01, 0.04), ic * rng.uniform(0.01, 0.04))
            gc = (c[0] + gk[0], c[1] + gk[1])
            g_renk = A(tuple(int(v * 0.4) for v in yuz_renk) if not ajur else (40, 40, 40))
            _ibre(oge, gc, akrep_a, akrep_uz, akrep_kal, g_renk, bicim, ic * kuyruk)
            _ibre(oge, gc, yelkovan_a, yelkovan_uz, yelkovan_kal, g_renk, bicim, ic * kuyruk)
        _ibre(oge, c, akrep_a, akrep_uz, akrep_kal, A(ibre_renk), bicim, ic * kuyruk)
        _ibre(oge, c, yelkovan_a, yelkovan_uz, yelkovan_kal, A(ibre_renk), bicim, ic * kuyruk)
        if rng.random() < 0.6:  # saniye ibresi: rastgele açı, etikete dahil değil; çoğu zaman kırmızı, karşı ağırlıklı
            saniye_renk = (int(rng.integers(0, 60)), int(rng.integers(0, 60)), int(rng.integers(170, 256))) \
                if rng.random() < 0.6 else ibre_renk
            s_a = rng.uniform(0, 360)
            _ibre(oge, c, s_a, ic * rng.uniform(0.75, 0.97), max(1, ic * rng.uniform(0.006, 0.015)),
                  A(saniye_renk), "cizgi", ic * rng.uniform(0.1, 0.3))
            if rng.random() < 0.4:  # kalın kuyruk (karşı ağırlık)
                _ibre(oge, c, s_a + 180, ic * rng.uniform(0.15, 0.25), ic * 0.02, A(saniye_renk), "cizgi", 0)
            ibre_renk_merkez = saniye_renk if rng.random() < 0.5 else ibre_renk
        else:
            ibre_renk_merkez = ibre_renk
        cv2.circle(oge, ci, max(2, int(ic * rng.uniform(0.02, 0.06))), A(ibre_renk_merkez), -1, cv2.LINE_AA)

        if rng.random() < 0.3:  # metal / ayna parlaklığı: öğelerin üzerinde doğrusal ışık geçişi
            yy, xx = self._izgara()
            gx, gy = rng.uniform(-1, 1, 2)
            parlak = np.clip(1 + 0.6 * (gx * (xx - 0.5) + gy * (yy - 0.5)) * 2, 0.5, 1.6)
            oge[..., :3] = np.clip(oge[..., :3] * parlak[..., None], 0, 255).astype(np.uint8)
        return govde, oge, ajur

    # ---------------------------------------------------------------- kol saati
    def _kol_saati(self, rng, t):
        """Kol saati: kordon/bilezik, kasa, kurma kolu, çerçeve (rakamlı ya da çentikli), kadran,
        kronograf alt kadranları, tarih penceresi, logo ve çeşitli ibre biçimleri. Saat ~%66 kadar küçük çizilir
        ki kordon kareye sığsın; ornek() bunu ölçekle telafi eder."""
        N = self.N
        govde = np.zeros((N, N, 4), np.uint8)
        oge = np.zeros((N, N, 4), np.uint8)
        c = (N / 2, N / 2)
        ci = (int(c[0]), int(c[1]))
        A = lambda renk: (*[int(v) for v in renk], 255)  # noqa: E731
        metal = [(200, 200, 205), (150, 150, 155), (60, 60, 65), (30, 30, 32), (90, 150, 190)]
        kasa_renk = metal[int(rng.integers(0, len(metal)))]
        Rk = N * rng.uniform(0.30, 0.34)

        # Kordon / bilezik: kasanın üstünden ve altından kare kenarına
        kg = Rk * rng.uniform(1.05, 1.45)
        kordon_renk = kasa_renk if rng.random() < 0.5 else _renk(rng, acik=False)
        cv2.rectangle(govde, (int(c[0] - kg / 2), 0), (int(c[0] + kg / 2), N), A(kordon_renk), -1)
        if rng.random() < 0.6:  # bilezik baklaları
            adim = Rk * rng.uniform(0.18, 0.3)
            koyu = A(tuple(v * 0.6 for v in kordon_renk))
            for y in np.arange(0, N, adim):
                cv2.line(govde, (int(c[0] - kg / 2), int(y)), (int(c[0] + kg / 2), int(y)), koyu, max(1, int(adim * 0.12)))
            for x in (c[0] - kg / 6, c[0] + kg / 6):
                cv2.line(govde, (int(x), 0), (int(x), N), koyu, max(1, int(adim * 0.08)))
        # Kurma kolu ve kronograf düğmeleri (3 yönünde)
        for aci, boy in [(90, 0.16), (60, 0.1), (120, 0.1)][: 1 if rng.random() < 0.5 else 3]:
            p = _uc(c, aci, Rk * 1.05)
            cv2.rectangle(govde, (int(p[0] - Rk * 0.04), int(p[1] - Rk * boy / 2)),
                          (int(p[0] + Rk * 0.1), int(p[1] + Rk * boy / 2)), A(kasa_renk), -1)
        cv2.circle(govde, ci, int(Rk), A(kasa_renk), -1, cv2.LINE_AA)

        # Çerçeve: rakamlı dönen çerçeve ya da çentikli
        cerceve_var = rng.random() < 0.6
        Rc = Rk * 0.97
        Rd = Rk * (rng.uniform(0.74, 0.82) if cerceve_var else rng.uniform(0.88, 0.94))
        if cerceve_var:
            cerceve_renk = _renk(rng, acik=False) if rng.random() < 0.7 else kasa_renk
            cv2.circle(govde, ci, int(Rc), A(cerceve_renk), -1, cv2.LINE_AA)
            yazi_renk = A((235, 235, 235) if sum(cerceve_renk) < 300 else (30, 30, 30))
            if rng.random() < 0.7:
                for i in range(0, 60, 5 if rng.random() < 0.5 else 10):
                    metin = f"{i:02d}" if i else "60"
                    olc = (Rc - Rd) / 40 * rng.uniform(0.8, 1.1)
                    (w, h), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, olc, 1)
                    x, y = _uc(c, i * 6, (Rc + Rd) / 2)
                    cv2.putText(oge, metin, (int(x - w / 2), int(y + h / 2)), cv2.FONT_HERSHEY_SIMPLEX, olc,
                                yazi_renk, max(1, int(olc * 1.5)), cv2.LINE_AA)
            else:
                for i in range(60):
                    p1, p2 = _uc(c, i * 6, Rc * 0.98), _uc(c, i * 6, Rd + (Rc - Rd) * (0.4 if i % 5 else 0.1))
                    cv2.line(oge, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), yazi_renk, 1, cv2.LINE_AA)
            cv2.circle(oge, tuple(int(v) for v in _uc(c, 0, (Rc + Rd) / 2)), max(2, int((Rc - Rd) * 0.12)),
                       yazi_renk, -1, cv2.LINE_AA)  # 12'deki üçgen/nokta işareti

        # Kadran
        koyu = rng.random() < 0.55
        kadran = _renk(rng, acik=not koyu)
        cv2.circle(govde, ci, int(Rd), A(kadran), -1, cv2.LINE_AA)
        isaret = _renk(rng, acik=koyu) if rng.random() < 0.8 else (190, 190, 195)
        if rng.random() < 0.4:  # kenarda dakika ölçeği
            for i in range(60):
                p1, p2 = _uc(c, i * 6, Rd * 0.98), _uc(c, i * 6, Rd * (0.93 if i % 5 else 0.9))
                cv2.line(oge, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), A(isaret), 1, cv2.LINE_AA)
        rakamlar = {0: "12"} if rng.random() < 0.5 else ({0: "12", 6: "6"} if rng.random() < 0.6 else {})
        for i in range(12):
            if i in rakamlar:
                olc = Rd / 60 * rng.uniform(0.7, 1.0)
                (w, h), _ = cv2.getTextSize(rakamlar[i], HERSHEY[1], olc, 2)
                x, y = _uc(c, i * 30, Rd * 0.74)
                cv2.putText(oge, rakamlar[i], (int(x - w / 2), int(y + h / 2)), HERSHEY[1], olc, A(isaret),
                            max(1, int(olc * 2)), cv2.LINE_AA)
                continue
            uz = Rd * rng.uniform(0.1, 0.18)
            kal = max(2, int(Rd * rng.uniform(0.025, 0.05)))
            p1, p2 = _uc(c, i * 30, Rd * 0.88), _uc(c, i * 30, Rd * 0.88 - uz)
            cv2.line(oge, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), A(isaret), kal, cv2.LINE_AA)
            if i == 0:  # 12'de çift çubuk
                for d in (-6, 6):
                    q1, q2 = _uc(c, d, Rd * 0.88), _uc(c, d, Rd * 0.88 - uz)
                    cv2.line(oge, (int(q1[0]), int(q1[1])), (int(q2[0]), int(q2[1])), A(isaret), kal, cv2.LINE_AA)
        # Logo
        if rng.random() < 0.8:
            metin = "".join(rng.choice(list("ABCDEFGHIKLMNOPRSTUVYZ"), int(rng.integers(4, 9))))
            olc = Rd / 220 * rng.uniform(0.8, 1.4)
            (w, h), _ = cv2.getTextSize(metin, HERSHEY[0], olc, 1)
            cv2.putText(oge, metin, (int(c[0] - w / 2), int(c[1] - Rd * 0.42)), HERSHEY[int(rng.integers(0, 4))], olc,
                        A(isaret), 1, cv2.LINE_AA)
        # Kronograf alt kadranları
        if rng.random() < 0.6:
            dizilim = [[90, 180, 270], [0, 180, 270], [0, 90, 180], [90, 270], [0, 180], [270, 90, 180]]
            r_alt = Rd * rng.uniform(0.17, 0.24)
            uzak = Rd * rng.uniform(0.4, 0.5)
            alt_renk = A(_renk(rng, acik=koyu) if rng.random() < 0.5 else kadran)
            for aci in dizilim[int(rng.integers(0, len(dizilim)))]:
                m = _uc(c, aci, uzak)
                mi = (int(m[0]), int(m[1]))
                cv2.circle(oge, mi, int(r_alt), alt_renk, -1 if rng.random() < 0.3 else max(1, int(r_alt * 0.08)),
                           cv2.LINE_AA)
                for k in range(12):
                    q1, q2 = _uc(m, k * 30, r_alt * 0.9), _uc(m, k * 30, r_alt * 0.75)
                    cv2.line(oge, (int(q1[0]), int(q1[1])), (int(q2[0]), int(q2[1])), A(isaret), 1, cv2.LINE_AA)
                _ibre(oge, m, rng.uniform(0, 360), r_alt * 0.85, max(1, r_alt * 0.06), A(isaret), "sivri", r_alt * 0.15)
        # Tarih penceresi
        if rng.random() < 0.5:
            aci = rng.choice([90, 135, 180])
            m = _uc(c, aci, Rd * 0.66)
            g, y = Rd * 0.11, Rd * 0.08
            cv2.rectangle(oge, (int(m[0] - g), int(m[1] - y)), (int(m[0] + g), int(m[1] + y)), A((240, 240, 240)), -1)
            cv2.putText(oge, str(int(rng.integers(1, 32))), (int(m[0] - g * 0.8), int(m[1] + y * 0.6)),
                        cv2.FONT_HERSHEY_SIMPLEX, Rd / 300, A((20, 20, 20)), 1, cv2.LINE_AA)

        # İbreler
        akrep_a, yelkovan_a = ibre_acilari(t)
        bicim = rng.choice(["cizgi", "sivri", "kilic"])
        tur = rng.choice(["acik", "koyu_ayni", "fosfor"], p=[0.5, 0.2, 0.3])
        if tur == "koyu_ayni":  # siyah üstüne siyah: kadrana yakın renk, ince açık kenar
            ibre_renk = tuple(int(np.clip(v + rng.integers(15, 50), 0, 255)) for v in kadran)
        else:
            ibre_renk = _renk(rng, acik=koyu) if rng.random() < 0.7 else (200, 200, 205)
        yel_uz = Rd * rng.uniform(0.75, 0.95)
        akr_uz = Rd * rng.uniform(0.5, 0.65)
        akr_kal = Rd * rng.uniform(0.025, 0.05)
        yel_kal = akr_kal * rng.uniform(0.7, 0.95)
        for aci, uz, kal in [(akrep_a, akr_uz, akr_kal), (yelkovan_a, yel_uz, yel_kal)]:
            if tur == "fosfor":  # koyu kenarlı açık dolgu
                _ibre(oge, c, aci, uz * 1.02, kal * 1.5, A((40, 40, 40)), bicim, Rd * 0.08)
                _ibre(oge, c, aci, uz, kal, A((235, 240, 235)), bicim, Rd * 0.06)
            elif tur == "koyu_ayni":
                _ibre(oge, c, aci, uz * 1.01, kal * 1.3, A(tuple(min(255, v + 70) for v in kadran)), bicim, Rd * 0.08)
                _ibre(oge, c, aci, uz, kal, A(ibre_renk), bicim, Rd * 0.06)
            else:
                _ibre(oge, c, aci, uz, kal, A(ibre_renk), bicim, Rd * 0.08)
        if rng.random() < 0.65:  # merkez kronograf saniye ibresi: uzun ve ince, rastgele açı
            sr = rng.choice([0, 1, 2])
            s_renk = [(230, 230, 230), (40, 40, 220), (30, 140, 240)][sr]
            _ibre(oge, c, rng.uniform(0, 360), Rd * 0.95, max(1, Rd * 0.012), A(s_renk), "cizgi", Rd * 0.25)
        cv2.circle(oge, ci, max(2, int(Rd * 0.05)), A(ibre_renk), -1, cv2.LINE_AA)
        return govde, oge

    def _el(self, arka, rng):
        """Saati tutan el: ten rengi avuç ve parmaklar (arka planın üzerine)."""
        N = self.N
        r_ = rng.uniform(165, 235)
        ten = np.array([r_ * rng.uniform(0.5, 0.7), r_ * rng.uniform(0.68, 0.82), r_])  # BGR: R > G > B
        katman = arka.astype(np.float32)
        maske = np.zeros((N, N), np.float32)
        m = (int(N * rng.uniform(0.35, 0.65)), int(N * rng.uniform(0.45, 0.7)))
        cv2.ellipse(maske, m, (int(N * rng.uniform(0.3, 0.45)), int(N * rng.uniform(0.25, 0.4))),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        for k in range(4):  # parmaklar
            a = math.radians(rng.uniform(-60, 60) + (0 if rng.random() < 0.5 else 180))
            p = (int(m[0] + math.cos(a) * N * 0.35), int(m[1] + math.sin(a) * N * 0.35))
            cv2.ellipse(maske, p, (int(N * 0.18), int(N * 0.05)), math.degrees(a), 0, 360, 1.0, -1)
        maske = cv2.GaussianBlur(maske, (0, 0), 3)[..., None]
        dalga = cv2.resize(rng.uniform(0, 1, (6, 6)).astype(np.float32), (N, N), interpolation=cv2.INTER_CUBIC)
        golgeli = ten[None, None, :] * (0.7 + 0.4 * dalga[..., None])
        return np.clip(golgeli * maske + katman * (1 - maske), 0, 255).astype(np.uint8)

    # ---------------------------------------------------------------- birleştirme
    def ornek(self, rng: np.random.Generator, t: float | None = None):
        N = self.N
        if t is None:
            t = float(rng.uniform(0, 720))
        kol = rng.random() < self.kol_orani
        if kol:
            govde, oge = self._kol_saati(rng, t)
            ajur = False
        else:
            govde, oge, ajur = self._saat(rng, t)
        arka = self._arka_plan(rng, sade=ajur)
        if kol and rng.random() < 0.7:
            arka = self._el(arka, rng)

        # Perspektif + ölçek + dönme + kaydırma. Saat kareyi %55-100 kaplar; bazen kareden taşar.
        # Kol saati küçük çizildiği için büyütülür; elde tutulduğundan daha çok döner.
        if kol:
            olcek = rng.uniform(0.85, 1.45)
        else:
            olcek = rng.uniform(0.58, 1.0) if rng.random() < 0.8 else rng.uniform(1.0, 1.3)
        egim = rng.uniform(0, 0.22) if rng.random() < 0.7 else rng.uniform(0.22, 0.38)  # perspektif eğimi
        donme = rng.normal(0, 14) if kol else rng.normal(0, 5)
        kay = abs(1 - olcek) * N / 2 if olcek <= 1 else N * 0.08
        kaynak = np.float32([[0, 0], [N, 0], [N, N], [0, N]])
        hedef = kaynak.copy() - N / 2
        yon = rng.integers(0, 4)  # hangi kenar uzaklaşıyor
        if yon == 0: hedef[[0, 1], 0] *= (1 - egim)
        elif yon == 1: hedef[[2, 3], 0] *= (1 - egim)
        elif yon == 2: hedef[[0, 3], 1] *= (1 - egim)
        else: hedef[[1, 2], 1] *= (1 - egim)
        a = math.radians(donme)
        R = np.float32([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        hedef = hedef @ R.T * olcek + N / 2 + rng.uniform(-kay, kay, 2).astype(np.float32)
        H = cv2.getPerspectiveTransform(kaynak, hedef.astype(np.float32))
        govde_w = cv2.warpPerspective(govde, H, (N, N), flags=cv2.INTER_LINEAR).astype(np.float32)
        oge_w = cv2.warpPerspective(oge, H, (N, N), flags=cv2.INTER_LINEAR).astype(np.float32)
        a_govde = govde_w[..., 3:] / 255
        a_oge = oge_w[..., 3:] / 255
        a_tum = np.maximum(a_govde, a_oge)

        # Duvara düşen gölge (oyma saatlerde rakam/ibre gölgeleri belirgin görünür)
        if ajur or rng.random() < 0.5:
            s_ = rng.uniform(1.5, 6) if ajur else rng.uniform(4, 20)
            kucuk = cv2.resize(a_tum[..., 0], (N // 4, N // 4), interpolation=cv2.INTER_AREA)
            golge = cv2.resize(cv2.GaussianBlur(kucuk, (0, 0), s_ / 4), (N, N), interpolation=cv2.INTER_LINEAR)
            kay_g = rng.integers(-25, 26, 2) if ajur else rng.integers(-15, 16, 2)
            golge = np.roll(golge, (int(kay_g[0]), int(kay_g[1])), (0, 1))[..., None]
            arka = (arka * (1 - golge * rng.uniform(0.2, 0.6))).astype(np.uint8)
        img = arka.astype(np.float32)
        img = govde_w[..., :3] * a_govde + img * (1 - a_govde)
        img = oge_w[..., :3] * a_oge + img * (1 - a_oge)
        maske_w = a_tum

        # Işık: doğrusal gradyan + parlama + renk sıcaklığı
        yy, xx = self._izgara()
        gx, gy = rng.uniform(-0.5, 0.5, 2)
        isik = 1 + gx * (xx - 0.5) + gy * (yy - 0.5)
        img *= isik[..., None] * rng.uniform(0.55, 1.25)
        if rng.random() < 0.35:  # cam yansıması
            px, py = rng.uniform(0.2, 0.8, 2)
            r = rng.uniform(0.05, 0.25)
            parlama = np.exp(-(((xx - px) ** 2) + ((yy - py) ** 2) * rng.uniform(0.3, 3)) / (2 * r * r))
            img += parlama[..., None] * rng.uniform(40, 160) * maske_w
        img *= rng.uniform(0.85, 1.15, 3)[None, None, :]
        img = np.clip(img, 0, 255).astype(np.uint8)

        # Kamera: bulanıklık, küçültme, gürültü, JPEG
        if rng.random() < 0.5:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 2.5))
        if rng.random() < 0.15:  # hareket bulanıklığı
            k = int(rng.integers(3, 12)); ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1 / k
            M = cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1)
            img = cv2.filter2D(img, -1, cv2.warpAffine(ker, M, (k, k)))
        img = cv2.resize(img, (self.boyut, self.boyut), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.7:
            img = np.clip(img + rng.normal(0, rng.uniform(1, 10), img.shape), 0, 255).astype(np.uint8)
        if rng.random() < 0.7:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img[:, :, ::-1].copy(), t  # BGR -> RGB


def _onizleme(yol: str, adet: int, tohum: int):
    uretici = SaatUretici()
    rng = np.random.default_rng(tohum)
    kenar = int(math.ceil(math.sqrt(adet)))
    B = uretici.boyut
    izgara = np.full((kenar * (B + 18), kenar * B, 3), 255, np.uint8)
    for i in range(adet):
        img, t = uretici.ornek(rng)
        r, k = divmod(i, kenar)
        y = r * (B + 18)
        izgara[y:y + B, k * B:(k + 1) * B] = img[:, :, ::-1]
        cv2.putText(izgara, dakika_metin(t - 0.5), (k * B + 4, y + B + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(yol, izgara)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onizleme", default="onizleme.jpg")
    ap.add_argument("--adet", type=int, default=36)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    # Etiket dönüşümünün kendi içinde tutarlı olduğunu doğrula
    for t in np.linspace(0, 719.9, 2000):
        assert dairesel_hata(acilardan_dakika(*ibre_acilari(t)), t) < 1e-6, t
    _onizleme(a.onizleme, a.adet, a.tohum)
    print("önizleme yazıldı:", a.onizleme)
