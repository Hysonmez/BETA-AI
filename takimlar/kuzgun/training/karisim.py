"""Eğitim ve test pencerelerini oluşturan ortak parçalar: kart gürültüsü + ölçeklenmiş STEAD depremi.

Eğitim (egit.py) ve asıl test seti (test_seti_olustur.py) aynı fonksiyonları kullanır; ikisini ayıran tek şey
hangi verinin kullanıldığıdır:
  - deprem: STEAD train/dev bölümü <-> test bölümü (olay bazında ayrık, veri_hazirla.py)
  - gürültü: kart kaydı oturum A (ya da kaydın ilk kısmı) <-> oturum B (ya da kaydın son kısmı)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training"))
from kuzgun_sismo import ayarlar, onislem  # noqa: E402
import sentez  # noqa: E402

HZ = ayarlar.ORNEKLEME_HZ
N = ayarlar.PENCERE_ORNEK
BOSLUK_SN = 0.1             # ardışık iki örnek arası bundan uzunsa kayıt orada bölünür
SIGMA_SN = 0.2               # etiket Gauss genişliği: 80 ms karede ~2.5 kare (0.1 s çok seyrek kalıyor)


def rastgele_donus(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def faz_karistir(x: np.ndarray, rng) -> np.ndarray:
    """Aynı genlik spektrumu, rastgele faz: kart gürültüsünden her seferinde yeni bir gürültü dalgası üretir.

    Üç eksene aynı rastgele faz eklenir; böylece eksenler arası ilişki (çapraz spektrum) korunur. Kısa bir kaydı
    milyonlarca kez gösterince model o dalga biçimini ezberliyor, görmediği gürültüde alarm veriyordu; bu artırma
    modeli gürültünün dalga biçimine değil istatistiğine bakmaya zorlar.
    """
    ort = x.mean(axis=0)
    X = np.fft.rfft(x - ort, axis=0)
    faz = np.exp(1j * rng.uniform(0.0, 2 * np.pi, (X.shape[0], 1)))
    faz[0] = 1.0
    return np.fft.irfft(X * faz, n=len(x), axis=0) + ort


def genlige_gore_sec(pencereler: np.ndarray, adet: int) -> np.ndarray:
    """Tepe genliğe göre sıralayıp eşit aralıklı `adet` pencere seçer; en küçük ve en büyük genlik dahil.

    TIDL, aktivasyon aralığını kalibrasyon karelerindeki min/max değerlerden toplar (accuracy_level 1). Yalnız
    küçük genlikli pencerelerle kalibre edilen ağ büyük depremlerde aktivasyonları kırpıyordu (16 bitte bile
    logit farkı 3-4). Döner: seçilen indeksler.
    """
    tepe = np.abs(pencereler - np.median(pencereler, axis=1, keepdims=True)).reshape(len(pencereler), -1).max(axis=1)
    sira = np.argsort(tepe)
    return sira[np.unique(np.round(np.linspace(0, len(sira) - 1, min(adet, len(sira)))).astype(int))]


class GurultuHavuzu:
    """imu_kaydet.py çıktılarından (npz) 100 Hz'e taşınmış gerçek kart gürültüsü.

    bolum=(a, b): her kaydın [a, b) kesri kullanılır (ör. eğitim (0, 0.8), test (0.8, 1.0)).
    Dosya verilmezse sentetik gürültüye düşer (yalnızca geliştirme için).
    """

    def __init__(self, dosyalar: list[str] | None = None, bolum: tuple[float, float] = (0.0, 1.0)):
        self.parcalar: list[np.ndarray] = []
        for yol in dosyalar or []:
            v = np.load(yol, allow_pickle=False)
            zaman, ivme = v["zaman_sn"].astype(np.float64), v["ivme_mg"].astype(np.float64)
            t0, sure = zaman[0], zaman[-1] - zaman[0]
            secili = (zaman >= t0 + bolum[0] * sure) & (zaman <= t0 + bolum[1] * sure)
            zaman, ivme = zaman[secili], ivme[secili]
            # Kayıttaki boşluklarda (FIFO taşması) böl: boşluğu aradeğerlemeyle dolduran pencere kullanılmaz
            kesim = np.where(np.diff(zaman) > BOSLUK_SN)[0] + 1
            for bas, son in zip(np.r_[0, kesim], np.r_[kesim, len(zaman)]):
                if son - bas > 1 and (zaman[son - 1] - zaman[bas]) * HZ >= N:
                    self.parcalar.append(onislem.yeniden_ornekle(zaman[bas:son], ivme[bas:son]))
        self.toplam_sn = sum(len(p) for p in self.parcalar) / HZ
        self.sentetik = not self.parcalar

    def kes(self, rng) -> np.ndarray:
        if self.sentetik:
            x, _ = sentez.sentetik_pencere(rng, deprem=False)
            return x
        if not hasattr(self, "_agirlik"):
            uzunluk = np.array([len(p) - N + 1 for p in self.parcalar], dtype=np.float64)
            self._agirlik = uzunluk / uzunluk.sum()
        p = self.parcalar[int(rng.choice(len(self.parcalar), p=self._agirlik))]   # uzun parça daha sık
        bas = int(rng.integers(0, len(p) - N + 1))
        return p[bas:bas + N].copy()

    def ardisik_kesitler(self, adet: int, rng) -> list[np.ndarray]:
        """Çakışmayan pencereler (test seti için). Kayıt yetmezse yarı çakışmalı pencerelere geçer."""
        for adim in (N, N // 2):
            kesitler = [p[bas:bas + N].copy() for p in self.parcalar for bas in range(0, len(p) - N + 1, adim)]
            if len(kesitler) >= adet:
                if adim != N:
                    print(f"UYARI: kayıt {adet} çakışmayan pencereye yetmedi; %50 çakışmalı pencereler kullanıldı "
                          f"(çakışmasız için en az {adet * ayarlar.PENCERE_SN / 60:.0f} dk kayıt gerekir)")
                sec = rng.choice(len(kesitler), adet, replace=False)
                return [kesitler[i] for i in sec]
        raise ValueError(f"gürültü kaydı yetersiz: {len(kesitler)} pencere var, {adet} gerekli")


class DepremHavuzu:
    def __init__(self, yol: str):
        v = np.load(yol)
        self.dalga, self.p, self.s = v["dalga"], v["p"], v["s"]
        self.satir = v["satir"] if "satir" in v else np.arange(len(self.p))
        self.mag = v["mag"] if "mag" in v else np.full(len(self.p), np.nan)

    def __len__(self):
        return len(self.p)


def deprem_ekle(rng, gurultu_mg: np.ndarray, havuz: DepremHavuzu, i: int, pga_mg: float,
                p_hedef_sn: float):
    """Gürültüye i. depremi P varışı pencerenin p_hedef_sn anına gelecek şekilde ekler.

    Döner: (ivme_mg, p_sn, s_sn | None, pencere_pga_mg)
    """
    p0, s0 = int(havuz.p[i]), int(havuz.s[i])
    p_hedef = int(round(p_hedef_sn * HZ))
    p_hedef = min(p_hedef, p0)                       # kaydın başından önceye taşma
    bas = p0 - p_hedef
    if bas + N > havuz.dalga.shape[1]:
        bas = havuz.dalga.shape[1] - N
        p_hedef = p0 - bas
    parca = havuz.dalga[i, bas:bas + N].astype(np.float64) @ rastgele_donus(rng)
    deprem = pga_mg * parca
    x = gurultu_mg + deprem
    s_yer = s0 - bas
    s_sn = s_yer / HZ if 0 <= s_yer < N else None
    return x, p_hedef / HZ, s_sn, float(np.abs(deprem).max())


def etiket(p_sn: float | None, s_sn: float | None) -> np.ndarray:
    """(3, 375) yumuşak etiket: P ve S'de Gauss tepe, gürültü = 1 - P - S."""
    t = (np.arange(ayarlar.CIKTI_KARE) + 0.5) * ayarlar.KARE_SN
    y = np.zeros((3, ayarlar.CIKTI_KARE), dtype=np.float32)
    for sinif, an in ((ayarlar.P_DALGASI, p_sn), (ayarlar.S_DALGASI, s_sn)):
        if an is not None:
            y[sinif] = np.exp(-((t - an) ** 2) / (2 * SIGMA_SN ** 2))
    y[ayarlar.GURULTU] = np.clip(1.0 - y[1] - y[2], 0.0, 1.0)
    return y / y.sum(axis=0, keepdims=True)


def log_duzgun(rng, alt: float, ust: float) -> float:
    return float(np.exp(rng.uniform(np.log(alt), np.log(ust))))
