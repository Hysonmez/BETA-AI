"""Dört mikrofonlu kare dizide TDOA tabanlı azimut kestirimi.

Dizi, 180 mm kenarlı bir karenin köşelerine yerleştirilmiş dört INMP441'den oluşur.
Sıra sabittir ve fiziksel kablolamayla birebir eşleşmelidir:

    0: ön-sol     1: ön-sağ     2: arka-sol     3: arka-sağ

Eksenler: +x sağ, +y ön. Azimut 0° ön, 90° sağ, 180° arka, 270° sol yönündedir.
Dört mikrofon aynı BCLK/WS hattını paylaştığı için kanallar örnek-senkron; yöntem
tam olarak bu ortak saate dayanır.

Yöntem: her mikrofon çifti için GCC-PHAT (faz dönüşümüyle ağırlıklandırılmış
çapraz ilişki) hesaplanır, 0.5–4 kHz bandı maskelenir. Ardından 5°'lik ızgarada
SRP-PHAT yapılır: her aday azimut için beklenen çift gecikmeleri hesaplanıp
ilişki fonksiyonları o noktalarda toplanır; en büyük toplam yönü verir. PHAT
fazı kullandığı için ses seviyesi ve mikrofon kazancı farkından etkilenmez.
"""

from __future__ import annotations

import numpy as np

SES_HIZI = 343.0            # m/s, 20 °C
DIZI_KENARI_M = 0.180       # kare kenarı
BANT_HZ = (500.0, 4000.0)   # GCC-PHAT bandı; drone harmonikleri burada
_SIFIR = 1e-12


def mikrofon_konumlari(kenar_m: float = DIZI_KENARI_M) -> np.ndarray:
    """(4, 2) mikrofon konumları, metre. Sıra: ön-sol, ön-sağ, arka-sol, arka-sağ."""
    y = kenar_m / 2.0
    return np.array(
        [[-y, +y], [+y, +y], [-y, -y], [+y, -y]],
        dtype=np.float64,
    )


def yon_vektoru(azimut_derece: np.ndarray | float) -> np.ndarray:
    """Azimut(lar)ı birim yön vektörüne çevirir; (2,) ya da (A, 2)."""
    a = np.deg2rad(np.asarray(azimut_derece, dtype=np.float64))
    return np.stack((np.sin(a), np.cos(a)), axis=-1)


def gecikmeler(
    azimut_derece: np.ndarray | float,
    konumlar: np.ndarray | None = None,
    ses_hizi: float = SES_HIZI,
) -> np.ndarray:
    """Mikrofon başına varış avansı, saniye.

    Pozitif değer, sinyalin o mikrofoona dizi merkezine göre daha erken vardığını
    söyler: x_i(t) = s(t + gecikme_i). Skaler azimutta (4,), azimut dizisinde (A, 4).
    """
    if konumlar is None:
        konumlar = mikrofon_konumlari()
    u = yon_vektoru(azimut_derece)
    if u.ndim == 1:
        return (konumlar @ u) / ses_hizi
    return (u @ konumlar.T) / ses_hizi


def _phat_iliskisi(
    x: np.ndarray,
    y: np.ndarray,
    sample_rate: int,
    bant_hz: tuple[float, float] = BANT_HZ,
    maks_gecikme_s: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """İki kanalın PHAT ağırlıklı çapraz ilişkisi -> (ilişki, gecikme örnekleri).

    Gecikmeler artan sırada, [-n/2, n/2) aralığında örnek cinsindendir.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size != y.size or x.size < 16:
        raise ValueError("kanallar aynı uzunlukta ve en az 16 örnek olmalı")

    gereken = x.size + int(np.ceil(2 * maks_gecikme_s * sample_rate)) + 1
    n_fft = 1 << (gereken - 1).bit_length()
    x = x - x.mean()
    y = y - y.mean()

    X = np.fft.rfft(x, n_fft)
    Y = np.fft.rfft(y, n_fft)
    capraz = X * np.conj(Y)
    frekans = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    maske = (frekans >= bant_hz[0]) & (frekans <= bant_hz[1])
    capraz = np.where(maske, capraz / (np.abs(capraz) + _SIFIR), 0.0)

    iliski = np.fft.fftshift(np.fft.irfft(capraz, n_fft))
    # fftshift sonrası sıra: Nyquist, sonra negatif gecikmeler, 0, pozitifler.
    # Nyquist iki işarete de ait olduğu için -n/2 kabul edilir; ızgara artan olmalı
    # (np.interp bunu şart koşar).
    gecikme = np.arange(-(n_fft // 2), n_fft // 2, dtype=np.int64)
    tepe = np.abs(iliski).max()
    if tepe > 0:
        iliski = iliski / tepe
    return iliski, gecikme


def _tepe_incelt(iliski: np.ndarray, indeks: int) -> float:
    """Üç noktadan parabolik tepe kestirimi; örnek cinsinden alt-örnek düzeltmesi."""
    if indeks <= 0 or indeks >= iliski.size - 1:
        return 0.0
    sol, orta, sag = iliski[indeks - 1], iliski[indeks], iliski[indeks + 1]
    payda = sol - 2.0 * orta + sag
    if abs(payda) < _SIFIR:
        return 0.0
    duzeltme = 0.5 * (sol - sag) / payda
    return float(np.clip(duzeltme, -1.0, 1.0))


def gecikme_gcc(
    x: np.ndarray,
    y: np.ndarray,
    sample_rate: int,
    bant_hz: tuple[float, float] = BANT_HZ,
) -> tuple[float, float]:
    """İki kanal arasındaki gecikme -> (saniye, tepe değeri).

    Pozitif sonuç, `x` kanalının `y`'den önce geldiğini söyler.
    """
    iliski, gecikme = _phat_iliskisi(x, y, sample_rate, bant_hz)
    indeks = int(np.argmax(iliski))
    ornek = float(gecikme[indeks]) + _tepe_incelt(iliski, indeks)
    # _phat_iliskisi, x erken geldiğinde negatif gecikmede tepe yapar; işareti
    # "pozitif = x önce" olacak şekilde çeviriyoruz.
    return -ornek / float(sample_rate), float(iliski[indeks])


def _cerceve_sarmal(hata: np.ndarray) -> np.ndarray:
    """Açı hatasını [-180, 180) aralığına indirger."""
    return (np.asarray(hata) + 180.0) % 360.0 - 180.0


def azimut_srp(
    kanallar: np.ndarray,
    sample_rate: int,
    konumlar: np.ndarray | None = None,
    adim_derece: float = 5.0,
    bant_hz: tuple[float, float] = BANT_HZ,
    maks_gecikme_s: float | None = None,
) -> tuple[float, float]:
    """Dört kanallı kayıttan azimut -> (derece, güven).

    `kanallar` (örnek, kanal) biçimindedir. Güven, tepeden en az 20° uzaktaki en
    yüksek ikinci tepkinin tepeye oranından türetilir: 0 belirsiz, 1 net.
    """
    kanallar = np.asarray(kanallar, dtype=np.float64)
    if kanallar.ndim == 1:
        kanallar = kanallar[:, None]
    if kanallar.shape[1] < 3:
        raise ValueError("azimut için en az üç kanal gerekli")
    if konumlar is None:
        konumlar = mikrofon_konumlari()

    if maks_gecikme_s is None:
        maks_gecikme_s = float(
            np.max(np.linalg.norm(konumlar - konumlar.mean(axis=0), axis=1)) / SES_HIZI
        )

    ciftler = [(i, j) for i in range(kanallar.shape[1]) for j in range(i + 1, kanallar.shape[1])]
    iliskiler = []
    for i, j in ciftler:
        iliski, gecikme = _phat_iliskisi(
            kanallar[:, i], kanallar[:, j], sample_rate, bant_hz, maks_gecikme_s
        )
        iliskiler.append((iliski, gecikme))

    adaylar = np.arange(0.0, 360.0, adim_derece)
    beklenen = gecikmeler(adaylar, konumlar)  # (A, 4), saniye
    skor = np.zeros(adaylar.size, dtype=np.float64)
    for (i, j), (iliski, gecikme) in zip(ciftler, iliskiler):
        # R_ij = IFFT(X_i * conj(X_j)), gecikme_j - gecikme_i örneğinde tepe yapar
        # (türetim ve işaret testi: training/test_dizi.py).
        hedef = (beklenen[:, j] - beklenen[:, i]) * sample_rate
        skor += np.interp(hedef, gecikme, iliski)

    indeks = int(np.argmax(skor))
    duzeltme = _tepe_incelt(skor, indeks)
    azimut = float((adaylar[indeks] + duzeltme * adim_derece) % 360.0)

    aci = np.abs(_cerceve_sarmal(adaylar - azimut))
    disarida = skor[aci >= 20.0]
    ikinci = float(np.max(disarida)) if disarida.size else 0.0
    tepe = float(skor[indeks])
    guven = float(np.clip((tepe - ikinci) / (abs(tepe) + _SIFIR), 0.0, 1.0))
    return azimut, guven
