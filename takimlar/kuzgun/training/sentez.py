#!/usr/bin/env python3
"""Sentetik deprem ve gürültü pencereleri (yalnızca numpy).

İki kullanım:
 1. Eğitimde veri artırma: gerçek kayıtlara ek olarak sentetik P/S dalgaları ve yanıltıcı darbeler
    (kapı çarpması, masaya vurma benzeri kısa titreşimler).
 2. Boru hattının uçtan uca sınanması için geçici test seti:
        python3 training/sentez.py --test-seti-yaz test-seti --adet 40
    Bu set yalnızca sentetiktir ve "kaynak=sentetik" olarak etiketlenir. Teslimdeki asıl test seti
    STEAD olayları + kartın kendi gürültü kaydından (oturum B) üretilir (training/README.md).

Fizik basitleştirmesi: P dalgası yüksek frekanslı (2-12 Hz), düşey eksende baskın; S dalgası P'den
2-4 kat güçlü, daha düşük frekanslı (1-6 Hz), yatay eksenlerde baskın; ikisi de üstel sönümlü.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from kuzgun_sismo import ayarlar  # noqa: E402

HZ = ayarlar.ORNEKLEME_HZ
N = ayarlar.PENCERE_ORNEK


def bant_gurultusu(rng, n: int, alt_hz: float, ust_hz: float, kanal: int = 3) -> np.ndarray:
    """FFT ile bant sınırlı beyaz gürültü, birim RMS."""
    x = rng.normal(size=(n, kanal))
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1 / HZ)
    X[(f < alt_hz) | (f > ust_hz)] = 0
    y = np.fft.irfft(X, n=n, axis=0)
    return y / (y.std(axis=0, keepdims=True) + 1e-12)


def zarf(n: int, baslangic: int, yukselme_sn: float, sonum_sn: float) -> np.ndarray:
    t = (np.arange(n) - baslangic) / HZ
    e = np.zeros(n)
    m = t >= 0
    e[m] = (1 - np.exp(-t[m] / yukselme_sn)) * np.exp(-t[m] / sonum_sn)
    return e / (e.max() + 1e-12)


def sentetik_deprem(rng, n: int, p_ornek: int, s_ornek: int) -> np.ndarray:
    """Birim tepe genlikli 3 eksenli sentetik deprem ivmesi."""
    p = bant_gurultusu(rng, n, 2.0, 12.0) * zarf(n, p_ornek, 0.05, rng.uniform(1.0, 3.0))[:, None]
    p *= np.array([0.5, 0.5, 1.0]) * rng.uniform(0.6, 1.0, 3)          # düşey (z) baskın
    s = bant_gurultusu(rng, n, 1.0, 6.0) * zarf(n, s_ornek, 0.2, rng.uniform(3.0, 10.0))[:, None]
    s *= np.array([1.0, 1.0, 0.4]) * rng.uniform(0.6, 1.0, 3) * rng.uniform(2.0, 4.0)   # yatay baskın
    x = p + s
    # Kartın yönelimi bilinmiyor: rastgele 3B dönüş
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    x = x @ q
    return x / (np.abs(x).max() + 1e-12)


def darbe(rng, n: int) -> tuple[np.ndarray, int]:
    """Deprem olmayan kısa, güçlü titreşim (yanlış alarm sınaması için)."""
    bas = int(rng.integers(int(2 * HZ), n - int(3 * HZ)))
    x = bant_gurultusu(rng, n, 8.0, 24.0) * zarf(n, bas, 0.005, rng.uniform(0.05, 0.3))[:, None]
    return x / (np.abs(x).max() + 1e-12), bas


def sentetik_pencere(rng, deprem: bool = True, gurultu_rms_mg: float | None = None,
                     pga_mg: float | None = None):
    """(ivme_mg (N,3), etiket sözlüğü). Gürültü: ~1 mg RMS beyaz + yavaş kayma + 1 g yerçekimi."""
    rms = gurultu_rms_mg if gurultu_rms_mg is not None else rng.uniform(0.6, 1.5)
    x = rng.normal(0, rms, (N, 3))
    x += np.cumsum(rng.normal(0, 0.01, (N, 3)), axis=0)               # yavaş kayma
    g = rng.normal(size=3)
    x += 1000.0 * g / np.linalg.norm(g)                               # yerçekimi, rastgele yönelim
    etiket = {"deprem": False, "p_sn": -1.0, "s_sn": -1.0, "pga_mg": 0.0, "kaynak": "sentetik_gurultu"}
    if deprem:
        p_ornek = int(rng.integers(int(3 * HZ), int(18 * HZ)))
        s_ornek = p_ornek + int(rng.uniform(1.5, 10.0) * HZ)
        pga = pga_mg if pga_mg is not None else float(np.exp(rng.uniform(np.log(5), np.log(400))))
        x += pga * sentetik_deprem(rng, N, p_ornek, s_ornek)
        etiket.update(deprem=True, p_sn=p_ornek / HZ, s_sn=(s_ornek / HZ) if s_ornek < N else -1.0,
                      pga_mg=pga, kaynak="sentetik_deprem")
    elif rng.random() < 0.5:
        d, _ = darbe(rng, N)
        tepe = float(np.exp(rng.uniform(np.log(5), np.log(200))))
        x += tepe * d
        etiket.update(pga_mg=tepe, kaynak="sentetik_darbe")
    return x, etiket


def test_seti_yaz(dizin: Path, adet: int, tohum: int) -> None:
    rng = np.random.default_rng(tohum)
    ornekler = dizin / "ornekler"
    ornekler.mkdir(parents=True, exist_ok=True)
    for eski in ornekler.glob("*.csv"):
        eski.unlink()
    (dizin / "siniflar.txt").write_text("\n".join(ayarlar.SINIFLAR) + "\n", encoding="utf-8")
    t = np.arange(N) / HZ
    with open(dizin / "etiketler.csv", "w", encoding="utf-8", newline="") as dosya:
        yaz = csv.writer(dosya)
        yaz.writerow(["dosya_adi", "sinif_no", "p_varis_sn", "s_varis_sn", "pga_mg", "kaynak", "ornekleme_hz"])
        for i in range(adet):
            x, e = sentetik_pencere(rng, deprem=(i % 2 == 0))
            ad = f"ornek_{i + 1:04d}.csv"
            np.savetxt(ornekler / ad, np.column_stack([t, x]), delimiter=",", fmt=["%.2f", "%.3f", "%.3f", "%.3f"],
                       header="t,ax,ay,az", comments="")
            yaz.writerow([ad, int(e["deprem"]), round(e["p_sn"], 2), round(e["s_sn"], 2), round(e["pga_mg"], 2),
                          e["kaynak"], HZ])
    print(f"{adet} sentetik örnek yazıldı: {dizin}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti-yaz", help="geçici sentetik test setini bu klasöre yaz")
    ap.add_argument("--adet", type=int, default=40)
    ap.add_argument("--tohum", type=int, default=2026)
    args = ap.parse_args()
    if args.test_seti_yaz:
        test_seti_yaz(Path(args.test_seti_yaz), args.adet, args.tohum)
    return 0


if __name__ == "__main__":
    sys.exit(main())
