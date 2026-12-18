"""Mono kaynaklardan sentetik dört kanallı dizi kayıtları üretir.

Gerçek dizi gelmeden önce yön bulma hattını ve değerlendirme sözleşmesini test
etmek için kullanılır. Her mono klip, verilen azimuda dört mikrofonun konumuna
göre geciktirilir; kanal kazancı sapması ve bağımsız gürültü eklenebilir.

**Bu dosyanın ürettiği set projenin test seti değildir.** Teslim edilen `test-seti/`
tek kanallı 54 held-out klipten oluşur; dört mikrofonlu dizi ve azimut kalibrasyonu
yol haritasındadır. Sentetik set yalnızca `degerlendir.sh` sözleşmesinin ve azimut
kodunun duman testidir.
"""

from __future__ import annotations

import argparse
import csv
import sys
import wave
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))

from dizi import gecikmeler, mikrofon_konumlari  # noqa: E402
from okuyucu import mono, oku_wav  # noqa: E402
from ozellik import indir  # noqa: E402


def hazirla(x: np.ndarray, sample_rate: int, sure: float) -> np.ndarray:
    """Kaynağı hedef süreye getirir (ortadan kırpar ya da sonuna sıfır ekler)."""
    hedef = int(round(sure * sample_rate))
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size >= hedef:
        basla = (x.size - hedef) // 2
        return x[basla:basla + hedef]
    return np.pad(x, (0, hedef - x.size))


def kanallara_yay(
    x: np.ndarray,
    sample_rate: int,
    azimut: float,
    konumlar: np.ndarray | None = None,
    gurultu_db: float | None = None,
    kazanc_sapmasi_db: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mono sinyali dört kanallı dizi kaydına çevirir -> (örnek, 4).

    Gecikmeler frekans alanında uygulanır; böylece alt-örnek gecikmeler de doğru
    olur (zaman alanında yuvarlama 1 örneklik hata, 16 kHz'de ~2 cm yol farkı eder).
    """
    if konumlar is None:
        konumlar = mikrofon_konumlari()
    rng = rng or np.random.default_rng(0)

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x - x.mean()
    tepe = float(np.max(np.abs(x))) or 1.0
    x = 0.5 * x / tepe

    d = gecikmeler(azimut, konumlar)  # (4,), saniye; pozitif = erken
    pad = int(np.ceil(np.max(np.abs(d)) * sample_rate)) + 2
    xp = np.concatenate((np.zeros(pad), x, np.zeros(pad)))
    X = np.fft.rfft(xp)
    frekans = np.fft.rfftfreq(xp.size, 1.0 / sample_rate)

    kanallar = np.empty((x.size, d.size), dtype=np.float64)
    for i, gecikme in enumerate(d):
        kaydirilmis = np.fft.irfft(X * np.exp(2j * np.pi * frekans * gecikme), xp.size)
        kanallar[:, i] = kaydirilmis[pad:pad + x.size]

    if kazanc_sapmasi_db > 0:
        kazanc_db = rng.uniform(-kazanc_sapmasi_db, kazanc_sapmasi_db, size=d.size)
        kanallar *= 10.0 ** (kazanc_db / 20.0)

    if gurultu_db is not None:
        for i in range(d.size):
            guc = float(np.sqrt(np.mean(kanallar[:, i] ** 2))) or 1e-9
            gurultu_gucu = guc / (10.0 ** (gurultu_db / 20.0))
            kanallar[:, i] += rng.standard_normal(x.size) * gurultu_gucu

    return kanallar


def wav_yaz(yol: Path, kanallar: np.ndarray, sample_rate: int) -> None:
    """16-bit PCM çok kanallı WAV yazar."""
    pcm = (np.clip(kanallar, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(yol), "wb") as f:
        f.setnchannels(kanallar.shape[1])
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())


def main() -> int:
    ayristirici = argparse.ArgumentParser(
        description="mono kliplerden sentetik dört kanallı dizi seti (duman testi)")
    ayristirici.add_argument("--kaynak", type=Path, required=True, help="mono WAV klasörü")
    ayristirici.add_argument("--etiketler", type=Path, required=True,
                             help="kaynak dosyalar için dosya_adi,sinif,azimut CSV")
    ayristirici.add_argument("--cikti", type=Path, required=True)
    ayristirici.add_argument("--sr", type=int, default=16000)
    ayristirici.add_argument("--sure", type=float, default=2.0)
    ayristirici.add_argument("--gurultu-db", type=float, default=None,
                             help="kanal başına bağımsız gürültü SNR'ı (dB); yoksa gürültüsüz")
    ayristirici.add_argument("--kazanc-sapmasi-db", type=float, default=1.0)
    ayristirici.add_argument("--tohum", type=int, default=7)
    ayarlar = ayristirici.parse_args()

    ayarlar.cikti.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ayarlar.tohum)
    konumlar = mikrofon_konumlari()

    satirlar = []
    with open(ayarlar.etiketler, newline="", encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            kaynak = ayarlar.kaynak / satir["dosya_adi"].strip()
            if not kaynak.is_file():
                print(f"atlandi (yok): {kaynak}", file=sys.stderr)
                continue
            x, sr = oku_wav(kaynak)
            x = hazirla(mono(x), ayarlar.sr, ayarlar.sure)
            x = indir(x, sr, ayarlar.sr)

            azimut_metni = (satir.get("azimut") or "").strip()
            if azimut_metni:
                azimut = float(azimut_metni)
            else:
                # Arka plan kliplerinde gerçek yön yok; benzetim için rastgele.
                azimut = float(rng.uniform(0.0, 360.0))
                if satir["sinif"].strip() != "arka-plan":
                    azimut_metni = f"{azimut:.0f}"

            kanallar = kanallara_yay(
                x, ayarlar.sr, azimut, konumlar,
                gurultu_db=ayarlar.gurultu_db,
                kazanc_sapmasi_db=ayarlar.kazanc_sapmasi_db,
                rng=rng,
            )
            ad = f"{kaynak.stem}_dizi_{int(round(azimut)):03d}.wav"
            wav_yaz(ayarlar.cikti / ad, kanallar, ayarlar.sr)
            satirlar.append({
                "dosya_adi": ad,
                "sinif": satir["sinif"].strip(),
                "azimut": azimut_metni,
            })

    with open(ayarlar.cikti / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=("dosya_adi", "sinif", "azimut"))
        yazici.writeheader()
        yazici.writerows(satirlar)

    print(f"{len(satirlar)} dört kanallı klip yazıldı: {ayarlar.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
