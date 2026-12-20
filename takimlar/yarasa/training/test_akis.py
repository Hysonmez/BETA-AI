"""Değerlendirme sözleşmesinin donanımsız testleri.

Çalıştırma: `uv run --with pytest --with numpy python -m pytest training/test_akis.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from degerlendir import f1_hesapla, olasilik_pencereli  # noqa: E402
from okuyucu import kanal_sec  # noqa: E402
from ozellik import log_mel  # noqa: E402


def test_f1_sadece_gercek_siniflar():
    # Test setinde uçak yokken modelin `ucak` tahmin etmesi ayrı bir sınıf
    # olarak ortalamaya eklenmemeli; o klip gerçek sınıfın hatasıdır.
    f1, sinif_f1 = f1_hesapla(
        ["arka-plan", "arka-plan", "drone", "drone"],
        ["arka-plan", "drone", "drone", "arka-plan"],
    )
    assert set(sinif_f1) == {"arka-plan", "drone"}
    assert abs(f1 - 0.5) < 1e-6, f1


def test_f1_olmayan_sinif_eklenmez():
    f1, sinif_f1 = f1_hesapla(["arka-plan", "arka-plan"], ["drone", "arka-plan"])
    assert "drone" not in sinif_f1
    assert abs(sinif_f1["arka-plan"] - 2 / 3) < 1e-6


def test_kanal_sec_en_yuksek_enerji():
    x = np.array([[1.0, 0.1], [1.0, 0.2], [1.0, 3.0]], dtype=np.float32)
    secilen = kanal_sec(x)
    assert np.allclose(secilen, x[:, 1])


def test_log_mel_normalize():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(16000).astype(np.float32)
    ham = log_mel(x, normalize=False)
    normal = log_mel(x, normalize=True)
    assert abs(float(ham.mean())) > 1e-3
    assert abs(float(normal.mean())) < 1e-4
    assert abs(float(normal.std()) - 1.0) < 1e-4


class _SahteModel:
    """Ortalamaya göre iki sınıftan birini döndüren sahte sınıflandırıcı."""

    siniflar = ["a", "b"]

    def olasilik(self, x: np.ndarray, sr: int) -> np.ndarray:
        if float(np.mean(x)) > 0:
            return np.array([0.9, 0.1], dtype=np.float32)
        return np.array([0.1, 0.9], dtype=np.float32)


def test_pencereli_olasilik_ortalamasi():
    x = np.concatenate([np.ones(22000, np.float32), -np.ones(22000, np.float32)])
    o = olasilik_pencereli(_SahteModel(), x, 16000, pencere_sn=1.5, hop_sn=0.5)
    # Pencereler: 0 (pozitif), 8000 (pozitif), 16000 (negatif).
    assert abs(float(o[0]) - (0.9 + 0.9 + 0.1) / 3) < 1e-5
    assert abs(float(o[1]) - (0.1 + 0.1 + 0.9) / 3) < 1e-5


TESTLER = (
    test_f1_sadece_gercek_siniflar,
    test_f1_olmayan_sinif_eklenmez,
    test_kanal_sec_en_yuksek_enerji,
    test_log_mel_normalize,
    test_pencereli_olasilik_ortalamasi,
)

if __name__ == "__main__":
    for test in TESTLER:
        test()
        print(f"ok  {test.__name__}")
