"""GEM-SWARM optik kanal sağlığı sınıflandırıcısı (model/optik_rf_v2.onnx için hafif çalıştırıcı).

Gerekenler: numpy, onnxruntime  (pandas / scikit-learn gerekmez)
Kullanım:
    python3 optik_tahmin.py                      # örnek girdiyle dener
    python3 optik_tahmin.py 2855 727 1744 325 0.244

Girdi: STM32'nin her 1 saniyelik raporundaki 5 ham değer
    signal_mean, signal_std, signal_amplitude (ADC sayımı), ambient_lux (BH1750), saturation_ratio (0-1)
Çıktı: HEALTHY / DEGRADED / FAILED ve olasılıklar.
Özellik tanımları model/optik_model_bilgisi.json ve training/optik/egit_optik.py ile aynıdır.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

SINIFLAR = ["HEALTHY", "DEGRADED", "FAILED"]
EPS = 1e-6
VARSAYILAN_MODEL = Path(__file__).resolve().parent.parent / "model" / "optik_rf_v2.onnx"


def ozellik_matrisi(ham):
    """[N, 5] ham değerden ([mean, std, amp, lux, sat]) modelin beklediği [N, 8] özelliği üretir."""
    ham = np.asarray(ham, dtype=np.float64).reshape(-1, 5)
    m, s, a, lux, sat = ham.T
    return np.c_[m, s, a, lux, sat,
                 a / (s + EPS),                  # shape_ratio
                 s / (np.abs(m) + EPS),          # coefficient_of_variation
                 (sat > 0).astype(float)].astype(np.float32)   # saturation_flag


def ozellikler(signal_mean, signal_std, signal_amplitude, ambient_lux, saturation_ratio):
    """Tek rapor için, fiziksel aralık denetimiyle birlikte."""
    vals = [signal_mean, signal_std, signal_amplitude, ambient_lux, saturation_ratio]
    if any(v is None or not np.isfinite(float(v)) for v in vals):
        raise ValueError("eksik ya da sayı olmayan girdi")
    if not (0 <= signal_mean <= 4095 and 0 <= signal_std <= 2047.5 and 0 <= saturation_ratio <= 1):
        raise ValueError("fiziksel aralık dışında girdi")
    if signal_std > signal_amplitude / 2:
        raise ValueError("signal_std, signal_amplitude/2'den büyük olamaz")
    return ozellik_matrisi([vals])


class OptikSiniflandirici:
    def __init__(self, model_yolu=VARSAYILAN_MODEL):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.oturum = ort.InferenceSession(str(model_yolu), sess_options=so, providers=["CPUExecutionProvider"])

    def tahmin(self, signal_mean, signal_std, signal_amplitude, ambient_lux, saturation_ratio):
        x = ozellikler(signal_mean, signal_std, signal_amplitude, ambient_lux, saturation_ratio)
        etiket, olasilik = self.oturum.run(None, {"input": x})
        k = int(etiket[0])
        return {
            "durum": SINIFLAR[k],
            "olasiliklar": dict(zip(SINIFLAR, map(float, olasilik[0]))),
            "optik_uygun": k in (0, 1),   # sürü kuralı: DEGRADED da kullanılabilir sayılır (bkz. README)
        }


if __name__ == "__main__":
    girdi = [float(a) for a in sys.argv[1:6]] if len(sys.argv) >= 6 else [2855.01, 727.27, 1744, 325.0, 0.2443]
    print(OptikSiniflandirici().tahmin(*girdi))
