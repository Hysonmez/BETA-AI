"""Kart üzerinde çıkarım: TIDL hızlandırıcısı varsa onu, yoksa CPU'yu kullanır.

Önemli (forumdaki deneyimler):
- `sudo python3` ortam değişkenlerini silerse TIDLExecutionProvider kaybolur ve model
  sessizce CPU'ya düşer. Bu sınıf kullanılan sağlayıcıyı her zaman bildirir.
- Ardışık çalıştırmalarda bellek sızıntısını önlemek için `kapat()` çağrılmalıdır.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np

TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


class Tahminci:
    def __init__(self, model_dizini: str | Path, cpu_zorla: bool = False) -> None:
        import onnxruntime as ort

        model_dizini = Path(model_dizini)
        onnx_yolu = model_dizini / "model.onnx"
        artifacts = model_dizini / "artifacts"
        mevcut = ort.get_available_providers()

        if not cpu_zorla and TIDL in mevcut and artifacts.is_dir():
            self.oturum = ort.InferenceSession(
                str(onnx_yolu),
                providers=[TIDL, CPU],
                provider_options=[{"artifacts_folder": str(artifacts), "debug_level": 0}, {}],
            )
        else:
            if not cpu_zorla:
                neden = "TIDL sağlayıcısı yok" if TIDL not in mevcut else "model/artifacts yok"
                print(f"UYARI: {neden}; model CPU'da çalışacak. Mevcut: {mevcut}", file=sys.stderr)
            self.oturum = ort.InferenceSession(str(onnx_yolu), providers=[CPU])

        self.saglayici = self.oturum.get_providers()[0]
        self.tidl = self.saglayici == TIDL
        self._giris = self.oturum.get_inputs()[0].name
        print(f"Çıkarım sağlayıcısı: {self.saglayici}", file=sys.stderr)

    def tahmin(self, tensor: np.ndarray) -> float:
        """Güç kaybını yüzde (0-100) olarak döndürür."""
        cikti = self.oturum.run(None, {self._giris: tensor})[0]
        return float(np.asarray(cikti).reshape(-1)[0])

    def kapat(self) -> None:
        self.oturum = None
        gc.collect()
