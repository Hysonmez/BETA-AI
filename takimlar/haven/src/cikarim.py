"""Kart üzerinde çıkarım: TIDL hızlandırıcısı varsa onu, yoksa CPU'yu kullanır.

Önemli (forumdaki deneyimler):
- `sudo python3` ortam değişkenlerini silerse TIDLExecutionProvider kaybolur ve model
  sessizce CPU'ya düşer. Bu sınıf kullanılan sağlayıcıyı her zaman bildirir.
- Ardışık çalıştırmalarda bellek sızıntısını önlemek için `kapat()` çağrılmalıdır.

Dağılım dışı tespit: model ikinci bir çıktı ("ozellik") veriyorsa ve model/dagilim.npz varsa,
`desteklenir()` görüntünün eğitimdeki kurulumla (sabit kamera, yakın çekim tek panel)
uyumlu olup olmadığını söyler.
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
        self._ozellik_var = len(self.oturum.get_outputs()) > 1

        self._banka = self._esik = None
        dagilim = model_dizini / "dagilim.npz"
        if self._ozellik_var and dagilim.is_file():
            d = np.load(dagilim)
            self._banka = d["banka"].astype(np.float32)
            self._esik = float(d["esik"])
            self._k = int(d["k"])
        print(f"Çıkarım sağlayıcısı: {self.saglayici}"
              f"{' | dağılım dışı tespit açık' if self._banka is not None else ''}", file=sys.stderr)

    def tahmin(self, tensor: np.ndarray) -> float:
        """Güç kaybını yüzde (0-100) olarak döndürür."""
        return self.ayrintili(tensor)[0]

    def ayrintili(self, tensor: np.ndarray) -> tuple[float, float | None, bool]:
        """(kayıp %, benzerlik, desteklenir mi). Tespit kapalıysa benzerlik None, desteklenir True."""
        ciktilar = self.oturum.run(None, {self._giris: tensor})
        kayip = float(np.asarray(ciktilar[0]).reshape(-1)[0])
        if self._banka is None:
            return kayip, None, True
        oz = np.asarray(ciktilar[1], dtype=np.float32).reshape(1, -1)
        oz /= max(float(np.linalg.norm(oz)), 1e-8)
        benzerlik = float(np.sort(self._banka @ oz[0])[-self._k:].mean())
        return kayip, benzerlik, benzerlik >= self._esik

    def kapat(self) -> None:
        self.oturum = None
        gc.collect()
