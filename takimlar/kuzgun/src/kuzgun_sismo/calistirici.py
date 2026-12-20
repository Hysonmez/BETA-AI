"""ONNX Runtime oturumu: C7x/MMA hızlandırıcısı (TIDLExecutionProvider) ya da yalnız CPU.

Kartta hızlandırıcı root yetkisi ve `source /opt/t3-edgeai-env` ister (olcum/calistir.py ikisini de
sağlar). TIDL bulunmayan bir makinede (ör. geliştirici bilgisayarı) saglayici="tidl" istenirse hata verir;
saglayici="otomatik" CPU'ya düşer.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


class SaglayiciYok(RuntimeError):
    pass


def tidl_var_mi() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return TIDL in ort.get_available_providers()


def altgraf_sayisi(artifact_dizini: str | Path) -> int:
    """Derlenmiş TIDL alt graf sayısı (her alt graf için bir *_tidl_net.bin dosyası)."""
    dizin = Path(artifact_dizini)
    return len(list(dizin.glob("*_tidl_net.bin"))) if dizin.is_dir() else 0


_DENEME_KODU = """
import sys
import numpy as np
import onnxruntime as ort
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(sys.argv[1], providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                         provider_options=[{"artifacts_folder": sys.argv[2], "debug_level": 0}, {}], sess_options=so)
g = s.get_inputs()[0]
s.run(None, {g.name: np.zeros([d if isinstance(d, int) else 1 for d in g.shape], np.float32)})
print("KUZGUN_TIDL_TAMAM")
"""


def tidl_deneme_sureci(model_yolu: str | Path, artifact_dizini: str | Path, zaman_asimi: float = 180.0) -> str | None:
    """TIDL oturumunu ayrı bir süreçte açıp bir kez çalıştırır. Sorun yoksa None, varsa nedenini döndürür.

    TIDL/ORT arızaları Python istisnası yerine süreci çökertebilir (segfault); ana süreç yerine çocuk süreç
    çökerse ölçüm CPU ile sürer. Kapatmak için KUZGUN_TIDL_DENEME=0.
    """
    if os.environ.get("KUZGUN_TIDL_DENEME", "1") == "0":
        return None
    try:
        r = subprocess.run([sys.executable, "-c", _DENEME_KODU, str(model_yolu), str(artifact_dizini)],
                           capture_output=True, text=True, timeout=zaman_asimi)
    except subprocess.TimeoutExpired:
        return f"TIDL deneme süreci {zaman_asimi:.0f} sn içinde bitmedi"
    if r.returncode != 0 or "KUZGUN_TIDL_TAMAM" not in r.stdout:
        son = (r.stderr.strip().splitlines() or [""])[-1][:200]
        return f"TIDL deneme süreci başarısız (çıkış kodu {r.returncode}) {son}".strip()
    return None


class Calistirici:
    def __init__(self, model_yolu: str | Path, artifact_dizini: str | Path | None = None,
                 saglayici: str = "otomatik", debug_level: int = 0):
        import onnxruntime as ort

        self.model_yolu = str(model_yolu)
        istenen = saglayici
        if saglayici == "otomatik":
            saglayici = "tidl" if tidl_var_mi() and artifact_dizini and altgraf_sayisi(artifact_dizini) else "cpu"
        self.tidl_hatasi: str | None = None
        if istenen == "otomatik" and saglayici == "tidl":
            # Hızlandırıcı oturumu açılamazsa (ör. C7x ile IPC kurulamazsa) ölçüm çökmesin, CPU'da sürsün;
            # neden kaydedilir ve degerlendir.py tidl_aktif=0 yazar.
            self.tidl_hatasi = tidl_deneme_sureci(self.model_yolu, artifact_dizini)
            if self.tidl_hatasi is None:
                try:
                    self._oturum_ac(ort, "tidl", artifact_dizini, debug_level)
                except Exception as hata:  # ORT, TIDL hatalarını genel Fail olarak verir
                    self.tidl_hatasi = f"{type(hata).__name__}: {hata}"
            if self.tidl_hatasi is not None:
                saglayici = "cpu"
                self._oturum_ac(ort, "cpu", artifact_dizini, debug_level)
        else:
            self._oturum_ac(ort, saglayici, artifact_dizini, debug_level, istenen)
        self.saglayici = saglayici
        self.etkin_saglayicilar = self.oturum.get_providers()
        self.giris_adi = self.oturum.get_inputs()[0].name
        self.giris_boyutu = self.oturum.get_inputs()[0].shape

    def _oturum_ac(self, ort, saglayici: str, artifact_dizini, debug_level: int, istenen: str | None = None) -> None:
        so = ort.SessionOptions()
        if saglayici == "tidl":
            if not tidl_var_mi():
                raise SaglayiciYok("TIDLExecutionProvider yok (root ve `source /opt/t3-edgeai-env` gerekli)")
            if not artifact_dizini or not altgraf_sayisi(artifact_dizini):
                raise SaglayiciYok(f"derlenmiş TIDL dosyaları bulunamadı: {artifact_dizini}")
            # TI'ın önerisi: TIDL oturumunda ORT graf iyileştirmeleri kapalı (derlemedeki grafla aynı olmalı)
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            secenekler = {"artifacts_folder": str(artifact_dizini), "debug_level": debug_level}
            self.oturum = ort.InferenceSession(self.model_yolu, providers=[TIDL, CPU],
                                               provider_options=[secenekler, {}], sess_options=so)
        elif saglayici == "cpu":
            # CPU karşılaştırması adil olsun diye ORT'nin tüm CPU iyileştirmeleri açık
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.oturum = ort.InferenceSession(self.model_yolu, providers=[CPU], sess_options=so)
        else:
            raise ValueError(f"bilinmeyen sağlayıcı: {istenen or saglayici}")

    @property
    def tidl_aktif(self) -> bool:
        return self.saglayici == "tidl" and TIDL in self.etkin_saglayicilar

    def calistir(self, girdi: np.ndarray) -> np.ndarray:
        return self.oturum.run(None, {self.giris_adi: girdi})[0]

    def zamanla(self, girdi: np.ndarray) -> tuple[np.ndarray, float]:
        bas = time.perf_counter()
        cikti = self.calistir(girdi)
        return cikti, (time.perf_counter() - bas) * 1000.0

    def ti_olcumu(self) -> dict[str, float]:
        """Son çalıştırmanın TI ölçümü (ms): alt graf işlem süresi ve toplam süre. TIDL dışında boş."""
        if not self.tidl_aktif:
            return {}
        try:
            veri = self.oturum.get_TI_benchmark_data()
        except Exception:
            return {}
        kimlikler = sorted({k.split("ts:subgraph_")[1].split("_proc_start")[0]
                            for k in veri if "proc_start" in k and "ts:subgraph_" in k})
        islem = sum(veri[f"ts:subgraph_{k}_proc_end"] - veri[f"ts:subgraph_{k}_proc_start"] for k in kimlikler)
        sonuc = {"altgraf": float(len(kimlikler)), "c7x_islem_ms": islem / 1e6}
        if "ts:run_end" in veri and "ts:run_start" in veri:
            sonuc["toplam_ms"] = (veri["ts:run_end"] - veri["ts:run_start"]) / 1e6
        return sonuc
