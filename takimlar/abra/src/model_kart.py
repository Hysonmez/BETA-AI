"""ABRA zemin modelini (v04; v03 ile ayni yapi) kartta TIDL (C7x/MMA) ile calistirma + kart sensorleri (sicaklik, CPU, RAM, fan).

Ilk surumdeki KartAbraModel ile ayni cikti; on isleme biraz daha hizli:
  - Kanallar cv2.split ile bitisik duzlemlere ayrilip yeniden kullanilan girdi tamponuna yaziliyor
    (eski kodda her kanal 3 adimli (stride) okunuyordu). Sonuc bit bit aynidir.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from gorsel import CLASS_LABELS, renkler, tr

SCRIPT_DIR = Path(__file__).resolve().parent
VARSAYILAN_MODEL_DIZINLERI = [
    SCRIPT_DIR.parent / "model",                            # takim klasorundeki model/ (model_v04.onnx + artifacts)
    SCRIPT_DIR / "model",
]
SINIFLAR = ["yaya_zemini", "arac_yolu", "dogal_zemin", "su_camur",
            "kaldirim_kenari_basamak", "cukur", "engel", "gokyuzu_diger"]


def model_onnx_bul(model_dir: Path) -> Path | None:
    """Dizindeki model_vNN.onnx (birden fazlaysa en yuksek surum). artifacts/ bu dosyayla derlenmis olmali."""
    adaylar = sorted(model_dir.glob("model_v*.onnx"))
    return adaylar[-1] if adaylar else None


def model_dizini_bul(verilen: Path | None = None) -> Path:
    if verilen is not None:
        return verilen
    for d in VARSAYILAN_MODEL_DIZINLERI:
        if model_onnx_bul(d) is not None:
            return d
    return VARSAYILAN_MODEL_DIZINLERI[0]


class KartAbraModel:
    """Karttaki ABRA modelini (model_vNN.onnx + artifacts) TIDLExecutionProvider (C7x/MMA) ile calistirir."""

    def __init__(self, model_dir: Path, force_cpu: bool = False):
        import onnxruntime as ort  # kartta TI'nin TIDL destekli onnxruntime'i

        self.model_dir = model_dir
        self.onnx_path = model_onnx_bul(model_dir)
        if self.onnx_path is None:
            raise FileNotFoundError(f"Model bulunamadi: {model_dir}/model_v*.onnx")
        self.surum = self.onnx_path.stem.replace("model_", "")      # "v04"
        meta_path = model_dir / "model_bilgisi.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        artifacts = model_dir / "artifacts"

        avail = ort.get_available_providers()
        use_tidl = (not force_cpu) and ("TIDLExecutionProvider" in avail) and artifacts.is_dir()

        opts = ort.SessionOptions()
        if use_tidl:
            self.sess = ort.InferenceSession(
                str(self.onnx_path),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artifacts)}, {}],
                sess_options=opts,
            )
        else:
            self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"], sess_options=opts)

        self.provider = self.sess.get_providers()[0]
        inp = self.sess.get_inputs()[0]
        self.inp_name = inp.name
        g = self.meta.get("girdi") if isinstance(self.meta.get("girdi"), dict) else {}
        shp = g.get("sekil") or [1, 3, 320, 512]
        self.h, self.w = int(shp[2]), int(shp[3])

        mean = np.array(g.get("ortalama", [0.485, 0.456, 0.406]), np.float32)
        std = np.array(g.get("std", [0.229, 0.224, 0.225]), np.float32)
        self._s = (1.0 / (255.0 * std)).astype(np.float32)
        self._b = (mean / std).astype(np.float32)
        self.bgr_input = str(g.get("renk", "RGB")).upper() == "BGR"
        self._sira = (0, 1, 2) if self.bgr_input else (2, 1, 0)
        self._x = np.empty((1, 3, self.h, self.w), np.float32)   # tek cikarim thread'i kullanir
        self.out_names = [o.name.lower() for o in self.sess.get_outputs()]

        self.classes = self.meta.get("siniflar") or list(SINIFLAR)
        self.n_cls = len(self.classes)
        pal_rgb = renkler(self.meta, self.n_cls)
        self.lut_bgr = np.zeros((256, 3), np.uint8)
        self.lut_bgr[: self.n_cls] = np.array(pal_rgb, np.uint8)[:, ::-1]
        self.labels = [tr(CLASS_LABELS.get(c, c)) for c in self.classes]

    @property
    def tidl(self) -> bool:
        return "TIDL" in self.provider

    def on_isle(self, bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        duzlemler = cv2.split(small)                     # B, G, R bitisik duzlemler
        x = self._x
        for c, k in enumerate(self._sira):
            v = x[0, c]
            np.copyto(v, duzlemler[k], casting="unsafe")  # uint8 -> float32
            v *= self._s[c]
            v -= self._b[c]
        return small

    def infer(self, bgr: np.ndarray):
        t0 = time.perf_counter()
        small = self.on_isle(bgr)
        pre_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        outs = self.sess.run(None, {self.inp_name: self._x})
        model_ms = (time.perf_counter() - t1) * 1000.0

        cls = depth = None
        for nm, a in zip(self.out_names, outs):
            a = np.asarray(a)
            if a.ndim == 3:
                a = a[None]
            if a.ndim != 4:
                continue
            if a.shape[1] == 1 and np.issubdtype(a.dtype, np.integer) and cls is None:
                cls = a[0, 0]
            elif a.shape[1] > 1 and cls is None:
                cls = a[0].argmax(0)
            elif a.shape[1] == 1 and np.issubdtype(a.dtype, np.floating) and (
                depth is None or "derin" in nm or "depth" in nm
            ):
                depth = a[0, 0].astype(np.float32)

        if cls is None or depth is None:
            raise RuntimeError("Model ciktisinda sinif veya derinlik bulunamadi.")
        return small, cls.astype(np.uint8), depth, pre_ms, model_ms


# ------------------------------------------------------------------ kart sensorleri
def read_cpu_stat() -> tuple[int, int]:
    try:
        line = Path("/proc/stat").read_text().splitlines()[0]
        parts = [int(x) for x in line.split()[1:9]]
        idle = parts[3] + parts[4]
        return idle, sum(parts)
    except (OSError, ValueError, IndexError):
        return 0, 0


def read_board_sensors(prev_cpu: tuple[int, int]) -> tuple[dict, tuple[int, int]]:
    temps = []
    for i in range(3):
        try:
            raw = int(Path(f"/sys/class/thermal/thermal_zone{i}/temp").read_text().strip())
            temps.append(round(raw / 1000.0, 2))
        except (OSError, ValueError):
            temps.append(0.0)

    idle, total = read_cpu_stat()
    d_idle = idle - prev_cpu[0]
    d_total = total - prev_cpu[1]
    cpu_pct = round(100.0 * (1.0 - d_idle / d_total), 1) if d_total > 0 else 0.0

    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, rest = line.partition(":")
            if k in ("MemTotal", "MemAvailable", "CmaTotal", "CmaFree"):
                mem[k] = int(rest.strip().split()[0]) / 1024.0
    except OSError:
        pass

    ram_tot = mem.get("MemTotal", 0.0)
    cma_tot = mem.get("CmaTotal", 0.0)
    fan_rpm = 0
    for p in sorted(Path("/sys/class/hwmon").glob("hwmon*/fan*_input")):
        try:
            fan_rpm = int(p.read_text().strip())
            break
        except (OSError, ValueError):
            pass

    return {
        "main0_c": temps[0],
        "main1_c": temps[1],
        "main2_c": temps[2],
        "max_temp_c": max(temps) if temps else 0.0,
        "cpu_pct": cpu_pct,
        "ram_used_mb": round(ram_tot - mem.get("MemAvailable", ram_tot), 1),
        "ram_total_mb": round(ram_tot, 1),
        "cma_used_mb": round(cma_tot - mem.get("CmaFree", cma_tot), 1),
        "cma_total_mb": round(cma_tot, 1),
        "fan_rpm": fan_rpm,
    }, (idle, total)


def stats_summary(vals) -> dict:
    if len(vals) == 0:
        return {"ort": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "ort": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }
