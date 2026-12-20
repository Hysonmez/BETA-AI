"""ONNX Runtime ve TIDL üzerinde YOLOX-Nano-Lite nesne algılayıcı ve kutu çözümleyici."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - yalnızca OpenCV olmayan ortamlarda Pillow yedeği
    cv2 = None

try:
    from PIL import Image
except ImportError:
    Image = None

COCO_SINIFLARI = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

ARAC_SINIFLARI = frozenset({"bicycle", "car", "motorcycle", "bus", "truck"})


def model_yollari_coz(model_dizini: Path) -> dict[str, Any]:
    """TI Model Zoo klasöründen model, artifacts ve temel ön işleme ayarlarını okur."""
    model_klasoru = model_dizini / "model"
    onnx_adaylari = sorted(model_klasoru.glob("*.onnx")) if model_klasoru.is_dir() else []
    if not onnx_adaylari:
        onnx_adaylari = sorted(model_dizini.glob("*.onnx"))
    if not onnx_adaylari:
        raise FileNotFoundError(f"ONNX modeli bulunamadı: {model_dizini}")

    artifacts = model_dizini / "artifacts"
    ayarlar: dict[str, Any] = {
        "model_yolu": onnx_adaylari[0],
        "artifacts_dizini": artifacts if artifacts.is_dir() else None,
        "giris_boyutu": 416,
        "reverse_channels": True,
        "pad_degeri": 114,
        "siniflar": COCO_SINIFLARI,
    }

    param_yolu = model_dizini / "param.yaml"
    if param_yolu.is_file():
        try:
            import yaml
            param = yaml.safe_load(param_yolu.read_text(encoding="utf-8")) or {}
            pre = param.get("preprocess", {})
            if isinstance(pre.get("resize"), int):
                ayarlar["giris_boyutu"] = pre["resize"]
            elif isinstance(pre.get("resize"), (list, tuple)) and pre["resize"]:
                ayarlar["giris_boyutu"] = int(pre["resize"][0])
            if "reverse_channels" in pre:
                ayarlar["reverse_channels"] = bool(pre["reverse_channels"])
            pad_color = pre.get("pad_color")
            if isinstance(pad_color, (list, tuple)) and pad_color:
                ayarlar["pad_degeri"] = int(pad_color[0])
        except ImportError:
            pass

    return ayarlar


def gorsel_oku(gorsel_yolu: str | Path) -> tuple[np.ndarray, str]:
    """Dosyadan görüntüyü belleğe alır; OpenCV ile BGR, Pillow ile RGB döndürür."""
    if cv2 is not None:
        kare = cv2.imread(str(gorsel_yolu), cv2.IMREAD_COLOR)
        if kare is None:
            raise ValueError(f"Görüntü okunamadı: {gorsel_yolu}")
        return kare, "BGR"
    if Image is not None:
        with Image.open(gorsel_yolu) as ham:
            return np.asarray(ham.convert("RGB"), dtype=np.uint8), "RGB"
    raise RuntimeError("Görüntü okumak için OpenCV (cv2) veya Pillow (PIL) gerekli.")


# Each task copies a separate output plane; no model calls run in this pool.
_PACK_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="medimotion-pack")


def nchw_float32(image: np.ndarray) -> np.ndarray:
    """Pack unchanged pixel values into independent NCHW float32 planes."""
    h, w = image.shape[:2]
    tensor = np.empty((1, 3, h, w), dtype=np.float32)
    jobs = [_PACK_POOL.submit(np.copyto, tensor[0, channel], image[:, :, channel],
                              casting="unsafe") for channel in range(3)]
    for job in jobs:
        job.result()
    return tensor


def on_isleme(
    gorsel: np.ndarray | str | Path,
    giris_boyutu: int = 416,
    reverse_channels: bool = True,
    pad_degeri: int = 114,
    giris_tipi: str = "tensor(uint8)",
    renk_duzeni: str = "BGR",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Görüntüyü sol-üst köşe hizalı letterbox ile (1, 3, H, W) tensörüne çevirir."""
    if isinstance(gorsel, (str, Path)):
        dizi, renk_duzeni = gorsel_oku(gorsel)
    elif Image is not None and isinstance(gorsel, Image.Image):
        dizi = np.asarray(gorsel.convert("RGB"), dtype=np.uint8)
        renk_duzeni = "RGB"
    else:
        dizi = np.asarray(gorsel, dtype=np.uint8)

    if dizi.ndim != 3 or dizi.shape[2] != 3:
        raise ValueError(f"Beklenmeyen görüntü şekli: {dizi.shape}")
    orig_h, orig_w = int(dizi.shape[0]), int(dizi.shape[1])
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Görüntü boyutu geçersiz.")

    olcek = min(giris_boyutu / orig_w, giris_boyutu / orig_h)
    yeni_w = max(1, int(orig_w * olcek))
    yeni_h = max(1, int(orig_h * olcek))

    if cv2 is not None:
        boyutlu = cv2.resize(dizi, (yeni_w, yeni_h), interpolation=cv2.INTER_LINEAR)
    elif Image is not None:
        yeniden_ornekleme = getattr(Image, "Resampling", Image).BILINEAR
        boyutlu = np.asarray(
            Image.fromarray(dizi).resize((yeni_w, yeni_h), yeniden_ornekleme),
            dtype=np.uint8,
        )
    else:
        raise RuntimeError("Görüntü boyutlandırmak için OpenCV (cv2) veya Pillow (PIL) gerekli.")

    hedef_duzen = "BGR" if reverse_channels else "RGB"
    if renk_duzeni.upper() != hedef_duzen:
        boyutlu = boyutlu[:, :, ::-1]

    tuval = np.full((giris_boyutu, giris_boyutu, 3), pad_degeri, dtype=np.uint8)
    tuval[:yeni_h, :yeni_w] = boyutlu
    nchw = np.transpose(tuval, (2, 0, 1))[None, ...]

    if "float" in giris_tipi:
        tensor = nchw_float32(tuval)
    else:
        tensor = np.ascontiguousarray(nchw, dtype=np.uint8)

    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "yeni_w": yeni_w,
        "yeni_h": yeni_h,
        "olcek_x": yeni_w / orig_w,
        "olcek_y": yeni_h / orig_h,
    }
    return tensor, meta


def kutulari_cozumle(
    ciktilar: list[np.ndarray],
    meta: dict[str, Any],
    skor_esigi: float = 0.30,
    siniflar: tuple[str, ...] = COCO_SINIFLARI,
) -> list[dict[str, Any]]:
    """MMDetection YOLOX (dets, labels) tensörlerini orijinal görüntü kutularına dönüştürür."""
    if len(ciktilar) < 2:
        raise ValueError(f"En az 2 çıkış tensörü bekleniyordu, gelen: {len(ciktilar)}")

    dets = np.squeeze(np.asarray(ciktilar[0], dtype=np.float32))
    labels = np.squeeze(np.asarray(ciktilar[1], dtype=np.int64))

    if dets.size == 0:
        return []
    if dets.ndim == 1:
        dets = dets[None, :]
    if dets.shape[1] < 5:
        raise ValueError(f"Beklenmeyen dets şekli: {dets.shape}")

    labels = np.atleast_1d(labels)
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])
    olcek_x = float(meta["olcek_x"])
    olcek_y = float(meta["olcek_y"])

    tespitler: list[dict[str, Any]] = []
    adet = min(dets.shape[0], labels.shape[0])
    for idx in range(adet):
        xmin, ymin, xmax, ymax, skor = (float(v) for v in dets[idx, :5])
        if not math.isfinite(skor) or skor < skor_esigi:
            continue

        x1 = max(0.0, min(orig_w, xmin / olcek_x))
        y1 = max(0.0, min(orig_h, ymin / olcek_y))
        x2 = max(0.0, min(orig_w, xmax / olcek_x))
        y2 = max(0.0, min(orig_h, ymax / olcek_y))
        if x2 <= x1 or y2 <= y1:
            continue

        sinif_id = int(labels[idx])
        sinif_adi = siniflar[sinif_id] if 0 <= sinif_id < len(siniflar) else f"sinif_{sinif_id}"
        tespitler.append({
            "sinif_id": sinif_id,
            "sinif": sinif_adi,
            "skor": round(skor, 4),
            "kutu": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })

    tespitler.sort(key=lambda item: item["skor"], reverse=True)
    return tespitler


def ti_alt_grafik_olcumu(stats: dict[str, Any]) -> dict[str, Any]:
    """ONNX Runtime get_TI_benchmark_data() içinden TIDL alt grafik sürelerini çıkarır."""
    alt_grafikler = sorted(
        key[len("ts:subgraph_"):-len("_proc_start")]
        for key in stats
        if key.startswith("ts:subgraph_") and key.endswith("_proc_start")
    )
    islem_ns = 0
    kopya_ns = 0
    for sg in alt_grafikler:
        proc_start = stats.get(f"ts:subgraph_{sg}_proc_start", 0)
        proc_end = stats.get(f"ts:subgraph_{sg}_proc_end", 0)
        if proc_end > proc_start:
            islem_ns += int(proc_end - proc_start)
        for yon in ("copy_in", "copy_out"):
            c_start = stats.get(f"ts:subgraph_{sg}_{yon}_start", 0)
            c_end = stats.get(f"ts:subgraph_{sg}_{yon}_end", 0)
            if c_end > c_start:
                kopya_ns += int(c_end - c_start)

    toplam_ort_ns = 0
    if "ts:run_end" in stats and "ts:run_start" in stats:
        toplam_ort_ns = max(0, int(stats["ts:run_end"] - stats["ts:run_start"]))

    return {
        "alt_grafik_sayisi": len(alt_grafikler),
        "tidl_islem_ns": islem_ns,
        "tidl_kopya_ns": kopya_ns,
        "ort_toplam_ns": toplam_ort_ns,
    }


class YoloxAlgilayici:
    """CPUExecutionProvider veya TIDLExecutionProvider ile YOLOX-Nano-Lite çıkarımı."""

    def __init__(
        self,
        model_yolu: Path,
        artifacts_dizini: Path | None = None,
        tidl: bool = False,
        reverse_channels: bool = True,
        pad_degeri: int = 114,
        siniflar: tuple[str, ...] = COCO_SINIFLARI,
    ) -> None:
        import onnxruntime as ort

        self.tidl = tidl
        self.reverse_channels = reverse_channels
        self.pad_degeri = pad_degeri
        self.siniflar = siniflar

        saglayicilar: list[Any] = ["CPUExecutionProvider"]
        if tidl:
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TI ONNX Runtime ve TIDLExecutionProvider gerekli.")
            if not artifacts_dizini or not artifacts_dizini.is_dir() or not any(artifacts_dizini.iterdir()):
                raise ValueError(f"Geçerli derlenmiş TIDL dizini gerekli: {artifacts_dizini}")
            saglayicilar.insert(0, ("TIDLExecutionProvider", {"artifacts_folder": str(artifacts_dizini)}))

        secenekler = ort.SessionOptions()
        secenekler.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_yolu), sess_options=secenekler, providers=saglayicilar)
        self.session.disable_fallback()
        if tidl and "TIDLExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("TIDL oturumu etkinleşmedi.")

        giris = self.session.get_inputs()[0]
        self.giris_adi = giris.name
        self.giris_tipi = giris.type
        self.giris_boyutu = int(giris.shape[2]) if len(giris.shape) >= 4 and isinstance(giris.shape[2], int) else 416

    def tahmin_et(
        self,
        gorsel: np.ndarray | str | Path,
        skor_esigi: float = 0.30,
        renk_duzeni: str = "BGR",
    ) -> dict[str, Any]:
        """Tek karede ön işleme, çıkarım, kutu çözümleme ve TIDL sürelerini döndürür."""
        t0 = time.perf_counter_ns()
        tensor, meta = on_isleme(
            gorsel,
            giris_boyutu=self.giris_boyutu,
            reverse_channels=self.reverse_channels,
            pad_degeri=self.pad_degeri,
            giris_tipi=self.giris_tipi,
            renk_duzeni=renk_duzeni,
        )
        t1 = time.perf_counter_ns()
        ciktilar = self.session.run(None, {self.giris_adi: tensor})
        t2 = time.perf_counter_ns()
        tespitler = kutulari_cozumle(ciktilar, meta, skor_esigi=skor_esigi, siniflar=self.siniflar)
        t3 = time.perf_counter_ns()

        tidl_bilgi = None
        if self.tidl:
            stats = self.session.get_TI_benchmark_data()
            tidl_bilgi = ti_alt_grafik_olcumu(stats)
            if tidl_bilgi["tidl_islem_ns"] <= 0:
                raise RuntimeError("TIDL alt grafiğinin çalıştığı doğrulanamadı.")

        arac_sayimi = sum(1 for t in tespitler if t["sinif"] in ARAC_SINIFLARI)
        return {
            "tespitler": tespitler,
            "arac_sayisi": arac_sayimi,
            "on_isleme_ms": (t1 - t0) / 1e6,
            "cikarim_ms": (t2 - t1) / 1e6,
            "son_isleme_ms": (t3 - t2) / 1e6,
            "toplam_ms": (t3 - t0) / 1e6,
            "tidl": tidl_bilgi,
            "goruntu_boyutu": [meta["orig_w"], meta["orig_h"]],
        }
