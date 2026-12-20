#!/usr/bin/env python3
"""Dron görüntüsünde insan tespiti: YOLOX-nano-lite (TI edgeai-mmdet) + ONNX Runtime + TIDL.

Model klasörü yerleşimi (TI model zoo / edgeai-modelmaker derleme çıktısıyla aynı):
    model/
      **/*.onnx        model dosyası (ilk bulunan kullanılır)
      **/artifacts/    TIDL derleme çıktısı (AM67A, SDK 11.0)
Ön işleme (edgeai-benchmark od-8200 ayarı): BGR, 416x416, sol üst köşeye hizalı
oran korumalı yeniden boyutlandırma, dolgu 114, ortalama 0, ölçek 1, NCHW float32.
Çıktı: dets (N,5) = x1,y1,x2,y2,skor ve labels (N,) (giriş pikseli koordinatında).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # kartta OpenCV yoksa PIL ile devam
    cv2 = None

GIRIS_BOYUTU = 416
DOLGU = 114
KISI_SINIFI = 0  # COCO'da person = 0; tek sınıflı ince ayarlı modelde de 0


def goruntu_oku(yol: Path | str) -> np.ndarray:
    """Görüntüyü BGR uint8 (H, W, 3) olarak okur."""
    if cv2 is not None:
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"görüntü okunamadı: {yol}")
        return img
    from PIL import Image
    return np.asarray(Image.open(yol).convert("RGB"))[:, :, ::-1].copy()


def _boyutlandir(img: np.ndarray, gen: int, yuk: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(img, (gen, yuk), interpolation=cv2.INTER_LINEAR)
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((gen, yuk), Image.BILINEAR))


def on_isle(img: np.ndarray, boyut: int = GIRIS_BOYUTU) -> tuple[np.ndarray, float]:
    """BGR görüntü -> (1,3,boyut,boyut) float32 tensör ve ölçek oranı."""
    h, w = img.shape[:2]
    oran = min(boyut / h, boyut / w)
    yg, yy = max(1, int(round(w * oran))), max(1, int(round(h * oran)))
    tuval = np.full((boyut, boyut, 3), DOLGU, dtype=np.uint8)
    tuval[:yy, :yg] = _boyutlandir(img, yg, yy)
    tensor = tuval.transpose(2, 0, 1)[None].astype(np.float32)
    return np.ascontiguousarray(tensor), oran


def _model_bul(model_dizini: Path) -> tuple[Path, Path | None]:
    onnxlar = sorted(p for p in model_dizini.rglob("*.onnx") if "artifacts" not in p.parts)
    if not onnxlar:
        raise FileNotFoundError(f"{model_dizini} altında .onnx bulunamadı")
    artifacts = sorted(p for p in model_dizini.rglob("artifacts") if p.is_dir())
    return onnxlar[0], (artifacts[0] if artifacts else None)


class InsanDedektoru:
    """Tek görüntüde insan kutuları döndürür: [(x1, y1, x2, y2, skor), ...] (orijinal piksel)."""

    def __init__(self, model_dizini: Path | str, esik: float = 0.3, boyut: int = GIRIS_BOYUTU,
                 kisi_sinifi: int = KISI_SINIFI, yalniz_cpu: bool | None = None,
                 parca: str | None = None, ortusme: float = 0.15, nms_iou: float = 0.5):
        import onnxruntime as ort

        self.esik, self.boyut, self.kisi_sinifi = esik, boyut, kisi_sinifi
        parca = parca or os.environ.get("AUTOTRACE_PARCA", "1x1")  # ör. "3x2" (yatay x dikey)
        self.parca = tuple(int(v) for v in parca.lower().split("x"))
        self.tam_gecis = os.environ.get("AUTOTRACE_TAM", "0") == "1"  # parçalara ek tam görüntü geçişi
        self.ortusme, self.nms_iou = ortusme, nms_iou
        model_yolu, artifacts = _model_bul(Path(model_dizini))
        if yalniz_cpu is None:
            yalniz_cpu = os.environ.get("AUTOTRACE_CPU", "0") == "1"
        mevcut = ort.get_available_providers()
        so = ort.SessionOptions()
        if not yalniz_cpu and "TIDLExecutionProvider" in mevcut and artifacts is not None:
            self.oturum = ort.InferenceSession(
                str(model_yolu), sess_options=so,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artifacts), "debug_level": 0}, {}],
            )
            self.saglayici = "TIDL"
        else:
            self.oturum = ort.InferenceSession(str(model_yolu), sess_options=so,
                                               providers=["CPUExecutionProvider"])
            self.saglayici = "CPU"
        girdi = self.oturum.get_inputs()[0]
        self.girdi_adi = girdi.name
        self.girdi_uint8 = "uint8" in girdi.type
        self.model_yolu, self.artifacts = model_yolu, artifacts

    def _son_isle(self, ciktilar: list[np.ndarray], oran: float, h: int, w: int) -> np.ndarray:
        if len(ciktilar) >= 2:
            dets = np.asarray(ciktilar[0], dtype=np.float32).reshape(-1, 5)
            etiket = np.asarray(ciktilar[1]).reshape(-1)
        else:  # tek çıktı: (N, 6) = x1,y1,x2,y2,skor,etiket
            t = np.asarray(ciktilar[0], dtype=np.float32).reshape(-1, 6)
            dets, etiket = t[:, :5], t[:, 5]
        maske = (etiket.astype(np.int64) == self.kisi_sinifi) & (dets[:, 4] >= self.esik)
        d = dets[maske].copy()
        if d.size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        d[:, :4] /= oran
        d[:, [0, 2]] = d[:, [0, 2]].clip(0, w)
        d[:, [1, 3]] = d[:, [1, 3]].clip(0, h)
        d = d[(d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])]
        return d[np.argsort(-d[:, 4])]

    def _tek_gecis(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        tensor, oran = on_isle(img, self.boyut)
        if self.girdi_uint8:
            tensor = tensor.astype(np.uint8)
        ciktilar = self.oturum.run(None, {self.girdi_adi: tensor})
        return self._son_isle(ciktilar, oran, h, w)

    def tespit_et(self, img: np.ndarray) -> np.ndarray:
        """Görüntüyü sx × sy parçaya (örtüşmeli) bölüp her parçada çıkarım yapar, kutuları birleştirir.

        Dron görüntüsünde insanlar çok küçüktür; 416 girişe küçültülen tam görüntüde birkaç piksele
        iner. Parçalama, her parçayı 416'ya daha az küçülterek küçük nesneleri görünür kılar.
        """
        sx, sy = self.parca
        if sx == 1 and sy == 1:
            return self._tek_gecis(img)
        h, w = img.shape[:2]
        pw = int(np.ceil(w / sx * (1 + self.ortusme)))
        ph = int(np.ceil(h / sy * (1 + self.ortusme)))
        xs = np.linspace(0, max(0, w - pw), sx).astype(int)
        ys = np.linspace(0, max(0, h - ph), sy).astype(int)
        hepsi = []
        for y0 in ys:
            for x0 in xs:
                d = self._tek_gecis(img[y0:y0 + ph, x0:x0 + pw])
                if d.size:
                    d[:, [0, 2]] += x0
                    d[:, [1, 3]] += y0
                    hepsi.append(d)
        if self.tam_gecis:
            hepsi.append(self._tek_gecis(img))
        if not hepsi:
            return np.zeros((0, 5), dtype=np.float32)
        d = np.concatenate(hepsi)
        return d[nms(d, self.nms_iou)]


def nms(d: np.ndarray, esik: float) -> list[int]:
    """Skora göre sıralı kutularda sınıf bağımsız NMS; tutulan indeksleri döndürür."""
    sira = np.argsort(-d[:, 4])
    x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    alan = (x2 - x1) * (y2 - y1)
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(int(i))
        xx1 = np.maximum(x1[i], x1[sira[1:]]); yy1 = np.maximum(y1[i], y1[sira[1:]])
        xx2 = np.minimum(x2[i], x2[sira[1:]]); yy2 = np.minimum(y2[i], y2[sira[1:]])
        kes = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = kes / np.maximum(alan[i] + alan[sira[1:]] - kes, 1e-9)
        sira = sira[1:][iou < esik]
    return tut
