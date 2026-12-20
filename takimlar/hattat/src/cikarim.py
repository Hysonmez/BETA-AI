"""Hattat çıkarım hattı: direk (tam kare) + izolatör (2x2 karo) tespiti.

İki YOLOX-tiny-lite modeli TIDL ile C7x/MMA hızlandırıcısında çalışır; kutu çözme ve NMS
modelin içindedir (TIDL_DetectionOutput). CPU'da yalnız yeniden boyutlandırma, karoların
kareye geri yerleştirilmesi ve karo sınırlarındaki çift tespitleri ayıklayan küçük bir NMS kalır.
"""
import os
import platform
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # referans ortamda cv2 yoksa PIL ile devam
    cv2 = None
    from PIL import Image

import onnxruntime as ort

# Eğitimdeki veri_hazirla.py ile aynı karo düzeni
KARE_W, KARE_H = 1920, 1080
KARO_W, KARO_H = 1024, 576
KARO_X = (0, KARE_W - KARO_W)
KARO_Y = (0, KARE_H - KARO_H)
GIRIS_W, GIRIS_H = 640, 384  # ağ girişi; 640x360 görüntü alttan 114 ile doldurulur
DOLGU = 114.0


def goruntu_oku(yol):
    """BGR uint8 dizi döndürür (eğitimdeki mmcv okuması da BGR'dir)."""
    if cv2 is not None:
        img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(yol)
        return img
    return np.asarray(Image.open(yol).convert("RGB"))[:, :, ::-1].copy()


def boyutlandir(img, w, h):
    if cv2 is not None:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.asarray(Image.fromarray(img[:, :, ::-1]).resize((w, h), Image.BILINEAR))[:, :, ::-1]


def ag_girisi(parca, giris_w=GIRIS_W, giris_h=GIRIS_H):
    """Parçayı en-boy oranını koruyarak sol üst köşeye yerleştirir; ölçeği de döndürür."""
    h, w = parca.shape[:2]
    olcek = min(giris_w / w, giris_h / h)
    yw, yh = round(w * olcek), round(h * olcek)
    tuval = np.full((giris_h, giris_w, 3), DOLGU, dtype=np.float32)
    tuval[:yh, :yw] = boyutlandir(parca, yw, yh)
    return tuval.transpose(2, 0, 1)[None], olcek


def nms(kutular, skorlar, esik=0.5):
    """Basit NMS (yalnız karo sınırındaki çift tespitler için)."""
    if len(kutular) == 0:
        return np.zeros(0, dtype=int)
    x1, y1, x2, y2 = kutular.T
    alan = (x2 - x1) * (y2 - y1)
    sira = skorlar.argsort()[::-1]
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        xx1 = np.maximum(x1[i], x1[sira[1:]])
        yy1 = np.maximum(y1[i], y1[sira[1:]])
        xx2 = np.minimum(x2[i], x2[sira[1:]])
        yy2 = np.minimum(y2[i], y2[sira[1:]])
        kesisim = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = kesisim / (alan[i] + alan[sira[1:]] - kesisim + 1e-9)
        sira = sira[1:][iou < esik]
    return np.array(tut, dtype=int)


class Model:
    """Bir YOLOX-lite oturumu. artifacts/ varsa TIDL (C7x), yoksa CPU."""

    def __init__(self, dizin: Path, cpu_zorla=False):
        self.dizin = Path(dizin)
        onnx = self.dizin / "model.onnx"
        artifacts = self.dizin / "artifacts"
        saglayicilar = ort.get_available_providers()
        self.tidl = (not cpu_zorla and "TIDLExecutionProvider" in saglayicilar and artifacts.is_dir())
        secenekler = ort.SessionOptions()
        # TIDL çıkışları ONNX'teki sırayla gelmeyebiliyor (kutu çıkışı şekliyle seçilir); ORT her karede
        # "Expected shape ... does not match" uyarısı basıp günlüğü dolduruyordu
        secenekler.log_severity_level = 3
        if self.tidl:
            tidl_secenek = {"artifacts_folder": str(artifacts), "debug_level": 0}
            if platform.machine() == "x86_64" and os.environ.get("TIDL_TOOLS_PATH"):
                # bilgisayarda C7x öykünmesi (derleme sonrası doğrulama) için
                tidl_secenek["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
            self.oturum = ort.InferenceSession(
                str(onnx), sess_options=secenekler,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[tidl_secenek, {}])
        else:
            self.oturum = ort.InferenceSession(str(onnx), sess_options=secenekler,
                                               providers=["CPUExecutionProvider"])
        giris = self.oturum.get_inputs()[0]
        self.giris = giris.name
        self.giris_h, self.giris_w = int(giris.shape[2]), int(giris.shape[3])  # NCHW, sabit boyut
        self.cikislar = [o.name for o in self.oturum.get_outputs()]
        self.sureler = []

    def girdi(self, parca):
        return ag_girisi(parca, self.giris_w, self.giris_h)

    def calistir(self, tensor):
        bas = time.perf_counter()
        sonuc = self.oturum.run(None, {self.giris: tensor})
        self.sureler.append((time.perf_counter() - bas) * 1000)
        # TIDL'in tespit katmanı çıkış sırasını ONNX'ten farklı verebiliyor: kutular, son boyutu
        # 5 (x1,y1,x2,y2,skor) olan çıkıştır; adına değil biçimine bakılır.
        diziler = [np.asarray(s) for s in sonuc]
        kutu_i = next(i for i, d in enumerate(diziler) if d.ndim >= 2 and d.shape[-1] == 5)
        dets = diziler[kutu_i].reshape(-1, 5).astype(np.float32)
        etiket = diziler[1 - kutu_i].reshape(-1)
        dolu = dets[:, 4] > 0  # boş satırlar (-1 / 0) atılır
        if len(etiket) == len(dolu):
            etiket = etiket[dolu]
        return dets[dolu], etiket

    def kapat(self):
        # Ardışık çalıştırmalarda DDR_SHARED_MEM sızıntısını önlemek için oturumu bırak
        self.oturum = None


class Hattat:
    """direk + izolatör tespiti. Çıktı: kare koordinatlarında [x1,y1,x2,y2,skor,sinif] listesi.
    sinif: 0 direk, 1 izolator."""

    def __init__(self, model_dizini: Path, esik=0.05, cpu_zorla=False):
        model_dizini = Path(model_dizini)
        self.direk = Model(model_dizini / "direk", cpu_zorla)
        self.izolator = Model(model_dizini / "izolator", cpu_zorla)
        self.esik = esik

    @property
    def tidl_aktif(self):
        return self.direk.tidl and self.izolator.tidl

    def tespit(self, kare):
        H, W = kare.shape[:2]
        if (W, H) != (KARE_W, KARE_H):
            kare = boyutlandir(kare, KARE_W, KARE_H)
        sx, sy = W / KARE_W, H / KARE_H
        sonuclar = []
        # direk: tam kare
        tensor, olcek = self.direk.girdi(kare)
        dets, _ = self.direk.calistir(tensor)
        for x1, y1, x2, y2, s in dets:
            if s >= self.esik:
                sonuclar.append([x1 / olcek, y1 / olcek, x2 / olcek, y2 / olcek, float(s), 0])
        # izolatör: 2x2 karo
        karo_kutu, karo_skor = [], []
        for y0 in KARO_Y:
            for x0 in KARO_X:
                tensor, olcek = self.izolator.girdi(kare[y0:y0 + KARO_H, x0:x0 + KARO_W])
                dets, _ = self.izolator.calistir(tensor)
                for x1, y1, x2, y2, s in dets:
                    if s >= self.esik:
                        karo_kutu.append([x1 / olcek + x0, y1 / olcek + y0, x2 / olcek + x0, y2 / olcek + y0])
                        karo_skor.append(float(s))
        if karo_kutu:
            kutu, skor = np.array(karo_kutu), np.array(karo_skor)
            for i in nms(kutu, skor):
                sonuclar.append([*kutu[i].tolist(), skor[i], 1])
        # orijinal kare ölçeğine dön
        for r in sonuclar:
            r[0] *= sx; r[2] *= sx; r[1] *= sy; r[3] *= sy
        return sonuclar

    def kapat(self):
        self.direk.kapat()
        self.izolator.kapat()
