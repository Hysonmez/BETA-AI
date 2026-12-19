"""YOLOX-s-lite İHA dedektörü: TIDL ile C7x/MMA hızlandırıcısında, yoksa CPU'da.

Tüm kare 320x320 parçalara bölünüp aranır (komşu parçalar en az 48 px örtüşür, küçük hedef
kenarda bölünmesin) ve küçültülmüş tüm kare de ayrıca aranır (parçaya sığmayan büyük hedefler
için). Her parça 640x640 ağ girişine 2 kat büyütülerek verilir: 8-16 px'lik hedef ağın en
ince katmanında (adım 8) en az 2-4 hücreye düşer. Kutu çözme ve NMS modelin içindedir
(TIDL_DetectionOutput, C7x'te); CPU'da yalnız boyutlandırma ve koordinat dönüşümü kalır.
"""
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PARCA = 320
EN_AZ_ORTUSME = 48
DOLGU = 114.0


def baslangiclar(uzunluk):
    """Parça başlangıçlarını eşit aralıkla dağıtır (856 genişlikte 3, 480 yükseklikte 2 parça)."""
    if uzunluk <= PARCA:
        return [0]
    n = int(np.ceil((uzunluk - PARCA) / (PARCA - EN_AZ_ORTUSME))) + 1
    return [int(round(i * (uzunluk - PARCA) / (n - 1))) for i in range(n)]


def ag_girisi(parca, giris_w, giris_h):
    """En-boy oranını koruyarak sol üst köşeye yerleştirir (eğitimdeki Resize + Pad ile aynı).

    Boyutlandırma, dolgu ve NCHW'ye çevirme uint8'de yapılır, kayan noktaya en son geçilir:
    kartta 640x640 parça başına ~9 ms (önceki kayan noktalı yolda ~39 ms); sonuç bit bit aynı.
    """
    h, w = parca.shape[:2]
    olcek = min(giris_w / w, giris_h / h)
    yw, yh = round(w * olcek), round(h * olcek)
    img = cv2.resize(parca, (yw, yh), interpolation=cv2.INTER_LINEAR)
    if (yw, yh) != (giris_w, giris_h):
        img = cv2.copyMakeBorder(img, 0, giris_h - yh, 0, giris_w - yw, cv2.BORDER_CONSTANT,
                                 value=(DOLGU, DOLGU, DOLGU))
    return np.ascontiguousarray(img.transpose(2, 0, 1))[None].astype(np.float32), olcek


class Dedektor:
    """Bir YOLOX-lite oturumu. artifacts/ varsa TIDL (C7x), yoksa CPU."""

    def __init__(self, dizin, cpu_zorla=False, esik=0.03, saglayicilar=None, is_parcacigi=0):
        """saglayicilar, is_parcacigi: yalnız bilgisayarda (seçici verisi çıkarırken) kullanılır."""
        dizin = Path(dizin)
        onnx = dizin / "model.onnx"
        artifacts = dizin / "artifacts"
        self.tidl = (not cpu_zorla and saglayicilar is None
                     and "TIDLExecutionProvider" in ort.get_available_providers() and artifacts.is_dir())
        so = ort.SessionOptions()
        # TIDL çıkışları ONNX'teki sırayla gelmeyebiliyor; ORT her karede şekil uyarısı basıyordu
        so.log_severity_level = 3
        so.intra_op_num_threads = is_parcacigi
        if saglayicilar is not None:
            self.oturum = ort.InferenceSession(str(onnx), so, providers=saglayicilar)
        elif self.tidl:
            secenek = {"artifacts_folder": str(artifacts), "debug_level": 0}
            if platform.machine() == "x86_64" and os.environ.get("TIDL_TOOLS_PATH"):
                secenek["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]   # bilgisayarda C7x öykünmesi
            self.oturum = ort.InferenceSession(str(onnx), so,
                                               providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                               provider_options=[secenek, {}])
        else:
            self.oturum = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        g = self.oturum.get_inputs()[0]
        self.giris = g.name
        self.giris_h, self.giris_w = int(g.shape[2]), int(g.shape[3])
        self.esik = esik
        self.sureler = []
        self.havuz = ThreadPoolExecutor(2)

    def calistir(self, tensor):
        """Tek parça -> (N, 5) [x1, y1, x2, y2, skor], ağ girişi koordinatlarında."""
        bas = time.perf_counter()
        sonuc = self.oturum.run(None, {self.giris: tensor})
        self.sureler.append((time.perf_counter() - bas) * 1000)
        # Kutular son boyutu 5 olan çıkıştır; adına değil biçimine bakılır (TIDL sırası farklı olabilir)
        diziler = [np.asarray(s) for s in sonuc]
        dets = next(d for d in diziler if d.ndim >= 2 and d.shape[-1] == 5).reshape(-1, 5)
        return dets[dets[:, 4] >= self.esik].astype(np.float32)

    def ara(self, kare, tam_kare=True):
        """Tüm kareyi arar; kutular (x, y, g, h) ve güvenleri döndürür."""
        yuk, gen = kare.shape[:2]
        yerler = [(px, py) for py in baslangiclar(yuk) for px in baslangiclar(gen)]
        parcalar = [kare[py:py + PARCA, px:px + PARCA] for px, py in yerler]
        if tam_kare:
            yerler.append((0, 0))
            parcalar.append(kare)
        kutular, guven = [], []
        # parçalar işlemcide hazırlanırken hızlandırıcı bir öncekini işler (ORT çalışırken GIL'i bırakır)
        hazir = [self.havuz.submit(ag_girisi, p, self.giris_w, self.giris_h) for p in parcalar]
        for (px, py), is_ in zip(yerler, hazir):
            tensor, olcek = is_.result()
            d = self.calistir(tensor)
            if not len(d):
                continue
            b = d[:, :4] / olcek
            kutular.append(np.stack([b[:, 0] + px, b[:, 1] + py, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1))
            guven.append(d[:, 4])
        if not kutular:
            return np.zeros((0, 4)), np.zeros(0)
        return np.concatenate(kutular).astype(np.float64), np.concatenate(guven).astype(np.float64)

    def kapat(self):
        # Ardışık çalıştırmalarda paylaşımlı bellek sızıntısını önlemek için oturumu bırak
        self.havuz.shutdown()
        self.oturum = None
