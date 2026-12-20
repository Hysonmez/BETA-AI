"""VitTrack takipçisi, onnxruntime ile (OpenCV'nin TrackerVit'inin birebir aktarımı).

Kartın OpenCV'si (4.5.4) TrackerVit içermiyor; ağ (vittrack.onnx, OpenCV Zoo, Apache-2.0)
onnxruntime ile çalıştırılıyor. Ön/son işlem opencv/modules/video/src/tracking/tracker_vit.cpp
ile aynıdır: kırpma boyu, tamsayı bölmesi (sıfıra doğru), Hann penceresi, kutu güncellemesi
ve kenara kırpma.
"""
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ARAMA = 256
SABLON = 128
ORTALAMA = np.array([0.485, 0.456, 0.406], np.float32) * 255.0   # OpenCV kanal sırasıyla (BGR)
OLCEK = 1.0 / (np.array([0.229, 0.224, 0.225], np.float32) * 255.0)
SKOR_ESIK = 0.20    # OpenCV varsayılanı: altında kutu güncellenmez


def _bol(a, b):
    """C++ tamsayı bölmesi (sıfıra doğru keser)."""
    return int(a / b)


def _kirp(kare, kutu, carpan):
    x, y, w, h = kutu
    boy = math.ceil(math.sqrt(float(w) * h) * carpan)
    x1 = x + _bol(w - boy, 2)
    y1 = y + _bol(h - boy, 2)
    x2, y2 = x1 + boy, y1 + boy
    H, W = kare.shape[:2]
    sol, ust = max(0, -x1), max(0, -y1)
    sag, alt = max(x2 - W, 0), max(y2 - H, 0)
    parca = kare[y1 + ust:y2 - alt, x1 + sol:x2 - sag]
    if sol or ust or sag or alt:
        parca = cv2.copyMakeBorder(parca, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=0)
    return parca, boy


def _blob(parca, boyut):
    # blobFromImage ortalamayı çıkarıp NCHW'ye çevirir (kartta numpy'dan ~3 kat hızlı);
    # kanal başına ölçek ayrıca çarpılır
    img = cv2.resize(parca, (boyut, boyut))
    b = cv2.dnn.blobFromImage(img, 1.0, (boyut, boyut), tuple(float(m) for m in ORTALAMA), swapRB=False)
    b *= OLCEK.reshape(1, 3, 1, 1)
    return b


def _hann(n):
    i = np.arange(n, dtype=np.float32)
    return 0.5 * (1.0 - np.cos(np.float32(2 * math.pi / (n + 1)) * (i + 1)))


HANN = np.outer(_hann(16), _hann(16)).astype(np.float32)


class VitTakipci:
    """init(kare, (x, y, w, h)) / update(kare) -> (basarili, (x, y, w, h)).

    Oturum dışarıdan verilebilir: birden çok takipçi aynı ağı paylaşır.
    """

    def __init__(self, oturum):
        self.oturum = oturum
        self.son = None
        self.sablon = None
        self.skor = -1.0

    @staticmethod
    def oturum_ac(onnx_yolu, is_parcacigi=4, artifacts=None, saglayicilar=None):
        so = ort.SessionOptions()
        so.intra_op_num_threads = is_parcacigi
        so.log_severity_level = 3
        if saglayicilar is not None:
            return ort.InferenceSession(str(onnx_yolu), so, providers=saglayicilar)
        if artifacts is not None and Path(artifacts).is_dir() and \
                "TIDLExecutionProvider" in ort.get_available_providers():
            return ort.InferenceSession(str(onnx_yolu), so,
                                        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                        provider_options=[{"artifacts_folder": str(artifacts)}, {}])
        return ort.InferenceSession(str(onnx_yolu), so, providers=["CPUExecutionProvider"])

    def init(self, kare, kutu):
        x, y, w, h = (int(round(v)) for v in kutu)
        w, h = max(w, 1), max(h, 1)
        parca, _ = _kirp(kare, (x, y, w, h), 2)
        self.sablon = _blob(parca, SABLON)
        self.son = [x, y, w, h]
        self.skor = -1.0

    def update(self, kare):
        parca, boy = _kirp(kare, self.son, 4)
        arama = _blob(parca, ARAMA)
        c, s, o = self.oturum.run(["output1", "output2", "output3"],
                                  {"template": self.sablon, "search": arama})
        guven = c.reshape(16, 16) * HANN
        yer = int(np.argmax(guven))
        py, px = divmod(yer, 16)
        self.skor = float(guven[py, px])
        if self.skor < SKOR_ESIK:
            return False, tuple(self.son)
        s, o = s.reshape(2, 16, 16), o.reshape(2, 16, 16)
        cx = (px + o[0, py, px]) / 16.0
        cy = (py + o[1, py, px]) / 16.0
        w, h = float(s[0, py, px]), float(s[1, py, px])
        x, y, gw, gh = self.son
        x0 = x + _bol(gw - boy, 2)
        y0 = y + _bol(gh - boy, 2)
        yeni = [math.floor((cx - w / 2) * boy + x0), math.floor((cy - h / 2) * boy + y0),
                math.floor(w * boy), math.floor(h * boy)]
        self.son = _kenara_kirp(yeni, kare.shape[1], kare.shape[0], 10)
        return True, tuple(self.son)


def _kenara_kirp(r, W, H, pay):
    mx, my = min(pay, W), min(pay, H)
    x1 = min(max(0, r[0]), W - mx)
    y1 = min(max(0, r[1]), H - my)
    x2 = min(max(mx, r[0] + r[2]), W)
    y2 = min(max(my, r[1] + r[3]), H)
    return [x1, y1, max(mx, x2 - x1), max(my, y2 - y1)]
