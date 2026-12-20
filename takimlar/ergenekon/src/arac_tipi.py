"""VİRA Edge: araç tipi tespiti için çıkarım ve son işleme.

Model, ağın tamamı TIDL hızlandırıcısında (C7x/MMA) çalışsın diye son işlemeden önce kesilmiş bir
ONNX'tir (training/onnx_kes.py). Her ölçek için iki çıktı verir:
  kutu  (1, 4*REG_MAX, H, W): DFL dağılımları (sol, üst, sağ, alt)
  sınıf (1, NC, H, W)       : sınıf logitleri
DFL, kutu çözme, sigmoid ve NMS burada numpy ile yapılır. Ultralytics ya da PyTorch gerekmez.
"""
import os
import time

import cv2
import numpy as np

SINIFLAR = ["hatchback", "kamyon", "minibus", "panelvan", "pickup", "sedan", "suv"]
GIRIS_BOYUTU = 640
REG_MAX = 16
DOLGU = 114
_MAX_WH = 7680  # sınıf başına NMS için kutu kaydırma (Ultralytics ile aynı)

_trapz = getattr(np, "trapezoid", None) or np.trapz


def letterbox(goruntu, boyut=GIRIS_BOYUTU):
    """En-boy oranını koruyarak boyut x boyut'a ölçekler ve 114 gri ile doldurur (Ultralytics LetterBox).

    Döndürür: (görüntü, oran, (sol_dolgu, üst_dolgu))
    """
    h, w = goruntu.shape[:2]
    r = min(boyut / h, boyut / w)
    yeni_w, yeni_h = int(round(w * r)), int(round(h * r))
    dw, dh = (boyut - yeni_w) / 2, (boyut - yeni_h) / 2
    if (w, h) != (yeni_w, yeni_h):
        goruntu = cv2.resize(goruntu, (yeni_w, yeni_h), interpolation=cv2.INTER_LINEAR)
    ust, alt = int(round(dh - 0.1)), int(round(dh + 0.1))
    sol, sag = int(round(dw - 0.1)), int(round(dw + 0.1))
    goruntu = cv2.copyMakeBorder(goruntu, ust, alt, sol, sag, cv2.BORDER_CONSTANT, value=(DOLGU,) * 3)
    return goruntu, r, (sol, ust)


def on_isle(bgr, boyut=GIRIS_BOYUTU):
    """BGR görüntü -> (1, 3, boyut, boyut) float32 RGB [0, 1] tensör, oran, dolgu."""
    lb, r, dolgu = letterbox(bgr, boyut)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), r, dolgu


def _dfl(kutu):
    """(4*REG_MAX, N) DFL logitleri -> (4, N) ızgara biriminde uzaklıklar."""
    k = kutu.reshape(4, REG_MAX, -1)
    k = k - k.max(axis=1, keepdims=True)
    e = np.exp(k)
    e /= e.sum(axis=1, keepdims=True)
    return np.einsum("crn,r->cn", e, np.arange(REG_MAX, dtype=np.float32))


def coz(ciktilar, nc=len(SINIFLAR)):
    """Ham baş çıktıları -> (N, 4+nc): letterbox koordinatlarında xyxy + sınıf olasılıkları."""
    kutular, siniflar = {}, {}
    for c in ciktilar:
        c = np.asarray(c, dtype=np.float32)
        _, k, h, w = c.shape
        (kutular if k == 4 * REG_MAX else siniflar)[(h, w)] = c[0].reshape(k, h * w)
    parcalar = []
    for (h, w) in sorted(kutular, reverse=True):
        adim = GIRIS_BOYUTU / h
        ys, xs = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5, np.arange(w, dtype=np.float32) + 0.5,
                             indexing="ij")
        ax, ay = xs.reshape(-1), ys.reshape(-1)
        d = _dfl(kutular[(h, w)])
        xyxy = np.stack([ax - d[0], ay - d[1], ax + d[2], ay + d[3]], axis=1) * adim
        olas = 1.0 / (1.0 + np.exp(-siniflar[(h, w)].T))
        parcalar.append(np.concatenate([xyxy, olas], axis=1))
    return np.concatenate(parcalar, axis=0)


def _nms(kutular, skorlar, esik):
    sira = skorlar.argsort()[::-1]
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        geri = sira[1:]
        xx1 = np.maximum(kutular[i, 0], kutular[geri, 0])
        yy1 = np.maximum(kutular[i, 1], kutular[geri, 1])
        xx2 = np.minimum(kutular[i, 2], kutular[geri, 2])
        yy2 = np.minimum(kutular[i, 3], kutular[geri, 3])
        kesisim = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = kesisim / (alan[i] + alan[geri] - kesisim + 1e-9)
        sira = geri[iou <= esik]
    return np.array(tut, dtype=np.int64)


def nms(tahmin, guven=0.25, iou=0.7, en_fazla=300, coklu_etiket=False, en_fazla_aday=30000):
    """Ultralytics non_max_suppression'ın numpy karşılığı.

    tahmin: (N, 4+nc). Döndürür: (M, 6) [x1, y1, x2, y2, skor, sınıf].
    """
    kutular, olas = tahmin[:, :4], tahmin[:, 4:]
    if coklu_etiket:
        i, j = np.nonzero(olas > guven)
        kutular, skor, sinif = kutular[i], olas[i, j], j.astype(np.float32)
    else:
        j = olas.argmax(axis=1)
        skor = olas[np.arange(len(olas)), j]
        maske = skor > guven
        kutular, skor, sinif = kutular[maske], skor[maske], j[maske].astype(np.float32)
    if not len(skor):
        return np.zeros((0, 6), dtype=np.float32)
    sira = skor.argsort()[::-1][:en_fazla_aday]
    kutular, skor, sinif = kutular[sira], skor[sira], sinif[sira]
    tut = _nms(kutular + sinif[:, None] * _MAX_WH, skor, iou)[:en_fazla]
    return np.concatenate([kutular[tut], skor[tut, None], sinif[tut, None]], axis=1).astype(np.float32)


def geri_olcekle(tespitler, oran, dolgu, sekil):
    """Letterbox koordinatlarındaki kutuları özgün görüntüye taşır ve sınırlara kırpar."""
    t = tespitler.copy()
    t[:, [0, 2]] = (t[:, [0, 2]] - dolgu[0]) / oran
    t[:, [1, 3]] = (t[:, [1, 3]] - dolgu[1]) / oran
    h, w = sekil[:2]
    t[:, [0, 2]] = t[:, [0, 2]].clip(0, w)
    t[:, [1, 3]] = t[:, [1, 3]].clip(0, h)
    return t


class AracTipiModeli:
    """onnxruntime oturumu: TIDL hızlandırıcısı varsa onu, yoksa CPU'yu kullanır."""

    def __init__(self, onnx_yolu, artifacts=None, yalniz_cpu=False):
        import onnxruntime as ort

        self.ort = ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        saglayicilar = ort.get_available_providers()
        if not yalniz_cpu and artifacts and "TIDLExecutionProvider" in saglayicilar:
            secenekler = {"artifacts_folder": os.path.abspath(artifacts), "debug_level": 0}
            self.oturum = ort.InferenceSession(onnx_yolu, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                               provider_options=[secenekler, {}], sess_options=so)
            self.hizlandirici = "TIDL (C7x/MMA)"
        else:
            self.oturum = ort.InferenceSession(onnx_yolu, providers=["CPUExecutionProvider"], sess_options=so)
            self.hizlandirici = "CPU"
        self.giris_adi = self.oturum.get_inputs()[0].name

    def ham(self, x):
        return self.oturum.run(None, {self.giris_adi: x})

    def tespit_et(self, bgr, guven=0.25, iou=0.7, coklu_etiket=False, zaman=None):
        """BGR görüntü -> (M, 6) [x1, y1, x2, y2, skor, sınıf] özgün görüntü koordinatlarında."""
        t0 = time.perf_counter()
        x, oran, dolgu = on_isle(bgr)
        t1 = time.perf_counter()
        ciktilar = self.ham(x)
        t2 = time.perf_counter()
        tespitler = nms(coz(ciktilar), guven=guven, iou=iou, coklu_etiket=coklu_etiket)
        tespitler = geri_olcekle(tespitler, oran, dolgu, bgr.shape)
        t3 = time.perf_counter()
        if zaman is not None:
            zaman.append((t1 - t0, t2 - t1, t3 - t2))
        return tespitler
