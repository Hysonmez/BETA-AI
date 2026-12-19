"""ONNX modeliyle karolu insan tespiti (onnxruntime). TIDL derleme çıktısı verilirse
hızlandırıcı kullanılır, verilmezse CPU'da çalışır.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

KARO = 640
ADIM = 512          # %20 bindirme
NMS_IOU = 0.45      # yan yana duran iki insanın kutuları birleşmesin diye yüksek tutulur


class Tespitci:
    def __init__(self, model, tidl_dizini=None):
        saglayicilar, secenekler = ["CPUExecutionProvider"], [{}]
        if tidl_dizini and os.path.isdir(tidl_dizini):
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TIDL derlemesi verildi ama TIDLExecutionProvider yok "
                                   "(Edge AI ortamı yüklü mü?)")
            saglayicilar.insert(0, "TIDLExecutionProvider")
            secenekler.insert(0, {"artifacts_folder": tidl_dizini})
        ayar = ort.SessionOptions()
        ayar.intra_op_num_threads = min(8, os.cpu_count() or 4)     # CPU'da kalan işlemler için
        self.oturum = ort.InferenceSession(model, ayar, providers=saglayicilar, provider_options=secenekler)
        self.girdi = self.oturum.get_inputs()[0].name
        self.saglayici = self.oturum.get_providers()[0]
        self.yolox = len(self.oturum.get_outputs()) == 3     # YOLOX: ham p3, p4, p5 başlıkları

    def karo_tespit(self, karo, esik):
        """Tek karo (en fazla 640x640). (kutular [N,4] xyxy, skorlar [N]) döndürür."""
        h, w = karo.shape[:2]
        tuval = np.full((KARO, KARO, 3), 114, np.uint8)
        tuval[:h, :w] = karo
        if self.yolox:                                               # NCHW float32, BGR, 0-255
            x = cv2.dnn.blobFromImage(tuval)
            kutular, skorlar = yolox_coz(self.oturum.run(None, {self.girdi: x}), esik)
            return np.clip(kutular, 0, [w, h, w, h]).astype(np.float32), skorlar
        x = cv2.dnn.blobFromImage(tuval, 1 / 255.0, swapRB=True)    # NCHW float32, RGB, 0-1
        cikti = self.oturum.run(None, {self.girdi: x})[0][0]
        if cikti.shape[-1] == 6:            # uçtan uca çıkış: [N, (x1,y1,x2,y2,skor,sınıf)]
            kutular, skorlar = cikti[:, :4], cikti[:, 4]
        elif cikti.shape[0] == 5:           # ham çıkış: [(cx,cy,w,h,skor), N]
            cx, cy, gw, gh, skorlar = cikti
            kutular = np.stack([cx - gw / 2, cy - gh / 2, cx + gw / 2, cy + gh / 2], axis=1)
        else:
            raise ValueError("Beklenmeyen model çıkışı: %s" % (cikti.shape,))
        secim = skorlar >= esik
        kutular = np.clip(kutular[secim], 0, [w, h, w, h])
        return kutular.astype(np.float32), skorlar[secim].astype(np.float32)


def yolox_coz(basliklar, esik):
    """YOLOX ham başlıkları (her biri 1x6xHxW: dx, dy, w, h, nesnelik, insan) -> (kutular xyxy, skorlar)."""
    kutular, skorlar = [], []
    for baslik in basliklar:
        _, n, gh, gw = baslik.shape
        adim = KARO // gh
        t = baslik[0].reshape(n, -1)
        skor = 1 / (1 + np.exp(-t[4])) / (1 + np.exp(-t[5]))
        secim = np.flatnonzero(skor >= esik)
        cx = (t[0, secim] + secim % gw) * adim
        cy = (t[1, secim] + secim // gw) * adim
        bw, bh = np.exp(t[2, secim]) * adim, np.exp(t[3, secim]) * adim
        kutular.append(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1))
        skorlar.append(skor[secim])
    return np.concatenate(kutular), np.concatenate(skorlar).astype(np.float32)


def karo_baslangiclari(uzunluk):
    """Son karo kenara yaslanır, böylece görüntünün tamamı kaplanır."""
    son = max(uzunluk - KARO, 0)
    baslangic = list(range(0, son + 1, ADIM))
    if baslangic[-1] != son:
        baslangic.append(son)
    return baslangic


def icerilenleri_sil(kutular, skorlar, icerme=0.6, alan_orani=0.65, skor_farki=0.15):
    """NMS'in kaçırdığı kopya kutuları atar. Skoru yüksek olandan başlayarak bir kutu şu dört durumdan
    birinde silinir:
    - parça: daha güçlü bir kutunun içinde, ondan belirgin küçük ve zayıf (ör. ayaklar),
    - kılıf: daha güçlü, küçük bir kutuyu neredeyse tamamen sarıyor ve belirgin zayıf,
    - grup: kendisinden güçlü en az iki ayrı kutuyu kaplıyor (iki insanı birden saran kutu).
    - iç içe: daha güçlü bir kutuyla, küçük olanın %90'ından fazlası örtüşüyor (skoru ne olursa olsun),
    Dip dibe duran iki insanın kutuları benzer boyutta ve güvende olduğu için ikisi de kalır."""
    tutulan = []
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    for i in np.argsort(-skorlar, kind="stable"):
        if tutulan:
            a, b = kutular[i], kutular[tutulan]
            w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
            h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
            kesisim, diger = w * h, alan[tutulan]
            zayif = skorlar[tutulan] - skorlar[i] >= skor_farki
            parca = (kesisim > icerme * alan[i]) & (alan[i] < alan_orani * diger) & zayif
            kilif = (kesisim > 0.9 * diger) & (alan[i] > diger) & zayif
            grup = (kesisim > icerme * diger).sum() >= 2
            icice = kesisim > 0.9 * np.minimum(alan[i], diger)
            if parca.any() or kilif.any() or grup or icice.any():
                continue
        tutulan.append(i)
    return kutular[tutulan], skorlar[tutulan]


def kumeleri_sil(kutular, skorlar, esik, ortusme=0.3, en_az=3):
    """Aynı noktaya yığılan kutuları teke indirir: güçlü bir kutuyla en az (en_az - 1) başka kutu,
    küçük olanın `ortusme` oranından fazla kesişiyorsa yalnız güçlü olan kalır. İki kutuluk
    komşuluklara dokunulmaz; yalnız skoru `esik` üstündeki (ekranda görünen) kutular sayılır."""
    atilan = np.zeros(len(skorlar), bool)
    gorunen = skorlar >= esik
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    for i in np.argsort(-skorlar, kind="stable"):
        if atilan[i] or not gorunen[i]:
            continue
        a = kutular[i]
        w = np.clip(np.minimum(a[2], kutular[:, 2]) - np.maximum(a[0], kutular[:, 0]), 0, None)
        h = np.clip(np.minimum(a[3], kutular[:, 3]) - np.maximum(a[1], kutular[:, 1]), 0, None)
        komsu = gorunen & ~atilan & (w * h > ortusme * np.minimum(alan, alan[i]))
        komsu[i] = False
        if komsu.sum() >= en_az - 1:
            atilan |= komsu
    return kutular[~atilan], skorlar[~atilan]


def nms(kutular, skorlar, iou=NMS_IOU):
    sira = np.argsort(-skorlar, kind="stable")
    tutulan = []
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    while sira.size:
        i, kalan = sira[0], sira[1:]
        tutulan.append(i)
        x1 = np.maximum(kutular[i, 0], kutular[kalan, 0])
        y1 = np.maximum(kutular[i, 1], kutular[kalan, 1])
        x2 = np.minimum(kutular[i, 2], kutular[kalan, 2])
        y2 = np.minimum(kutular[i, 3], kutular[kalan, 3])
        kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        sira = kalan[kesisim / (alan[i] + alan[kalan] - kesisim + 1e-9) <= iou]
    return kutular[tutulan], skorlar[tutulan]
