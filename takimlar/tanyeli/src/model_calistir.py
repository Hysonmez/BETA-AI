"""Model yukleme, on isleme ve YOLO11 kafa cozumu (numpy). Kart ve bilgisayar ortak kullanir."""
import os
import cv2
import numpy as np

ADIMLAR = (8, 16, 32)


def hazirla(kare, h, w):
    """Oran koruyarak kucultur, kenarlari gri doldurur. (tensor, olcek, sol, ust) dondurur."""
    H, W = kare.shape[:2]
    s = min(h / H, w / W)
    nh, nw = round(H * s), round(W * s)
    ust, sol = (h - nh) // 2, (w - nw) // 2
    tuval = np.full((h, w, 3), 114, np.uint8)
    tuval[ust:ust + nh, sol:sol + nw] = cv2.resize(kare, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = tuval[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), s, sol, ust


def coz(cikislar, s, sol, ust, sekil, esik=0.35, iou=0.5, en_cok=20):
    """6 ham cikisi [x1,y1,x2,y2,skor] listesine cevirir (orijinal kare pikselleri)."""
    kutular, skorlar = [], []
    logit = np.log(esik / (1 - esik))
    for i, adim in enumerate(ADIMLAR):
        kutu, sinif = cikislar[2 * i][0], cikislar[2 * i + 1][0]
        enb = sinif.max(0)
        ys, xs = np.nonzero(enb > logit)  # once esik: DFL yalnizca adaylarda hesaplanir
        if len(ys) == 0:
            continue
        d = kutu[:, ys, xs].reshape(4, 16, -1)
        d = np.exp(d - d.max(1, keepdims=True))
        d = (d / d.sum(1, keepdims=True) * np.arange(16)[None, :, None]).sum(1)
        cx, cy = xs + 0.5, ys + 0.5
        kutular.append(np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], 1) * adim)
        skorlar.append(1 / (1 + np.exp(-enb[ys, xs])))
    if not kutular:
        return []
    k, p = np.concatenate(kutular), np.concatenate(skorlar)
    k = (k - [sol, ust, sol, ust]) / s
    k[:, [0, 2]] = k[:, [0, 2]].clip(0, sekil[1])
    k[:, [1, 3]] = k[:, [1, 3]].clip(0, sekil[0])
    sira, sonuc = p.argsort()[::-1], []
    alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    while len(sira) and len(sonuc) < en_cok:
        a, kalan = sira[0], sira[1:]
        sonuc.append([*(round(float(v), 1) for v in k[a]), round(float(p[a]), 3)])
        g = np.minimum(k[a, 2:], k[kalan, 2:]) - np.maximum(k[a, :2], k[kalan, :2])
        kes = g.clip(0).prod(1)
        sira = kalan[kes / (alan[a] + alan[kalan] - kes + 1e-9) < iou]
    return sonuc


class Model:
    """artifacts klasoru derlenmisse hizlandirici, degilse islemci."""

    def __init__(self, onnx, artifacts=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        hizli = bool(artifacts) and os.path.exists(os.path.join(artifacts, "allowedNode.txt"))
        if hizli:
            # Derlemedeki dugum numaralari tutsun diye ORT grafi degistirmemeli
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            sec = {"artifacts_folder": artifacts}
            if os.environ.get("TIDL_TOOLS_PATH"):  # yalnizca bilgisayarda benzetim
                sec["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
            self.oturum = ort.InferenceSession(
                onnx, so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[sec, {}])
            hizli = "TIDLExecutionProvider" in self.oturum.get_providers()
        else:
            self.oturum = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
        self.donanim = "hizlandirici" if hizli else "islemci"
        g = self.oturum.get_inputs()[0]
        self.ad, (self.h, self.w) = g.name, g.shape[2:]

    def bul(self, kare, esik=0.35):
        x, s, sol, ust = hazirla(kare, self.h, self.w)
        return coz(self.oturum.run(None, {self.ad: x}), s, sol, ust, kare.shape, esik)
