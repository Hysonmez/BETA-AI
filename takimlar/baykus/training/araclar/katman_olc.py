"""Canlı kip doğrulama katmanlarının ayarı için video ölçümü (Mac, ORT; kartın canlı kipinin yaklaşık taklidi).

Her videoda kare kare: tespit (teslim modeli QAT s-lite, QDQ ONNX) → basit tek hedef izleyici (kartın izleyicisiyle aynı
eşikler: başlatma 0,3, takip 0,1, kapı max(60, 4×boy), 0,6 sn kayıpta bırak) → kilitli hedefin sınıflandırıcı
p(drone)'u ve kutusu. Sonuç JSON'a yazılır; katman kararları ayrı (katman_karar.py) hesaplanır.

Kullanım:
  .venv/bin/python araclar/katman_olc.py --cikti egitim/cikti/katman/halmstad_val.json \
      veri/halmstad/.../Data/Video_V/V_BIRD_004.mp4 ...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "araclar"))
from siniflayici_veri import kirp  # noqa: E402  (kartla aynı kırpma kuralı)

B = 640
NMS = 0.65
BASLAT, TAKIP, KAYIP_SN = 0.3, 0.1, 0.6


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Dedektor:
    def __init__(self, onnx: Path):
        self.s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        self.adlar = [o.name for o in self.s.get_outputs()]
        self.u8 = "uint8" in self.s.get_inputs()[0].type

    def __call__(self, img):
        H, W = img.shape[:2]
        oran = min(B / H, B / W)
        r = cv2.resize(img, (int(W * oran), int(H * oran)), interpolation=cv2.INTER_LINEAR)
        pad = np.full((B, B, 3), 114, np.uint8)
        pad[: r.shape[0], : r.shape[1]] = r
        x = pad.transpose(2, 0, 1)[None]
        cik = dict(zip(self.adlar, self.s.run(None, {"images": x if self.u8 else x.astype(np.float32)})))
        K, S = [], []
        for st in (8, 16, 32):
            k = cik[f"kutu{st}"][0]
            sk = sig(cik[f"guven{st}"][0, 0]) * sig(cik[f"sinif{st}"][0, 0])
            h, w = sk.shape
            yy, xx = np.mgrid[0:h, 0:w]
            cx, cy = (k[0] + xx) * st, (k[1] + yy) * st
            bw, bh = np.exp(np.clip(k[2], -10, 10)) * st, np.exp(np.clip(k[3], -10, 10)) * st
            m = sk >= TAKIP
            K.append(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)[m])
            S.append(sk[m])
        k, s = np.concatenate(K) / oran, np.concatenate(S)
        sira = np.argsort(-s, kind="stable")
        tut = []
        while len(sira):
            i = sira[0]
            tut.append(i)
            if len(sira) == 1:
                break
            d = sira[1:]
            x1 = np.maximum(k[i, 0], k[d, 0]); y1 = np.maximum(k[i, 1], k[d, 1])
            x2 = np.minimum(k[i, 2], k[d, 2]); y2 = np.minimum(k[i, 3], k[d, 3])
            ke = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            a = (k[i, 2] - k[i, 0]) * (k[i, 3] - k[i, 1]); b = (k[d, 2] - k[d, 0]) * (k[d, 3] - k[d, 1])
            sira = d[ke / (a + b - ke + 1e-9) <= NMS]
        # canlı kip: kare alanının %15'inden büyük kutular atılır
        alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
        tut = [i for i in tut if alan[i] <= 0.15 * W * H]
        return k[tut], s[tut]


class Siniflayici:
    def __init__(self, onnx: Path):
        self.s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        self.ad = self.s.get_inputs()[0].name

    def p_drone(self, img, kutu) -> float:
        c = kirp(img, *kutu).transpose(2, 0, 1)[None].astype(np.float32)
        l = self.s.run(None, {self.ad: c})[0][0]
        e = np.exp(l - l.max())
        return float(e[0] / e.sum())


def izle(video: Path, ded: Dedektor, sin: Siniflayici, adim: int):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kareler, son, i = [], None, -1
    while True:
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        if i % adim:
            continue
        t = i / fps
        k, s = ded(img)
        sec = None
        if son is not None and t - son["t"] <= KAYIP_SN:
            cx, cy, bw, bh = son["c"]
            kapi = max(60.0, 4.0 * max(bw, bh)) * (1.0 + 2.0 * (t - son["t"]))
            px, py = cx + son["v"][0] * (t - son["t"]), cy + son["v"][1] * (t - son["t"])
            en = None
            for j in range(len(s)):
                d = math.hypot((k[j, 0] + k[j, 2]) / 2 - px, (k[j, 1] + k[j, 3]) / 2 - py)
                if d <= kapi and (en is None or d < en[0]):
                    en = (d, j)
            if en is not None:
                sec = en[1]
        else:
            son = None
        yeni = False
        if sec is None and son is None and len(s) and s.max() >= BASLAT:
            sec, yeni = int(np.argmax(s)), True
        if sec is None:
            kareler.append({"t": round(t, 3), "kilit": False, "n": int((s >= 0.3).sum())})
            continue
        kb = k[sec]
        c = ((kb[0] + kb[2]) / 2, (kb[1] + kb[3]) / 2, kb[2] - kb[0], kb[3] - kb[1])
        if son is None or yeni:
            v = (0.0, 0.0)
        else:
            dt = max(t - son["t"], 1e-3)
            v = (0.6 * son["v"][0] + 0.4 * (c[0] - son["c"][0]) / dt, 0.6 * son["v"][1] + 0.4 * (c[1] - son["c"][1]) / dt)
        son = {"t": t, "c": c, "v": v}
        kareler.append({"t": round(t, 3), "kilit": True, "yeni": yeni, "s": round(float(s[sec]), 4),
                        "kutu": [round(float(x), 1) for x in kb], "p": round(sin.p_drone(img, kb), 4),
                        "n": int((s >= 0.3).sum())})
    cap.release()
    return {"fps": fps / adim, "kareler": kareler}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videolar", nargs="+", type=Path)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=KOK / "tidl-derleme/modeller/s_lite_qat_v2_son_u8.onnx")
    ap.add_argument("--siniflayici", type=Path, default=KOK / "egitim/cikti/siniflayici_v1/siniflayici.onnx")
    ap.add_argument("--adim", type=int, default=1, help="her N. kare (uzun videolar için)")
    a = ap.parse_args()
    ded, sin = Dedektor(a.model), Siniflayici(a.siniflayici)
    sonuc = json.loads(a.cikti.read_text()) if a.cikti.exists() else {}
    for v in a.videolar:
        if v.name in sonuc:
            continue
        sonuc[v.name] = izle(v, ded, sin, a.adim)
        kl = sum(f["kilit"] for f in sonuc[v.name]["kareler"])
        print(f"{v.name}: {len(sonuc[v.name]['kareler'])} kare, kilitli {kl}", flush=True)
        a.cikti.parent.mkdir(parents=True, exist_ok=True)
        a.cikti.write_text(json.dumps(sonuc))


if __name__ == "__main__":
    main()
