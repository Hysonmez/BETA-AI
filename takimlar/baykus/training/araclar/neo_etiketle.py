"""Sabit kamerayla çekilmiş kendi Neo kayıtlarımızı yarı otomatik etiketler.

Kamera sabitken sahnede hareket eden tek şey Neo'dur (ofis kaydı, 24.11.2026):
  1) Arka plan çıkarma (MOG2) ile hareket eden lekeler bulunur.
  2) Bir leke, modelin düşük eşikteki (0,05) bir tespitiyle örtüşürse ya da bir önceki Neo konumunun
     yakınında ve benzer boydaysa Neo sayılır. Kutu olarak örtüşen tespitin kutusu, yoksa lekenin kutusu.
  3) Neo havada durunca MOG2 onu arka plana katar (leke kaybolur): o zaman son konumun yakınındaki
     model tespiti kullanılır (en fazla 2 sn).
  4) Kamera oynatılırsa (görüntünün geneli değişir) arka plan sıfırlanır, 1 sn etiket üretilmez.
Çıktı: egitim/cikti/neo_etiket/<kayıt>.json  {"kareler": {kare_no: [x1, y1, x2, y2, kaynak]}, ...}
kaynak: "hareket+model", "hareket", "model" (güven sırası). Etiketler eğitimden önce gözle denetlenir.

Kullanım: python araclar/neo_etiketle.py veri/kendi/neo/*.mp4 [--model dut_halmstad_v1]
"""

import argparse
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "araclar"))
_argv, sys.argv = sys.argv, [sys.argv[0]]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ekran_dene import model_yukle  # noqa: E402
from yolox.data import ValTransform  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

sys.argv = _argv
OLCEK = 0.5  # hareket analizi yarım çözünürlükte (960x540)


def ortusur(a, b, pay=0.0):
    return a[0] - pay < b[2] and b[0] - pay < a[2] and a[1] - pay < b[3] and b[1] - pay < a[3]


def merkez(k):
    return (k[0] + k[2]) / 2, (k[1] + k[3]) / 2


def boy(k):
    return max(k[2] - k[0], k[3] - k[1], 1.0)


@torch.no_grad()
def etiketle(video: Path, model, cihaz, tf):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 240 else 30.0  # avfoundation kayıtlarında zaman tabanı bozuk görünebiliyor
    mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    onceki_gri, son, son_t, hareket_t, bekle_bitis = None, None, -99.0, -99.0, -1
    etiket, sayac, n = {}, {"hareket+model": 0, "hareket": 0, "model": 0, "kamera_oynadi": 0}, -1
    en = boy_ = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        n += 1
        t = n / fps
        boy_, en = img.shape[:2]
        kucuk = cv2.resize(img, None, fx=OLCEK, fy=OLCEK)
        gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        # kamera oynadı mı: sahnenin geneli değiştiyse arka plan modeli sıfırlanır
        if onceki_gri is not None and float(np.median(cv2.absdiff(gri, onceki_gri))) > 4:
            mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)
            bekle_bitis, son = n + int(fps), None
            sayac["kamera_oynadi"] += 1
        onceki_gri = gri
        maske = mog.apply(kucuk)
        if n < bekle_bitis or n < 30:  # arka plan öğrenilirken etiket yok
            continue
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek, iterations=2)
        lekeler = []
        for c in cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if 60 <= w * h <= 12000 and 0.25 <= w / max(h, 1) <= 5:
                lekeler.append([v / OLCEK for v in (x, y, x + w, y + h)])
        x_, _ = tf(img, None, (640, 640))
        r = min(640 / boy_, 640 / en)
        out = postprocess(model(torch.from_numpy(x_)[None].float().to(cihaz)).cpu(), 1, 0.05, 0.65)[0]
        tespitler = [] if out is None else [(float(o[4] * o[5]), [float(v) / r for v in o[:4]]) for o in out.numpy()]
        secim = None
        # 1) hareket + model
        aday = [(s, k, lk) for lk in lekeler for s, k in tespitler if ortusur(lk, k, pay=10)]
        if aday:
            s, k, lk = max(aday, key=lambda a: a[0])
            secim = (k, "hareket+model")
        # 2) yalnız hareket ama önceki Neo'nun yakınında ve benzer boyda
        elif lekeler and son is not None and t - son_t < 1.0:
            sx, sy = merkez(son)
            yakin = [lk for lk in lekeler if np.hypot(merkez(lk)[0] - sx, merkez(lk)[1] - sy) < 2.5 * boy(son)
                     and 0.4 < boy(lk) / boy(son) < 2.5]
            if yakin:
                lk = min(yakin, key=lambda q: np.hypot(merkez(q)[0] - sx, merkez(q)[1] - sy))
                secim = (lk, "hareket")
        # 3) havada duruyor: son konumun yakınındaki model tespiti (son HAREKETLİ görülmeden en fazla 3 sn;
        #    yalnız modele dayanarak zincirleme sürüp sabit bir nesneye kaymasın)
        if secim is None and son is not None and t - son_t < 0.5 and t - hareket_t < 3.0:
            sx, sy = merkez(son)
            yakin = [(s, k) for s, k in tespitler if np.hypot(merkez(k)[0] - sx, merkez(k)[1] - sy) < boy(son)
                     and 0.5 < boy(k) / boy(son) < 2]
            if yakin:
                secim = (max(yakin)[1], "model")
        if secim is not None:
            k, kaynak = secim
            son, son_t = k, t
            if kaynak != "model":
                hareket_t = t
            etiket[n] = [round(v, 1) for v in k] + [kaynak]
            sayac[kaynak] += 1
    return {"video": str(video), "fps": fps, "en": en, "boy": boy_, "kare_sayisi": n + 1,
            "sayac": sayac, "kareler": etiket}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videolar", nargs="+", type=Path)
    ap.add_argument("--model", default="dut_halmstad_v1")
    ap.add_argument("--cihaz", default="mps")
    a = ap.parse_args()
    cihaz = torch.device(a.cihaz)
    model = model_yukle(a.model, cihaz)
    tf = ValTransform(legacy=False)
    cikti = KOK / "egitim" / "cikti" / "neo_etiket"
    cikti.mkdir(parents=True, exist_ok=True)
    for v in a.videolar:
        d = etiketle(v, model, cihaz, tf)
        (cikti / f"{v.stem}.json").write_text(json.dumps(d, ensure_ascii=False))
        print(f"{v.name}: {d['kare_sayisi']} kare, etiketli {len(d['kareler'])} — {d['sayac']}", flush=True)


if __name__ == "__main__":
    main()
