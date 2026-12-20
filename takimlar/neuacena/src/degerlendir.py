#!/usr/bin/env python3
"""test-seti/ uzerinde YOLOX-s-lite'i TIDL hizlandiricisinda calistirip sonuc.json yazar.

degerlendir.sh bu betigi cagirir. Elle denemek icin (kartta, root, Edge AI ortami yuklu):
  python3 src/degerlendir.py --model model --test-seti test-seti --sonuc /tmp/sonuc.json

Test seti bicimi (Test Seti Bicimleri, nesne tespiti):
  test-seti/siniflar.txt          her satirda bir sinif (0'dan baslar): arama_kurtarma, insan
  test-seti/goruntuler/<ad>.jpg
  test-seti/etiketler/<ad>.txt    YOLO: sinif xc yc w h (0-1 arasi), nesne yoksa bos dosya

Metrik: COCO kurallariyla mAP@0.5 (ana metrik) ve mAP@0.5:0.95 (ek metrik).
101 noktali enterpolasyon, resim ve sinif basina en fazla 100 tespit, IoU esikleri 0.50:0.05:0.95.
Model 3 sinifla egitildi (0 araba, 1 arama_kurtarma, 2 insan). Proje araba sinifini kullanmadigi icin
model ciktisi sinif adiyla siniflar.txt numaralarina eslenir, siniflar.txt'de olmayan (araba) tespitler atilir.
Hesap pycocotools'a bagimli degildir (kartta kurulum gerektirmesin diye), ayni kurallari uygular.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import onnxruntime as rt

try:
    import cv2
except ImportError:  # kartta OpenCV yoksa Pillow ile oku
    cv2 = None

GIRIS = 640
UZANTILAR = (".jpg", ".jpeg", ".png")
IOU_ESIKLERI = np.linspace(0.5, 0.95, 10)
GERI_CAGIRMA_NOKTALARI = np.linspace(0.0, 1.0, 101)
EN_FAZLA_TESPIT = 100
MODEL_SINIFLARI = ["araba", "arama_kurtarma", "insan"]  # modelin cikis numaralari 0, 1, 2


# ---------------------------------------------------------------- okuma ve on isleme
def resim_oku(yol):
    """BGR uint8 dondurur."""
    if cv2 is not None:
        img = cv2.imread(yol)
        if img is None:
            raise RuntimeError(f"resim okunamadi: {yol}")
        return img
    from PIL import Image
    return np.asarray(Image.open(yol).convert("RGB"))[:, :, ::-1].copy()


def yeniden_boyutla(img, w, h):
    if cv2 is not None:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def on_isle(img):
    """Egitim ve TIDL derlemesiyle AYNI: BGR, 0-255, oranli kucultme, sag/alt 114 dolgu, NCHW float32."""
    h, w = img.shape[:2]
    r = min(GIRIS / w, GIRIS / h)
    yeni = yeniden_boyutla(img, int(w * r + 0.5), int(h * r + 0.5))
    kanvas = np.full((GIRIS, GIRIS, 3), 114, np.uint8)
    kanvas[: yeni.shape[0], : yeni.shape[1]] = yeni
    return kanvas.transpose(2, 0, 1)[None].astype(np.float32), r


def etiket_oku(yol, w, h):
    """YOLO txt -> (N,4) piksel x1y1x2y2 ve (N,) sinif."""
    kutular, siniflar = [], []
    if os.path.isfile(yol):
        with open(yol, encoding="utf-8") as f:
            for satir in f:
                p = satir.split()
                if len(p) < 5:
                    continue
                c, xc, yc, bw, bh = int(p[0]), *map(float, p[1:5])
                kutular.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                siniflar.append(c)
    return np.array(kutular, np.float64).reshape(-1, 4), np.array(siniflar, np.int64)


# ---------------------------------------------------------------- model
def oturum_ac(model_klasoru, cpu):
    model = os.path.join(model_klasoru, "model.onnx")
    if cpu:
        return rt.InferenceSession(model, providers=["CPUExecutionProvider"]), "CPU"
    if "TIDLExecutionProvider" not in rt.get_available_providers():
        sys.exit("HATA: TIDLExecutionProvider yok. Root olarak ve /opt/t3-edgeai-env yuklu calistirin "
                 "(olcum/calistir.py bunu kendisi yapar). Yalniz CPU icin --cpu verin.")
    secenek = {"artifacts_folder": os.path.join(model_klasoru, "artifacts"), "debug_level": 0}
    sess = rt.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                               provider_options=[secenek, {}], sess_options=rt.SessionOptions())
    return sess, "TIDL"


def tespit(sess, ad, img, esik):
    x, r = on_isle(img)
    t = time.perf_counter()
    cikti = sess.run(None, {ad: x})
    model_ms = (time.perf_counter() - t) * 1000
    dets = np.asarray(cikti[0], np.float64).reshape(-1, 5)
    labels = np.asarray(cikti[1]).reshape(-1).astype(np.int64)
    k = dets[:, 4] >= esik
    dets, labels = dets[k], labels[k]
    sira = np.argsort(-dets[:, 4], kind="mergesort")
    return dets[sira, :4] / r, dets[sira, 4], labels[sira], model_ms


# ---------------------------------------------------------------- COCO tarzi mAP
def iou_matrisi(a, b):
    """COCO gibi: alan = w*h (piksel +1 yok)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kesisim / np.maximum(alan_a[:, None] + alan_b[None, :] - kesisim, 1e-12)


def sinif_ap(ornekler, c):
    """Bir sinif icin her IoU esiginde AP (101 nokta). GT yoksa None."""
    skorlar, eslesme, gt_sayisi = [], [], 0
    for o in ornekler:
        g = o["gt_kutu"][o["gt_sinif"] == c]
        m = o["kutu"][o["sinif"] == c]
        s = o["skor"][o["sinif"] == c]
        gt_sayisi += len(g)
        sira = np.argsort(-s, kind="mergesort")[:EN_FAZLA_TESPIT]  # COCO: resim ve sinif basina 100
        m, s = m[sira], s[sira]
        iou = iou_matrisi(m, g)
        tp = np.zeros((len(IOU_ESIKLERI), len(m)), bool)
        for t, esik in enumerate(IOU_ESIKLERI):
            kullanildi = np.zeros(len(g), bool)
            for i in range(len(m)):
                en_iyi, j_en = min(esik, 1 - 1e-10), -1
                for j in range(len(g)):
                    if kullanildi[j] or iou[i, j] < en_iyi:
                        continue
                    en_iyi, j_en = iou[i, j], j
                if j_en >= 0:
                    kullanildi[j_en] = True
                    tp[t, i] = True
        skorlar.append(s)
        eslesme.append(tp)
    if gt_sayisi == 0:
        return None
    s = np.concatenate(skorlar) if skorlar else np.zeros(0)
    tp = np.concatenate(eslesme, axis=1) if eslesme else np.zeros((len(IOU_ESIKLERI), 0), bool)
    sira = np.argsort(-s, kind="mergesort")
    tp = tp[:, sira]
    aplar = []
    for t in range(len(IOU_ESIKLERI)):
        tps = np.cumsum(tp[t]).astype(np.float64)
        fps = np.cumsum(~tp[t]).astype(np.float64)
        rc = tps / gt_sayisi
        pr = tps / np.maximum(tps + fps, np.spacing(1))
        for i in range(len(pr) - 1, 0, -1):  # kesinligi sagdan sola tekduze yap
            pr[i - 1] = max(pr[i - 1], pr[i])
        q = np.zeros(len(GERI_CAGIRMA_NOKTALARI))
        idx = np.searchsorted(rc, GERI_CAGIRMA_NOKTALARI, side="left")
        for k, j in enumerate(idx):
            if j < len(pr):
                q[k] = pr[j]
        aplar.append(q.mean())
    return np.array(aplar)


def kesinlik_duyarlilik(ornekler, siniflar, esik):
    """Skor >= esik tespitlerde, IoU 0.5 ile sinif bazinda eslesip toplam P ve R."""
    tp = fp = gt = 0
    for o in ornekler:
        for c in range(len(siniflar)):
            g = o["gt_kutu"][o["gt_sinif"] == c]
            k = (o["sinif"] == c) & (o["skor"] >= esik)
            m = o["kutu"][k][np.argsort(-o["skor"][k], kind="mergesort")]
            iou = iou_matrisi(m, g)
            kullanildi = np.zeros(len(g), bool)
            for i in range(len(m)):
                aday = np.where(~kullanildi & (iou[i] >= 0.5))[0] if len(g) else []
                if len(aday):
                    kullanildi[aday[np.argmax(iou[i, aday])]] = True
                    tp += 1
                else:
                    fp += 1
            gt += len(g)
    return tp / max(tp + fp, 1), tp / max(gt, 1)


# ---------------------------------------------------------------- ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model.onnx ve artifacts/ iceren klasor")
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--sonuc", required=True, help="yazilacak sonuc.json")
    ap.add_argument("--esik", type=float, default=0.05, help="mAP icin en dusuk skor (TIDL ile ayni)")
    ap.add_argument("--pr-esik", type=float, default=0.3, help="precision/recall icin skor esigi")
    ap.add_argument("--cpu", action="store_true", help="hizlandiricisiz, yalniz CPU (karsilastirma icin)")
    a = ap.parse_args()

    with open(os.path.join(a.test_seti, "siniflar.txt"), encoding="utf-8") as f:
        siniflar = [s.strip() for s in f if s.strip()]
    yollar = sorted(y for y in glob.glob(os.path.join(a.test_seti, "goruntuler", "*"))
                    if y.lower().endswith(UZANTILAR))
    if not yollar:
        sys.exit("HATA: test-seti/goruntuler/ altinda resim yok")

    bilinmeyen = [s for s in siniflar if s not in MODEL_SINIFLARI]
    if bilinmeyen:
        sys.exit(f"HATA: siniflar.txt'de modelde olmayan sinif: {bilinmeyen}")
    # model sinif no -> test seti sinif no (-1: kullanilmiyor, atilir)
    esleme = np.array([siniflar.index(m) if m in siniflar else -1 for m in MODEL_SINIFLARI])

    sess, hizlandirici = oturum_ac(a.model, a.cpu)
    ad = sess.get_inputs()[0].name
    print(f"hizlandirici: {hizlandirici}, {len(yollar)} resim, siniflar: {siniflar}", flush=True)

    bos = np.full((480, 640, 3), 114, np.uint8)  # isinma (ilk calismalar olcume girmesin)
    for _ in range(5):
        tespit(sess, ad, bos, a.esik)

    ornekler, uctan_uca_ms, model_ms, tahminler = [], [], [], []
    for yol in yollar:
        t0 = time.perf_counter()
        img = resim_oku(yol)
        kutu, skor, sinif, ms = tespit(sess, ad, img, a.esik)
        sinif = esleme[np.clip(sinif, 0, len(esleme) - 1)]
        k = sinif >= 0
        kutu, skor, sinif = kutu[k], skor[k], sinif[k]
        uctan_uca_ms.append((time.perf_counter() - t0) * 1000)
        model_ms.append(ms)
        h, w = img.shape[:2]
        ad_kok = os.path.splitext(os.path.basename(yol))[0]
        gt_kutu, gt_sinif = etiket_oku(os.path.join(a.test_seti, "etiketler", ad_kok + ".txt"), w, h)
        ornekler.append({"kutu": kutu, "skor": skor, "sinif": sinif, "gt_kutu": gt_kutu, "gt_sinif": gt_sinif})
        tahminler.append({"resim": os.path.basename(yol),
                          "tespitler": [{"sinif": siniflar[int(c)],
                                         "skor": round(float(s), 4),
                                         "kutu_x1y1x2y2": [round(float(v), 1) for v in k]}
                                        for k, s, c in zip(kutu, skor, sinif)]})

    sinif_ap_tablosu = {}
    for c, isim in enumerate(siniflar):
        ap_c = sinif_ap(ornekler, c)
        if ap_c is not None:  # test setinde ornegi olmayan sinif ortalamaya girmez (COCO gibi)
            sinif_ap_tablosu[isim] = ap_c
    if not sinif_ap_tablosu:
        sys.exit("HATA: test setinde hic etiket yok")
    map50 = float(np.mean([v[0] for v in sinif_ap_tablosu.values()]))
    map5095 = float(np.mean([v.mean() for v in sinif_ap_tablosu.values()]))
    p, r = kesinlik_duyarlilik(ornekler, siniflar, a.pr_esik)

    ort = float(np.mean(uctan_uca_ms))
    ek = {"mAP@0.5:0.95": round(map5095, 4),
          f"precision@{a.pr_esik}": round(p, 4),
          f"recall@{a.pr_esik}": round(r, 4),
          "model_gecikme_ort_ms": round(float(np.mean(model_ms)), 2),
          "hizlandirici_tidl": 1 if hizlandirici == "TIDL" else 0}
    for isim, v in sinif_ap_tablosu.items():
        ek[f"AP@0.5_{isim}"] = round(float(v[0]), 4)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(1000.0 / ort, 2),
        "gecikme_ort_ms": round(ort, 2),
        "gecikme_p95_ms": round(float(np.percentile(uctan_uca_ms, 95)), 2),
        "ornek_sayisi": len(yollar),
        "ek_metrikler": ek,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
    with open(a.sonuc, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    with open(os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), "tahminler.json"), "w", encoding="utf-8") as f:
        json.dump(tahminler, f, ensure_ascii=False)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
