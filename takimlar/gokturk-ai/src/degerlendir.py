"""GEM-SWARM değerlendirme betiği: üç modeli test-seti/ üzerinde T3-GEM-O1'de çalıştırır, sonuc.json yazar.

Ana metrik: optik kanal sağlığı modelinin (gerçek sensör verisi) macro-F1 değeri.
Ek metrikler: RF bağlantı sağlığı modeli (macro-F1, doğruluk) ve YOLOv8n İHA tespiti (mAP@0.5, P/R/F1).

Yalnızca numpy, onnxruntime ve Pillow kullanır; internet gerekmez. Tüm modeller CPU'da
(CPUExecutionProvider) çalışır.

Kullanım:
  python3 src/degerlendir.py --test-seti test-seti --model-dizini model --cikti cikti/
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from optik_tahmin import ozellik_matrisi  # noqa: E402

SINIFLAR = ["HEALTHY", "DEGRADED", "FAILED"]


def oturum(yol, is_parcacigi=0):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if is_parcacigi:
        so.intra_op_num_threads = is_parcacigi
    return ort.InferenceSession(str(yol), sess_options=so, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------- sınıflandırma metrikleri
def karisiklik(y, p, k=3):
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        cm[int(a), int(b)] += 1
    return cm


def sinif_metrikleri(y, p, onek):
    cm = karisiklik(y, p)
    tp = np.diag(cm).astype(float)
    destek, tahmin = cm.sum(1), cm.sum(0)
    rec = np.divide(tp, destek, out=np.zeros(3), where=destek > 0)
    pre = np.divide(tp, tahmin, out=np.zeros(3), where=tahmin > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros(3), where=(pre + rec) > 0)
    m = {
        f"{onek}_macro_f1": float(f1.mean()),
        f"{onek}_accuracy": float(tp.sum() / cm.sum()),
        f"{onek}_balanced_accuracy": float(rec[destek > 0].mean()),
        f"{onek}_failed_as_healthy_rate": float(cm[2, 0] / destek[2]) if destek[2] else 0.0,
    }
    for i, ad in enumerate(SINIFLAR):
        m[f"{onek}_recall_{ad.lower()}"] = float(rec[i])
    return m, cm


def yuzdelik(x, q):
    return float(np.percentile(np.asarray(x), q)) if len(x) else 0.0


# ---------------------------------------------------------------- 1) optik model (ana metrik)
def optik_degerlendir(test_seti, model_dizini, cikti):
    with open(test_seti / "optik.csv", newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    ham = np.array([[float(r[k]) for k in ("signal_mean", "signal_std", "signal_amplitude",
                                            "ambient_lux", "saturation_ratio")] for r in satirlar])
    y = np.array([int(r["gercek_sinif"]) for r in satirlar])
    s = oturum(model_dizini / "optik_rf_v2.onnx", 1)

    # Kartta olduğu gibi: her 1 s raporu tek tek gelir, özellik çıkarımı + çıkarım birlikte ölçülür.
    for i in range(5):                                       # ısınma
        s.run(None, {"input": ozellik_matrisi(ham[i:i + 1])})
    tahmin, olasilik, sure = [], [], []
    for i in range(len(ham)):
        t0 = time.perf_counter()
        etiket, p = s.run(None, {"input": ozellik_matrisi(ham[i:i + 1])})
        sure.append((time.perf_counter() - t0) * 1000)
        tahmin.append(int(etiket[0]))
        olasilik.append(p[0])
    tahmin = np.array(tahmin)
    m, cm = sinif_metrikleri(y, tahmin, "optik")
    m["optik_gecikme_medyan_ms"] = float(np.median(sure))   # kapsam: özellik çıkarımı + ONNX çıkarımı, tek rapor

    with open(cikti / "optik_tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "experiment_family", "gercek", "tahmin", "p_healthy", "p_degraded", "p_failed"])
        for r, t, p in zip(satirlar, tahmin, olasilik):
            w.writerow([r["session_id"], r["experiment_family"], SINIFLAR[int(r["gercek_sinif"])], SINIFLAR[t],
                        *[f"{v:.4f}" for v in p]])
    print(f"[optik] {len(y)} örnek | macro-F1 {m['optik_macro_f1']:.4f} | doğruluk {m['optik_accuracy']:.4f} "
          f"| ort {np.mean(sure):.3f} ms")
    print("[optik] karışıklık matrisi (satır gerçek, sütun tahmin; HEALTHY/DEGRADED/FAILED):")
    for satir in cm:
        print("        ", " ".join(f"{v:5d}" for v in satir))
    return m, sure, len(y)


# ---------------------------------------------------------------- 2) RF bağlantı sağlığı
RF_OZELLIK = ["aoi_s", "since_last_rx_s", "loss_rate_w", "loss_rate_short", "lat_mean_w_s",
              "lat_p95_w_s", "lat_mean_short_s", "jitter_w_s", "max_seq_gap_w"]


def rf_degerlendir(test_seti, model_dizini):
    with open(test_seti / "rf_baglanti.csv", newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    x = np.array([[float(r[k]) for k in RF_OZELLIK] for r in satirlar], dtype=np.float32)
    y = np.array([int(r["sinif"]) for r in satirlar])
    s = oturum(model_dizini / "rf_baglanti.onnx", 1)
    t0 = time.perf_counter()
    etiket, _ = s.run(None, {"features": x})
    toplu_ms = (time.perf_counter() - t0) * 1000
    tekil = []
    for i in range(0, min(len(x), 500)):                     # kartta karar başına tek satır gelir
        t1 = time.perf_counter()
        s.run(None, {"features": x[i:i + 1]})
        tekil.append((time.perf_counter() - t1) * 1000)
    m, _ = sinif_metrikleri(y, np.asarray(etiket), "rf")
    m = {k: v for k, v in m.items() if not k.endswith("failed_as_healthy_rate")}
    m["rf_gecikme_ort_ms"] = float(np.mean(tekil))
    m["rf_gecikme_medyan_ms"] = float(np.median(tekil))
    m["rf_gecikme_p95_ms"] = yuzdelik(tekil, 95)             # kapsam: tek satır ONNX çıkarımı (toplu çağrı ısınma sayılır)
    m["rf_ornek_sayisi"] = float(len(y))
    print(f"[rf]    {len(y)} karar | macro-F1 {m['rf_macro_f1']:.4f} | doğruluk {m['rf_accuracy']:.4f} "
          f"| toplu {toplu_ms:.1f} ms, tekil ort {np.mean(tekil):.3f} ms")
    return m


# ---------------------------------------------------------------- 3) YOLOv8n İHA tespiti
def goruntu_ac(yol):
    try:
        from PIL import Image
        return Image.open(yol).convert("RGB")
    except ImportError:
        import cv2                                           # Pillow yoksa
        from types import SimpleNamespace
        return SimpleNamespace(cv=cv2.cvtColor(cv2.imread(str(yol)), cv2.COLOR_BGR2RGB))


def letterbox(im, boyut=640):
    """Canlı sistemdekiyle (iha_tespit.py) aynı ön işleme: RGB, 0-1, gri (114) dolgu."""
    if hasattr(im, "cv"):
        import cv2
        h, w = im.cv.shape[:2]
        r = min(boyut / w, boyut / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        tuval = np.full((boyut, boyut, 3), 114, np.uint8)
        px, py = (boyut - nw) // 2, (boyut - nh) // 2
        tuval[py:py + nh, px:px + nw] = cv2.resize(im.cv, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return tuval.astype(np.float32).transpose(2, 0, 1)[None] / 255.0, r, px, py, w, h
    from iha_tespit import letterbox as lb
    x, r, px, py = lb(im, boyut)
    return x, r, px, py, im.size[0], im.size[1]


def nms(kutu, skor, esik):
    sira = skor.argsort()[::-1]
    alan = (kutu[:, 2] - kutu[:, 0]) * (kutu[:, 3] - kutu[:, 1])
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        xx0 = np.maximum(kutu[i, 0], kutu[sira[1:], 0])
        yy0 = np.maximum(kutu[i, 1], kutu[sira[1:], 1])
        xx1 = np.minimum(kutu[i, 2], kutu[sira[1:], 2])
        yy1 = np.minimum(kutu[i, 3], kutu[sira[1:], 3])
        kes = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        sira = sira[1:][kes / (alan[i] + alan[sira[1:]] - kes + 1e-9) < esik]
    return tut


def iou(a, b):
    xx0, yy0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    xx1, yy1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (aa[:, None] + bb[None, :] - kes + 1e-9)


def eslestir(tahmin, skor, gercek, esik=0.5):
    """Skor sırasıyla açgözlü eşleştirme; her gerçek kutu en fazla bir tahminle eşleşir."""
    dogru = np.zeros(len(tahmin), bool)
    if len(tahmin) and len(gercek):
        m = iou(tahmin, gercek)
        kullanildi = np.zeros(len(gercek), bool)
        for i in np.argsort(-skor):
            j = int(np.argmax(np.where(kullanildi, -1, m[i])))
            if not kullanildi[j] and m[i, j] >= esik:
                dogru[i], kullanildi[j] = True, True
    return dogru


def ap_hesapla(dogru, skor, n_gercek):
    """101 noktalı enterpolasyonla AP (COCO / Ultralytics yöntemi)."""
    if n_gercek == 0 or len(skor) == 0:
        return 0.0
    sira = np.argsort(-skor)
    tp = np.cumsum(dogru[sira])
    fp = np.cumsum(~dogru[sira])
    recall = tp / n_gercek
    precision = tp / (tp + fp)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def calisma_son_islem(cikis, r, px, py, conf, nms_esik):
    """Canlı sistemdeki son işleme: güven eşiği, kutu dönüşümü, orijinal ölçeğe geri alma, NMS."""
    cx, cy, bw, bh, sk = cikis
    m = sk >= conf
    k = np.stack([cx[m] - bw[m] / 2, cy[m] - bh[m] / 2, cx[m] + bw[m] / 2, cy[m] + bh[m] / 2], 1)
    k[:, [0, 2]] = (k[:, [0, 2]] - px) / r
    k[:, [1, 3]] = (k[:, [1, 3]] - py) / r
    s2 = sk[m]
    return k, s2, (nms(k, s2, nms_esik) if len(s2) else [])


def iha_degerlendir(test_seti, model_dizini, cikti, conf_map=0.001, nms_map=0.7, conf_calisma=0.2, nms_calisma=0.5):
    goruntuler = sorted((test_seti / "goruntuler").glob("*.jpg"))
    s = oturum(model_dizini / "iha_yolov8n.onnx")
    giris = s.get_inputs()[0].name
    tum_dogru, tum_skor, n_gercek = [], [], 0
    tp_c = fp_c = fn_c = 0
    sure, kayit = [], []
    on_ms, son_ms, uctan_ms = [], [], []
    if goruntuler:                                             # ısınma: ölçüme katılmaz
        x0 = letterbox(goruntu_ac(goruntuler[0]))[0]
        for _ in range(3):
            s.run(None, {giris: x0})
    for k, yol in enumerate(goruntuler):
        ta = time.perf_counter()
        im = goruntu_ac(yol)                                   # ön işleme: JPEG çözme + letterbox
        x, r, px, py, w, h = letterbox(im)
        t0 = time.perf_counter()
        cikis = s.run(None, {giris: x})[0][0]                  # (5, 8400): cx, cy, w, h, skor
        t1 = time.perf_counter()
        sure.append((t1 - t0) * 1000)
        k2, s2, tut2 = calisma_son_islem(cikis, r, px, py, conf_calisma, nms_calisma)   # canlıdaki son işleme
        t2 = time.perf_counter()
        on_ms.append((t0 - ta) * 1000)
        son_ms.append((t2 - t1) * 1000)
        uctan_ms.append((t2 - ta) * 1000)
        cx, cy, bw, bh, sk = cikis
        m = sk >= conf_map
        kutu = np.stack([cx[m] - bw[m] / 2, cy[m] - bh[m] / 2, cx[m] + bw[m] / 2, cy[m] + bh[m] / 2], 1)
        kutu[:, [0, 2]] = (kutu[:, [0, 2]] - px) / r
        kutu[:, [1, 3]] = (kutu[:, [1, 3]] - py) / r
        sk = sk[m]
        if len(sk) > 3000:
            ust = np.argsort(-sk)[:3000]
            kutu, sk = kutu[ust], sk[ust]

        gercek = np.zeros((0, 4))
        etiket = test_seti / "etiketler" / (yol.stem + ".txt")
        if etiket.is_file() and etiket.read_text(encoding="utf-8").strip():   # boş dosya: görüntüde İHA yok
            g = np.loadtxt(etiket, ndmin=2)
            if g.size:
                gcx, gcy, gw, gh = g[:, 1] * w, g[:, 2] * h, g[:, 3] * w, g[:, 4] * h
                gercek = np.stack([gcx - gw / 2, gcy - gh / 2, gcx + gw / 2, gcy + gh / 2], 1)
        n_gercek += len(gercek)

        # mAP: düşük güven eşiği, Ultralytics doğrulamasıyla aynı NMS ayarı
        tut = nms(kutu, sk, nms_map)[:300] if len(sk) else []
        tum_dogru.append(eslestir(kutu[tut], sk[tut], gercek))
        tum_skor.append(sk[tut])

        # Çalışma noktası: canlı sistemdeki güven eşiği (0,2) ve NMS (0,5) — kutular yukarıda zamanlandı
        d2 = eslestir(k2[tut2], s2[tut2], gercek)
        tp_c += int(d2.sum())
        fp_c += int((~d2).sum())
        fn_c += len(gercek) - int(d2.sum())
        for i in tut2:
            kayit.append([yol.name, *[f"{v:.1f}" for v in k2[i]], f"{s2[i]:.3f}"])
        if (k + 1) % 50 == 0:
            print(f"[iha]   {k + 1}/{len(goruntuler)} kare | ort {np.mean(sure):.0f} ms", flush=True)

    dogru, skor = np.concatenate(tum_dogru), np.concatenate(tum_skor)
    ap50 = ap_hesapla(dogru, skor, n_gercek)
    p = tp_c / (tp_c + fp_c) if tp_c + fp_c else 0.0
    rc = tp_c / (tp_c + fn_c) if tp_c + fn_c else 0.0
    with open(cikti / "iha_tespitler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["goruntu", "x0", "y0", "x1", "y1", "skor"])
        w.writerows(kayit)
    m = {
        "iha_map50": ap50,
        "iha_precision_conf0_2": p,
        "iha_recall_conf0_2": rc,
        "iha_f1_conf0_2": 2 * p * rc / (p + rc) if p + rc else 0.0,
        "iha_gecikme_ort_ms": float(np.mean(sure)),
        "iha_gecikme_p95_ms": yuzdelik(sure, 95),
        "iha_fps": float(1000.0 / np.mean(sure)),             # yalnız model çıkarımı
        "iha_gecikme_medyan_ms": float(np.median(sure)),
        "iha_on_isleme_ort_ms": float(np.mean(on_ms)),
        "iha_son_isleme_ort_ms": float(np.mean(son_ms)),
        "iha_uctan_uca_ort_ms": float(np.mean(uctan_ms)),
        "iha_uctan_uca_p95_ms": yuzdelik(uctan_ms, 95),
        "iha_fps_uctan_uca": float(1000.0 / np.mean(uctan_ms)),
        "iha_goruntu_sayisi": float(len(goruntuler)),
        "iha_gercek_kutu_sayisi": float(n_gercek),
    }
    print(f"[iha]   {len(goruntuler)} kare, {n_gercek} gerçek kutu | mAP@0.5 {ap50:.4f} | "
          f"P {p:.3f} R {rc:.3f} (güven 0,2) | ort {np.mean(sure):.0f} ms")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--model-dizini", type=Path, default=HERE.parent / "model")
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--iha-yok", action="store_true", help="YOLO değerlendirmesini atla (hızlı deneme)")
    a = ap.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)

    print(f"cihaz: {platform.node()} · {platform.machine()} · onnxruntime {ort.__version__} · "
          f"sağlayıcılar {ort.get_available_providers()} · kullanılan: CPUExecutionProvider", flush=True)
    t0 = time.perf_counter()
    ek, sure, n = optik_degerlendir(a.test_seti, a.model_dizini, a.cikti)
    ek.update(rf_degerlendir(a.test_seti, a.model_dizini))
    if not a.iha_yok:
        ek.update(iha_degerlendir(a.test_seti, a.model_dizini, a.cikti))

    sonuc = {
        "metrik_adi": "optik_macro_f1",
        "metrik_degeri": round(ek.pop("optik_macro_f1"), 4),
        "gecikme_ort_ms": round(float(np.mean(sure)), 4),
        "gecikme_p95_ms": round(yuzdelik(sure, 95), 4),
        "ornek_sayisi": n,
        "ek_metrikler": {k: round(v, 4) for k, v in ek.items()},
    }
    (a.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"toplam süre {time.perf_counter() - t0:.1f} s → {a.cikti / 'sonuc.json'}")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
