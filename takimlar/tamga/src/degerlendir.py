"""tamga — dron tespiti değerlendirmesi (T3 Gemstone O1, TIDL hızlandırıcısı).

test-seti/ (YOLO biçimi) üzerinde modeli çalıştırır, mAP@0.5'i ve hız ölçümlerini
sonuc.json'a yazar. İnternet gerektirmez; yalnız numpy, Pillow ve onnxruntime kullanır.

Model klasörü:
  model/model.onnx          ağ
  model/artifacts/          TIDL derleme çıktısı (yoksa ya da --saglayici cpu ise CPU'da çalışır)
  model/model_bilgisi.json  ön işleme ve çıktı biçimi (aşağıdaki VARSAYILAN'a bakın)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

try:  # kartın referans ortamında OpenCV var, Pillow yok; bilgisayarda ikisinden biri yeter
    import cv2
except ImportError:
    cv2 = None
    from PIL import Image

VARSAYILAN = {
    "giris": [416, 416],          # yükseklik, genişlik
    "giris_tipi": "float32",      # float32 | uint8 (TI'ın derlenmiş modelleri uint8 alır)
    "kanal_sirasi": "BGR",        # modelin beklediği kanal sırası
    "ortalama": [0.0, 0.0, 0.0],  # (piksel - ortalama) * olcek
    "olcek": [1.0, 1.0, 1.0],
    "boyutlandirma": "letterbox",  # letterbox (oran korunur, dolgu) | resize
    "dolgu": 114,
    "dolgu_konumu": "sol_ust",     # sol_ust | orta
    "cikti_bicimi": "dets_labels",  # dets_labels | birlesik | yolox_ham
    "kutu_olcegi": "giris",        # giris (giriş pikseli) | normal (0-1)
    "skor_esigi_map": 0.001,      # mAP için düşük eşik
    "skor_esigi": 0.30,           # precision/recall/yanlış alarm için çalışma eşiği
    "nms_iou": 0.45,              # yalnız yolox_ham için
    "dron_sinifi": 0,             # modelin çıktısındaki dron sınıf numarası
    "test_dron_sinifi": 0,        # test-seti/etiketler'deki dron sınıf numarası (siniflar.txt sırası)
}


# ---------------------------------------------------------------- veri
def test_setini_oku(kok: Path):
    siniflar = [s.strip() for s in (kok / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    ornekler = []
    for g in sorted((kok / "goruntuler").iterdir()):
        if g.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        et = kok / "etiketler" / (g.stem + ".txt")
        kutular = []
        if et.exists():
            for satir in et.read_text(encoding="utf-8").splitlines():
                p = satir.split()
                if len(p) == 5:
                    kutular.append([int(p[0])] + [float(v) for v in p[1:]])
        ornekler.append((g, np.array(kutular, dtype=np.float64).reshape(-1, 5)))
    return siniflar, ornekler


def goruntu_oku(yol: Path) -> np.ndarray:
    """RGB uint8 [Y, G, 3]."""
    if cv2 is not None:
        a = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if a is None:
            raise FileNotFoundError(yol)
        return a[..., ::-1]
    return np.asarray(Image.open(yol).convert("RGB"))


def boyutla(a: np.ndarray, gen: int, yuk: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(np.ascontiguousarray(a), (gen, yuk), interpolation=cv2.INTER_LINEAR)
    return np.asarray(Image.fromarray(a).resize((gen, yuk), Image.BILINEAR))


def on_isle(rgb: np.ndarray, b: dict):
    """RGB görüntüyü modelin girişine çevirir; kutuları geri çevirmek için ölçek ve kaydırmayı döndürür."""
    H, W = b["giris"]
    h0, w0 = rgb.shape[:2]
    if b["boyutlandirma"] == "letterbox":
        r = min(W / w0, H / h0)
        nw, nh = round(w0 * r), round(h0 * r)
        tuval = np.full((H, W, 3), b["dolgu"], np.uint8)
        dx, dy = ((W - nw) // 2, (H - nh) // 2) if b["dolgu_konumu"] == "orta" else (0, 0)
        tuval[dy:dy + nh, dx:dx + nw] = boyutla(rgb, nw, nh)
        rx = ry = r
    else:
        tuval = boyutla(rgb, W, H)
        rx, ry, dx, dy = W / w0, H / h0, 0, 0
    x = tuval[..., ::-1] if b["kanal_sirasi"].upper() == "BGR" else tuval
    if b["giris_tipi"] == "uint8":
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    else:
        # Önce uint8'de CHW'ye çevir, sonra tek geçişte float'a; ortalama 0 / ölçek 1 ise normalleştirme atlanır.
        # Sonuç eskisiyle birebir aynı; kartın ARM çekirdeğinde 640 karede 81 → 16 ms (18 Ara 2026, o1-08).
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None]).astype(np.float32)
        o, s = np.array(b["ortalama"], np.float32), np.array(b["olcek"], np.float32)
        if o.any() or (s != 1).any():
            x = (x - o.reshape(1, 3, 1, 1)) * s.reshape(1, 3, 1, 1)
    return x, (rx, ry, dx, dy, w0, h0)


# ---------------------------------------------------------------- çıktı çözme
def nms(k: np.ndarray, s: np.ndarray, iou: float):
    sira = s.argsort()[::-1]
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        if sira.size == 1:
            break
        o = kesisim_orani(k[i], k[sira[1:]])
        sira = sira[1:][o <= iou]
    return np.array(tut, dtype=int)


def ciktiyi_coz(ciktilar, b: dict):
    """[N,6] dizi döndürür: x1, y1, x2, y2, skor, sinif (giriş pikseli cinsinden)."""
    bic = b["cikti_bicimi"]
    if bic == "dets_labels":
        dets = np.asarray(ciktilar[0]).reshape(-1, 5)
        lab = np.asarray(ciktilar[1]).reshape(-1, 1).astype(np.float32)
        d = np.concatenate([dets, lab], 1)
    elif bic == "birlesik":
        d = np.asarray(ciktilar[0]).reshape(-1, 6)
    elif bic == "yolox_ham":
        d = yolox_coz(np.asarray(ciktilar[0])[0], b)
    else:
        raise ValueError(f"bilinmeyen cikti_bicimi: {bic}")
    d = d[d[:, 4] > 0]
    if b["kutu_olcegi"] == "normal":
        H, W = b["giris"]
        d[:, [0, 2]] *= W
        d[:, [1, 3]] *= H
    return d


def yolox_coz(p: np.ndarray, b: dict):
    """Ham YOLOX çıktısı [A, 5+C] (cx, cy, w, h ızgara cinsinden, obj, sınıflar) → kutular + NMS."""
    H, W = b["giris"]
    izgaralar, adimlar = [], []
    for s in (8, 16, 32):
        gy, gx = np.meshgrid(np.arange(H // s), np.arange(W // s), indexing="ij")
        izgaralar.append(np.stack([gx, gy], -1).reshape(-1, 2))
        adimlar.append(np.full((gx.size, 1), s))
    g = np.concatenate(izgaralar).astype(np.float32)
    st = np.concatenate(adimlar).astype(np.float32)
    xy = (p[:, :2] + g) * st
    wh = np.exp(p[:, 2:4]) * st
    skor = p[:, 4:5] * p[:, 5:]
    sinif = skor.argmax(1)
    s = skor.max(1)
    m = s > b["skor_esigi_map"]
    k = np.concatenate([xy - wh / 2, xy + wh / 2], 1)[m]
    s, sinif = s[m], sinif[m]
    t = nms(k, s, b["nms_iou"])[:300]
    return np.concatenate([k[t], s[t, None], sinif[t, None]], 1)


def asil_olcege(d: np.ndarray, donusum):
    rx, ry, dx, dy, w0, h0 = donusum
    d = d.copy()
    d[:, [0, 2]] = ((d[:, [0, 2]] - dx) / rx).clip(0, w0)
    d[:, [1, 3]] = ((d[:, [1, 3]] - dy) / ry).clip(0, h0)
    return d


# ---------------------------------------------------------------- metrik
def kesisim_orani(a: np.ndarray, bs: np.ndarray):
    x1 = np.maximum(a[0], bs[:, 0]); y1 = np.maximum(a[1], bs[:, 1])
    x2 = np.minimum(a[2], bs[:, 2]); y2 = np.minimum(a[3], bs[:, 3])
    ic = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan = lambda k: (k[..., 2] - k[..., 0]) * (k[..., 3] - k[..., 1])
    return ic / (alan(a) + alan(bs) - ic + 1e-9)


def eslestir(tahmin: np.ndarray, gercek: np.ndarray, iou: float):
    """Skora göre sıralı tahminler için doğru/yanlış bayrağı (VOC/COCO usulü açgözlü eşleme)."""
    dogru = np.zeros(len(tahmin), bool)
    kullanildi = np.zeros(len(gercek), bool)
    for i in tahmin[:, 4].argsort()[::-1]:
        if not len(gercek):
            break
        o = kesisim_orani(tahmin[i, :4], gercek)
        o[kullanildi] = -1
        j = o.argmax()
        if o[j] >= iou:
            dogru[i] = True
            kullanildi[j] = True
    return dogru


def ortalama_kesinlik(skorlar, dogrular, n_gercek):
    """Tüm noktalardan enterpolasyonlu AP (VOC 2010+ / COCO 101 nokta değil, sürekli alan)."""
    if n_gercek == 0:
        return float("nan")
    if len(skorlar) == 0:
        return 0.0
    sira = np.argsort(-np.asarray(skorlar), kind="stable")
    d = np.asarray(dogrular)[sira]
    tp = np.cumsum(d); fp = np.cumsum(~d)
    recall = tp / n_gercek
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def metrikler(tahminler, gercekler, esik: float):
    """tahminler/gercekler: görüntü başına [N,6] ve [M,4] (piksel). Tek sınıf (dron)."""
    sonuc = {}
    for iou in (0.5, 0.75):
        sk, dg, n = [], [], 0
        for t, g in zip(tahminler, gercekler):
            dg.extend(eslestir(t, g, iou)); sk.extend(t[:, 4]); n += len(g)
        sonuc[f"AP@{iou}"] = ortalama_kesinlik(sk, dg, n)
    aplar = []
    for iou in np.arange(0.5, 0.96, 0.05):
        sk, dg, n = [], [], 0
        for t, g in zip(tahminler, gercekler):
            dg.extend(eslestir(t, g, iou)); sk.extend(t[:, 4]); n += len(g)
        aplar.append(ortalama_kesinlik(sk, dg, n))
    sonuc["AP@0.5:0.95"] = float(np.mean(aplar))
    # Çalışma eşiğinde
    tp = fp = n = 0
    bos_kare = bos_alarm = 0
    for t, g in zip(tahminler, gercekler):
        t = t[t[:, 4] >= esik]
        d = eslestir(t, g, 0.5)
        tp += int(d.sum()); fp += int((~d).sum()); n += len(g)
        if len(g) == 0:
            bos_kare += 1
            bos_alarm += int(len(t) > 0)
    sonuc["precision"] = tp / max(tp + fp, 1)
    sonuc["recall"] = tp / max(n, 1)
    sonuc["dronsuz_karede_yanlis_alarm_orani"] = bos_alarm / max(bos_kare, 1)
    return sonuc


# ---------------------------------------------------------------- çalıştırma
def oturum_ac(model_dizini: Path, saglayici: str):
    import onnxruntime as ort
    mevcut = ort.get_available_providers()
    artifacts = model_dizini / "artifacts"
    if saglayici == "otomatik":
        saglayici = "tidl" if ("TIDLExecutionProvider" in mevcut and artifacts.is_dir()) else "cpu"
    secenek = ort.SessionOptions()
    secenek.log_severity_level = 3
    if saglayici == "tidl":
        # TIDL derlemesi eniyilenmemiş grafikle yapılır; ORT çıkarımda grafiği eniyilerse derlenen alt grafikle
        # uyuşmaz ve oturum açılırken çöker (Segmentation fault, 17 Ara 2026'da benzetimde görüldü).
        secenek.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if "TIDLExecutionProvider" not in mevcut:
            sys.exit(f"TIDLExecutionProvider yok (mevcut: {mevcut}); kartta Edge AI ortamı yüklü olmalı")
        ayar = {"artifacts_folder": str(artifacts), "debug_level": 0}
        if os.environ.get("TIDL_TOOLS_PATH"):  # yalnız bilgisayardaki benzetim için
            ayar["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
        o = ort.InferenceSession(str(model_dizini / "model.onnx"), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                 provider_options=[ayar, {}], sess_options=secenek)
    else:
        o = ort.InferenceSession(str(model_dizini / "model.onnx"), providers=["CPUExecutionProvider"], sess_options=secenek)
    return o, saglayici


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--model-dizini", type=Path, default=Path("model"))
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--tahminler", type=Path)
    ap.add_argument("--saglayici", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    ap.add_argument("--isinma", type=int, default=5, help="ölçüm dışı ısınma çalıştırması")
    a = ap.parse_args()

    b = dict(VARSAYILAN)
    bilgi = a.model_dizini / "model_bilgisi.json"
    if bilgi.exists():
        b.update(json.loads(bilgi.read_text(encoding="utf-8")))
    siniflar, ornekler = test_setini_oku(a.test_seti)
    oturum, saglayici = oturum_ac(a.model_dizini, a.saglayici)
    giris_adi = oturum.get_inputs()[0].name
    print(f"{len(ornekler)} görüntü, sağlayıcı={saglayici}, sınıflar={siniflar}", flush=True)

    x0, _ = on_isle(goruntu_oku(ornekler[0][0]), b)
    for _ in range(a.isinma):
        oturum.run(None, {giris_adi: x0})

    tahminler, gercekler, kayit = [], [], []
    ag_ms, uctan_uca_ms = [], []
    for g, etiket in ornekler:
        t0 = time.perf_counter()
        x, donusum = on_isle(goruntu_oku(g), b)
        t1 = time.perf_counter()
        cikti = oturum.run(None, {giris_adi: x})
        t2 = time.perf_counter()
        d = ciktiyi_coz(cikti, b)
        d = d[(d[:, 5] == b["dron_sinifi"]) & (d[:, 4] >= b["skor_esigi_map"])]
        d = asil_olcege(d, donusum)
        t3 = time.perf_counter()
        ag_ms.append((t2 - t1) * 1000); uctan_uca_ms.append((t3 - t0) * 1000)
        w0, h0 = donusum[4], donusum[5]
        gk = etiket[etiket[:, 0] == b["test_dron_sinifi"], 1:] if len(etiket) else np.zeros((0, 4))
        gk = np.stack([(gk[:, 0] - gk[:, 2] / 2) * w0, (gk[:, 1] - gk[:, 3] / 2) * h0,
                       (gk[:, 0] + gk[:, 2] / 2) * w0, (gk[:, 1] + gk[:, 3] / 2) * h0], 1) if len(gk) else np.zeros((0, 4))
        tahminler.append(d); gercekler.append(gk)
        kayit.append({"goruntu": g.name, "tahminler": [[round(float(v), 2) for v in r[:5]] for r in d if r[4] >= b["skor_esigi"]]})

    m = metrikler(tahminler, gercekler, b["skor_esigi"])
    ag = np.array(ag_ms); uu = np.array(uctan_uca_ms)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(m["AP@0.5"], 4),
        "fps": round(1000.0 / uu.mean(), 2),
        "gecikme_ort_ms": round(float(ag.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(ag, 95)), 2),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": {
            "mAP@0.75": round(m["AP@0.75"], 4),
            "mAP@0.5:0.95": round(m["AP@0.5:0.95"], 4),
            f"precision@{b['skor_esigi']}": round(m["precision"], 4),
            f"recall@{b['skor_esigi']}": round(m["recall"], 4),
            "dronsuz_karede_yanlis_alarm_orani": round(m["dronsuz_karede_yanlis_alarm_orani"], 4),
            "uctan_uca_gecikme_ort_ms": round(float(uu.mean()), 2),
            "hizlandirici": 1.0 if saglayici == "tidl" else 0.0,
        },
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.tahminler:
        a.tahminler.write_text(json.dumps(kayit, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
