#!/usr/bin/env python3
"""CorvusAI - test-seti üzerinde değerlendirme.

Derlenmiş YOLOX-tiny-lite modelini kartın NPU'sunda (TIDL) çalıştırır, test-seti'ndeki
her görüntü için duman/ateş kutularını tahmin eder ve şunları hesaplar:

  * mAP@0.5 (ana metrik) ve sınıf bazında AP@0.5 (duman, ateş)
  * Gecikme (ön işleme + NPU + son işleme), ortalama ve %95'lik dilim, FPS
  * Görüntü düzeyinde alarm başarısı: yangın içeren görüntülerin kaçında alarm verildi,
    boş görüntülerin kaçında yanlış alarm verildi

Sonuçlar olcum/README.md'deki biçimde sonuc.json dosyasına yazılır.
Ek paket gerekmez: yalnızca kartta hazır gelen numpy, OpenCV ve onnxruntime kullanılır.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

GIRIS_BOYUTU = 416
DOLGU_RENGI = 114
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png")


# ------------------------------------------------------------------ model
def oturum_ac(model_dizini, sadece_cpu=False, tidl_araclari=None):
    onnx_yolu = os.path.join(model_dizini, "model", "model.onnx")
    artifacts = os.path.join(model_dizini, "artifacts")
    mevcut = ort.get_available_providers()
    if not sadece_cpu and "TIDLExecutionProvider" in mevcut:
        secenekler = {"artifacts_folder": artifacts}
        if tidl_araclari:  # yalnızca bilgisayarda (emülasyon) gerekir; kartta verilmez
            secenekler["tidl_tools_path"] = tidl_araclari
        oturum = ort.InferenceSession(
            onnx_yolu,
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[secenekler, {}],
        )
    else:
        oturum = ort.InferenceSession(onnx_yolu, providers=["CPUExecutionProvider"])
    return oturum


RGB_GIRIS = False  # --rgb ile değişir (yalnızca deneme için)


def on_isle(kare_bgr):
    """Derleme sırasındaki ön işlemenin aynısı (param.yaml): oranı koruyarak 416x416'ya
    sığdır, sağ/alt boşluğu 114 ile doldur, NCHW float32 (0-255).
    Kanal sırası: param.yaml'da görüntü RGB okunup 'reverse_channels: true' ile ters
    çevriliyor, yani model BGR bekliyor. OpenCV zaten BGR okuduğu için çevirmiyoruz."""
    h, w = kare_bgr.shape[:2]
    olcek = min(GIRIS_BOYUTU / w, GIRIS_BOYUTU / h)
    yw, yh = int(round(w * olcek)), int(round(h * olcek))
    kucuk = cv2.resize(kare_bgr, (yw, yh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((GIRIS_BOYUTU, GIRIS_BOYUTU, 3), DOLGU_RENGI, dtype=np.uint8)
    tuval[:yh, :yw] = kucuk
    if RGB_GIRIS:
        tuval = tuval[:, :, ::-1]
    giris = tuval.transpose(2, 0, 1)[None].astype(np.float32)
    return np.ascontiguousarray(giris), olcek


def son_isle(dets, labels, olcek, w, h):
    dets, labels = dets.reshape(-1, 5), labels.reshape(-1)
    sonuc = []
    for (x1, y1, x2, y2, skor), etiket in zip(dets, labels):
        if skor <= 0:
            continue
        x1, x2 = np.clip([x1 / olcek, x2 / olcek], 0, w)
        y1, y2 = np.clip([y1 / olcek, y2 / olcek], 0, h)
        if x2 <= x1 or y2 <= y1:
            continue
        sonuc.append((int(etiket), float(skor), float(x1), float(y1), float(x2), float(y2)))
    return sonuc


# ------------------------------------------------------------------ veri
def test_setini_oku(dizin):
    with open(os.path.join(dizin, "siniflar.txt"), encoding="utf-8") as f:
        siniflar = [s.strip() for s in f if s.strip()]
    goruntu_dizini = os.path.join(dizin, "goruntuler")
    etiket_dizini = os.path.join(dizin, "etiketler")
    ornekler = []
    for ad in sorted(os.listdir(goruntu_dizini)):
        if not ad.lower().endswith(GORUNTU_UZANTILARI):
            continue
        kok = os.path.splitext(ad)[0]
        ornekler.append((os.path.join(goruntu_dizini, ad), os.path.join(etiket_dizini, kok + ".txt")))
    return siniflar, ornekler


def etiketleri_oku(yol, w, h):
    """YOLO biçimi (sınıf cx cy gen yük, 0-1 arası) -> piksel cinsinden (sınıf, x1, y1, x2, y2)."""
    kutular = []
    if not os.path.exists(yol):
        return kutular
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            p = satir.split()
            if len(p) != 5:
                continue
            s, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
            kutular.append((s, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return kutular


# ------------------------------------------------------------------ metrik
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def ap_hesapla(tahminler, gercekler, sinif, iou_esigi=0.5):
    """COCO yöntemiyle (101 noktalı enterpolasyon) tek sınıf için AP.
    tahminler: {goruntu: [(sinif, skor, x1, y1, x2, y2)]}, gercekler: {goruntu: [(sinif, x1, y1, x2, y2)]}"""
    gt = {g: [k[1:] for k in ks if k[0] == sinif] for g, ks in gercekler.items()}
    gt_sayisi = sum(len(v) for v in gt.values())
    if gt_sayisi == 0:
        return None
    eslesti = {g: [False] * len(v) for g, v in gt.items()}
    liste = [(t[1], g, t[2:]) for g, ts in tahminler.items() for t in ts if t[0] == sinif]
    liste.sort(key=lambda x: -x[0])
    dogru = np.zeros(len(liste))
    for i, (_, g, kutu) in enumerate(liste):
        en_iyi, en_iyi_j = iou_esigi, -1
        for j, gk in enumerate(gt.get(g, [])):
            if eslesti[g][j]:
                continue
            o = iou(kutu, gk)
            if o >= en_iyi:
                en_iyi, en_iyi_j = o, j
        if en_iyi_j >= 0:
            eslesti[g][en_iyi_j] = True
            dogru[i] = 1
    if len(liste) == 0:
        return 0.0
    tp = np.cumsum(dogru)
    fp = np.cumsum(1 - dogru)
    recall = tp / gt_sayisi
    precision = tp / np.maximum(tp + fp, 1e-9)
    for i in range(len(precision) - 2, -1, -1):  # precision'ı monoton azalan yap
        precision[i] = max(precision[i], precision[i + 1])
    toplam = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(recall, r, side="left")
        toplam += precision[idx] if idx < len(precision) else 0.0
    return toplam / 101


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dizini", required=True, help="model/model.onnx ve artifacts/ içeren klasör")
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--cikti", required=True, help="yazılacak sonuc.json yolu")
    ap.add_argument("--alarm-esigi", type=float, default=0.3,
                    help="görüntü düzeyinde alarm için en düşük skor (canlı demodaki eşik)")
    ap.add_argument("--isinma", type=int, default=5, help="ölçüme katılmayan ısınma çalıştırması")
    ap.add_argument("--cpu", action="store_true", help="NPU yerine CPU (yalnızca karşılaştırma için)")
    ap.add_argument("--tidl-araclari", default=None,
                    help="yalnızca bilgisayarda TIDL emülasyonu için tidl_tools klasörü")
    ap.add_argument("--rgb", action="store_true", help="modele RGB ver (kanal sırası denemesi için)")
    args = ap.parse_args()
    global RGB_GIRIS
    RGB_GIRIS = args.rgb

    siniflar, ornekler = test_setini_oku(args.test_seti)
    if not ornekler:
        sys.exit("test-seti/goruntuler boş")
    oturum = oturum_ac(args.model_dizini, args.cpu, args.tidl_araclari)
    giris_adi = oturum.get_inputs()[0].name
    saglayicilar = oturum.get_providers()
    print(f"Sağlayıcılar: {saglayicilar}", flush=True)
    print(f"Sınıflar: {siniflar} | örnek sayısı: {len(ornekler)}", flush=True)

    ilk = cv2.imread(ornekler[0][0])
    giris, _ = on_isle(ilk)
    for _ in range(args.isinma):
        oturum.run(None, {giris_adi: giris})

    tahminler, gercekler = {}, {}
    gecikmeler, npu_sureleri = [], []
    t_basla = time.perf_counter()
    for i, (goruntu_yolu, etiket_yolu) in enumerate(ornekler, 1):
        kare = cv2.imread(goruntu_yolu)
        if kare is None:
            print(f"Uyarı: okunamadı {goruntu_yolu}", flush=True)
            continue
        h, w = kare.shape[:2]
        t0 = time.perf_counter()
        giris, olcek = on_isle(kare)
        t1 = time.perf_counter()
        dets, labels = oturum.run(None, {giris_adi: giris})[:2]
        t2 = time.perf_counter()
        sonuc = son_isle(dets, labels, olcek, w, h)
        t3 = time.perf_counter()
        gecikmeler.append((t3 - t0) * 1000)
        npu_sureleri.append((t2 - t1) * 1000)
        tahminler[goruntu_yolu] = sonuc
        gercekler[goruntu_yolu] = etiketleri_oku(etiket_yolu, w, h)
        if i % 50 == 0:
            print(f"  {i}/{len(ornekler)}", flush=True)
    toplam_sure = time.perf_counter() - t_basla

    sinif_ap = {}
    for s, ad in enumerate(siniflar):
        deger = ap_hesapla(tahminler, gercekler, s)
        if deger is not None:
            sinif_ap[ad] = deger
    map50 = float(np.mean(list(sinif_ap.values()))) if sinif_ap else 0.0

    # görüntü düzeyinde alarm: yangın (duman veya ateş) içeren görüntüde en az bir kutu >= eşik
    pozitif = [g for g in gercekler if gercekler[g]]
    negatif = [g for g in gercekler if not gercekler[g]]
    alarm = {g: any(t[1] >= args.alarm_esigi for t in tahminler[g]) for g in gercekler}
    yakalama = sum(alarm[g] for g in pozitif) / len(pozitif) if pozitif else None
    yanlis_alarm = sum(alarm[g] for g in negatif) / len(negatif) if negatif else None

    gecikmeler = np.array(gecikmeler)
    npu_sureleri = np.array(npu_sureleri)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(len(gecikmeler) / toplam_sure, 2),
        "gecikme_ort_ms": round(float(gecikmeler.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(gecikmeler, 95)), 2),
        "ornek_sayisi": int(len(gecikmeler)),
        "ek_metrikler": {
            **{f"ap50_{ad}": round(v, 4) for ad, v in sinif_ap.items()},
            "npu_ort_ms": round(float(npu_sureleri.mean()), 2),
            "npu_p95_ms": round(float(np.percentile(npu_sureleri, 95)), 2),
            "alarm_esigi": float(args.alarm_esigi),
            "yangin_iceren_goruntu": len(pozitif),
            "bos_goruntu": len(negatif),
            # 1 = model NPU'da (TIDL, C7x/MMA) calisti, 0 = yalniz CPU
            "npu_kullanildi": 1 if "TIDLExecutionProvider" in saglayicilar else 0,
        },
    }
    # ek_metrikler yalnizca "ad -> sayi" olabilir (calistir.py kurali);
    # bos goruntu ya da pozitif goruntu yoksa ilgili oran hic yazilmaz.
    if yakalama is not None:
        sonuc["ek_metrikler"]["yangin_goruntusu_yakalama_orani"] = round(float(yakalama), 4)
    if yanlis_alarm is not None:
        sonuc["ek_metrikler"]["bos_goruntude_yanlis_alarm_orani"] = round(float(yanlis_alarm), 4)
    os.makedirs(os.path.dirname(os.path.abspath(args.cikti)), exist_ok=True)
    with open(args.cikti, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
