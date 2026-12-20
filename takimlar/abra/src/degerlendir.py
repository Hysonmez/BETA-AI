#!/usr/bin/env python3
"""test-seti/ uzerinde zemin segmentasyonu degerlendirmesi: mIoU, piksel dogrulugu, sinif basina IoU, gecikme, FPS.

degerlendir.sh bu betigi calistirir (olcum/calistir.py -> degerlendir.sh). Model, canli hattin ve demo videosunun
kullandigi kodla ayni sekilde yuklenir ve calistirilir (model_kart.KartAbraModel): ayni on isleme, ayni model
(model/model_v04.onnx), ayni TIDL derlemesi (model/artifacts). Root ise model C7x/MMA hizlandiricisinda calisir;
root degilse ya da TIDL yoksa ARM CPU'ya duser ve bunu sonuc.json'a yazar (hizlandirici_kullanildi = 0).

Test seti bicimi (Test Seti Bicimleri, segmentasyon):
  goruntuler/<ad>.jpg|png   kamera goruntusu
  maskeler/<ad>.png         goruntuyle ayni boyutta, tek kanalli 8 bit; piksel degeri = sinif numarasi, 255 = yok say
  siniflar.txt              her satirda bir sinif adi, modelin sinif sirasiyla (0'dan baslar)

Model 512x320'de tahmin eder; tahmin, metrik icin maskenin boyutuna en yakin komsu ile buyutulur.
mIoU, test setinde en az bir pikseli bulunan siniflarin IoU ortalamasidir.
Gecikme: on isleme + model cikarimi (dosya okuma ve metrik hesabi haric). Ilk ISINMA goruntu (TIDL ilk
calistirmada tamponlari hazirlar) gecikme istatistigine katilmaz; metrige katilir.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from model_kart import KartAbraModel, model_dizini_bul  # noqa: E402

ISINMA = 3
UZANTILAR = (".jpg", ".jpeg", ".png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True, help="yazilacak sonuc.json")
    ap.add_argument("--model-dir", type=Path, default=None, help="varsayilan: takim klasorundeki model/")
    ap.add_argument("--cpu", action="store_true", help="hizlandiriciyi kullanma (CPU ile karsilastirma icin)")
    ap.add_argument("--tahminleri-kaydet", type=Path, default=None,
                    help="tahmin maskelerinin (test maskeleriyle ayni bicim) yazilacagi klasor")
    a = ap.parse_args()

    ts = a.test_seti
    siniflar = [s.strip() for s in (ts / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    model = KartAbraModel(model_dizini_bul(a.model_dir), force_cpu=a.cpu)
    if siniflar != list(model.classes):
        print(f"HATA: siniflar.txt modelin siniflariyla uyusmuyor:\n  {siniflar}\n  {list(model.classes)}", file=sys.stderr)
        return 2
    n = len(siniflar)

    goruntuler = sorted(p for p in (ts / "goruntuler").iterdir() if p.suffix.lower() in UZANTILAR)
    if not goruntuler:
        print("HATA: test-seti/goruntuler bos", file=sys.stderr)
        return 2
    if a.tahminleri_kaydet:
        a.tahminleri_kaydet.mkdir(parents=True, exist_ok=True)

    print(f"Model     : {model.onnx_path.name} ({model.surum}), saglayici {model.provider}", flush=True)
    print(f"Test seti : {len(goruntuler)} goruntu, {n} sinif", flush=True)

    karisiklik = np.zeros((n, n), np.int64)          # satir: gercek, sutun: tahmin
    pre, mdl, top = [], [], []
    t_bas = time.perf_counter()
    for i, yol in enumerate(goruntuler):
        bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        maske_yolu = ts / "maskeler" / (yol.stem + ".png")
        maske = cv2.imread(str(maske_yolu), cv2.IMREAD_UNCHANGED)
        if bgr is None or maske is None:
            print(f"HATA: okunamadi: {yol.name} ya da {maske_yolu.name}", file=sys.stderr)
            return 2
        if maske.ndim == 3:
            maske = maske[..., 0]
        if maske.shape[:2] != bgr.shape[:2]:
            print(f"HATA: {yol.name}: maske boyutu {maske.shape[1]}x{maske.shape[0]}, "
                  f"goruntu {bgr.shape[1]}x{bgr.shape[0]}", file=sys.stderr)
            return 2

        _, sinif, _, pre_ms, model_ms = model.infer(bgr)
        if i >= ISINMA or len(goruntuler) <= ISINMA:
            pre.append(pre_ms); mdl.append(model_ms); top.append(pre_ms + model_ms)

        tahmin = cv2.resize(sinif, (maske.shape[1], maske.shape[0]), interpolation=cv2.INTER_NEAREST)
        gecerli = maske != 255
        g = maske[gecerli].astype(np.int64)
        p = tahmin[gecerli].astype(np.int64)
        if g.size and int(g.max()) >= n:
            print(f"HATA: {maske_yolu.name} maskesinde tanimsiz sinif degeri: {int(g.max())}", file=sys.stderr)
            return 2
        karisiklik += np.bincount(g * n + p, minlength=n * n).reshape(n, n)
        if a.tahminleri_kaydet:
            cv2.imwrite(str(a.tahminleri_kaydet / (yol.stem + ".png")), tahmin)

    kesisim = np.diag(karisiklik).astype(np.float64)
    birlesim = karisiklik.sum(0) + karisiklik.sum(1) - kesisim
    var = karisiklik.sum(1) > 0                       # test setinde bulunan siniflar
    iou = np.where(birlesim > 0, kesisim / np.maximum(birlesim, 1), np.nan)
    miou = float(np.nanmean(iou[var]))
    s = np.array(top)
    sonuc = {
        "metrik_adi": "mIoU",
        "metrik_degeri": round(miou, 4),
        "fps": round(1000.0 / float(s.mean()), 2),
        "gecikme_ort_ms": round(float(s.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(s, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            "piksel_dogrulugu": round(float(kesisim.sum() / max(karisiklik.sum(), 1)), 4),
            "hizlandirici_kullanildi": 1 if model.tidl else 0,
            "on_isleme_ort_ms": round(float(np.mean(pre)), 2),
            "model_ort_ms": round(float(np.mean(mdl)), 2),
            **{f"iou_{siniflar[k]}": round(float(iou[k]), 4) for k in range(n) if var[k]},
        },
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"mIoU {miou:.4f} | piksel dogrulugu {sonuc['ek_metrikler']['piksel_dogrulugu']:.4f} | "
          f"gecikme ort {s.mean():.1f} ms (p95 {np.percentile(s, 95):.1f}) | {sonuc['fps']} FPS | "
          f"toplam {time.perf_counter() - t_bas:.1f} sn", flush=True)
    for k in range(n):
        if var[k]:
            print(f"  {siniflar[k]:<26} IoU {iou[k]:.4f}")
    print(f"Yazildi: {a.sonuc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
