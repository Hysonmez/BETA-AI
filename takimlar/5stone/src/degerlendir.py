"""test-seti/ üzerinde ölçer ve sonuc.json yazar.
Gecikme: görüntü bellekteyken ön işleme + model + iniş noktası seçimi (dosya okuma hariç)."""
import argparse, json, time
from pathlib import Path
import cv2
import numpy as np
from cikarim import Model
from inis import InisSecici
from ortak import GUVENLI, SINIFLAR, karisiklik, metrikler, oku, on_isle

a = argparse.ArgumentParser()
a.add_argument("--test-seti", required=True)
a.add_argument("--sonuc", required=True)
a.add_argument("--kisitla", action="store_true", help="bilgisayarda: 4 çekirdek, 4 GB bellek")
a = a.parse_args()
if a.kisitla:
    from kisitla import kisitla
    kisitla()
cv2.setNumThreads(4)

kok = Path(a.test_seti)
if (kok / "siniflar.txt").read_text(encoding="utf-8").split() != SINIFLAR:
    raise SystemExit("siniflar.txt modelin sınıflarıyla uyuşmuyor")
goruntuler = sorted(p for p in (kok / "goruntuler").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
if not goruntuler:
    raise SystemExit(f"{kok / 'goruntuler'} içinde görüntü yok")

model = Model()
isinma = oku(goruntuler[0])
for _ in range(5):
    model(isinma)

k, toplam_ms, model_ms, nokta_sayisi, nokta_dogru, daire_orani = 0, [], [], 0, 0, []
for g in goruntuler:
    kare = oku(g)
    gercek = oku(kok / "maskeler" / f"{g.stem}.png", cv2.IMREAD_UNCHANGED)
    t0 = time.perf_counter()
    x = on_isle(kare)
    t1 = time.perf_counter()
    tahmin = model.calistir(x)
    t2 = time.perf_counter()
    nokta = InisSecici().sec(tahmin)  # görüntüler bağımsız: önceki nokta taşınmaz
    toplam_ms.append((time.perf_counter() - t0) * 1e3)
    model_ms.append((t2 - t1) * 1e3)
    k = k + karisiklik(gercek, cv2.resize(tahmin, gercek.shape[::-1], interpolation=cv2.INTER_NEAREST))
    if nokta:
        px, py, r = nokta
        kucuk = cv2.resize(gercek, tahmin.shape[::-1], interpolation=cv2.INTER_NEAREST)
        daire = np.zeros_like(kucuk)
        cv2.circle(daire, (px, py), int(r), 1, -1)
        guvenli = np.isin(kucuk, GUVENLI)
        nokta_sayisi += 1
        nokta_dogru += bool(guvenli[py, px])
        daire_orani.append(guvenli[daire == 1].mean())

miou, iou, yanlis = metrikler(k)
ek = {"yanlis_guvenli_orani": yanlis, "model_ms": float(np.mean(model_ms)),
      "hizlandirici_kullanildi": int(model.hizlandirici), "inis_noktasi_bulunan": nokta_sayisi}
if nokta_sayisi:
    ek["inis_noktasi_dogru_orani"] = nokta_dogru / nokta_sayisi
    ek["inis_dairesi_guvenli_orani"] = float(np.mean(daire_orani))
ek.update({f"iou_{s}": float(v) for s, v in zip(SINIFLAR, iou) if np.isfinite(v)})
sonuc = {"metrik_adi": "mIoU", "metrik_degeri": round(miou, 4), "fps": round(1000 / np.mean(toplam_ms), 2),
         "gecikme_ort_ms": round(float(np.mean(toplam_ms)), 2),
         "gecikme_p95_ms": round(float(np.percentile(toplam_ms, 95)), 2), "ornek_sayisi": len(goruntuler),
         "ek_metrikler": {a_: round(float(v), 4) for a_, v in ek.items() if np.isfinite(v)}}
Path(a.sonuc).parent.mkdir(parents=True, exist_ok=True)
Path(a.sonuc).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print("Çalıştığı yer:", model.saglayici)
print(json.dumps(sonuc, ensure_ascii=False, indent=2))
