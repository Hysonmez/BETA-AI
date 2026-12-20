"""test-seti/ üzerinde modeli çalıştırır, mAP@0.5 hesaplar ve sonuc.json yazar.

Kullanım:
  python3 src/skyguard/degerlendir.py --test-seti test-seti --model model --sonuc cikti/sonuc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrik import TespitDegerlendirici  # noqa: E402
from tespit import Dedektor  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png"}


def etiket_oku(yol: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    kutular, siniflar = [], []
    if yol.exists():
        for satir in yol.read_text(encoding="utf-8").splitlines():
            p = satir.split()
            if len(p) < 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
            kutular.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            siniflar.append(c)
    return (np.array(kutular, dtype=np.float32).reshape(-1, 4),
            np.array(siniflar, dtype=np.int64))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine yalnız CPU")
    ap.add_argument("--esik", type=float, default=0.001, help="mAP için skor eşiği")
    ap.add_argument("--iou", type=float, default=0.6, help="NMS IoU eşiği")
    ap.add_argument("--isinma", type=int, default=5)
    ap.add_argument("--tahmin-kaydet", action="store_true")
    ap.add_argument("--en-fazla", type=int, default=0, help="yalnızca ilk N görüntü (0 = hepsi)")
    a = ap.parse_args()

    test = Path(a.test_seti)
    goruntuler = sorted(p for p in (test / "goruntuler").iterdir() if p.suffix.lower() in UZANTILAR)
    if a.en_fazla > 0:
        goruntuler = goruntuler[:a.en_fazla]
    if not goruntuler:
        print("test-seti/goruntuler boş", file=sys.stderr)
        return 1
    test_siniflari = [s.strip() for s in (test / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]

    det = Dedektor(a.model, tidl=not a.cpu)
    if det.siniflar != test_siniflari:
        print(f"Sınıf sırası uyuşmuyor: model {det.siniflar}, test-seti {test_siniflari}", file=sys.stderr)
        return 1
    print(f"Sağlayıcı: {det.saglayici} | giriş {det.boyut}x{det.boyut} | {len(goruntuler)} görüntü | sınıflar {det.siniflar}",
          flush=True)

    # Isınma: ilk çağrılarda TIDL belleği ayrılır; süre ölçümüne katılmaz.
    ornek = cv2.imread(str(goruntuler[0]))
    for _ in range(a.isinma):
        det.tespit_et(ornek, esik=a.esik, iou=a.iou)

    deg = TespitDegerlendirici(len(det.siniflar))
    toplam, model_ms = [], []
    tahminler = {}
    for i, yol in enumerate(goruntuler, 1):
        img = cv2.imread(str(yol))
        if img is None:
            print(f"okunamadı: {yol}", file=sys.stderr)
            return 1
        h, w = img.shape[:2]
        z: dict = {}
        tes = det.tespit_et(img, esik=a.esik, iou=a.iou, zamanlar=z)
        toplam.append(z["toplam_ms"])
        model_ms.append(z["model_ms"])
        gk, gs = etiket_oku(test / "etiketler" / (yol.stem + ".txt"), w, h)
        tk = np.array([[t.x1, t.y1, t.x2, t.y2] for t in tes], dtype=np.float32).reshape(-1, 4)
        deg.ekle(tk, np.array([t.skor for t in tes]), np.array([t.sinif for t in tes], dtype=np.int64), gk, gs)
        if a.tahmin_kaydet:
            tahminler[yol.name] = [[round(t.x1, 1), round(t.y1, 1), round(t.x2, 1), round(t.y2, 1),
                                    round(t.skor, 4), t.sinif] for t in tes if t.skor >= 0.25]
        if i % 50 == 0 or i == len(goruntuler):
            print(f"  {i}/{len(goruntuler)}  ort. {np.mean(toplam):.1f} ms/görüntü", flush=True)

    m = deg.hesapla()
    toplam_a = np.array(toplam)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(m["map50"], 4),
        "fps": round(1000.0 / float(toplam_a.mean()), 2),
        "gecikme_ort_ms": round(float(toplam_a.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(toplam_a, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(m["map50_95"], 4),
            "precision@0.25": round(m["precision"], 4),
            "recall@0.25": round(m["recall"], 4),
            "model_gecikme_ort_ms": round(float(np.mean(model_ms)), 2),
            "tidl_kullanildi": 1.0 if det.saglayici == "TIDLExecutionProvider" else 0.0,
        },
    }
    for ad, v in zip(det.siniflar, m["ap50_sinif"]):
        if v is not None:
            sonuc["ek_metrikler"][f"AP@0.5_{ad}"] = round(v, 4)

    cikis = Path(a.sonuc)
    cikis.parent.mkdir(parents=True, exist_ok=True)
    cikis.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.tahmin_kaydet:
        (cikis.parent / "tahminler.json").write_text(json.dumps(tahminler), encoding="utf-8")
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
