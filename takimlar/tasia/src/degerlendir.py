"""test-seti/ üzerinde mIoU, sınıf başına IoU, karar doğruluğu ve hız ölçümü; sonuc.json yazar."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import SINIFLAR, Segmentor, goruntu_oku, karar_ver, maske_oku, yeniden_boyutla  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine yalnız CPU")
    a = ap.parse_args()

    test = Path(a.test_seti)
    goruntuler = sorted(p for p in (test / "goruntuler").iterdir() if p.suffix.lower() in UZANTILAR)
    if not goruntuler:
        print("test-seti/goruntuler boş", file=sys.stderr)
        return 1

    seg = Segmentor(cpu_zorla=a.cpu)
    print(f"Çalışma birimi: {seg.saglayici}")
    nc = len(SINIFLAR)
    cm = np.zeros((nc, nc), dtype=np.int64)
    sureler, kararlar = [], {}

    seg.tahmin(goruntu_oku(goruntuler[0]))  # ısınma (ölçüme katılmaz)
    for yol in goruntuler:
        rgb = goruntu_oku(yol)
        t0 = time.perf_counter()
        harita = seg.tahmin(rgb)
        sureler.append((time.perf_counter() - t0) * 1000)
        karar, _ = karar_ver(harita)
        kararlar[yol.stem] = karar

        maske_yolu = test / "maskeler" / f"{yol.stem}.png"
        if not maske_yolu.is_file():
            continue
        gt = maske_oku(maske_yolu)
        tah = yeniden_boyutla(harita, gt.shape[1], gt.shape[0], en_yakin=True)
        k = gt != 255
        cm += np.bincount(nc * gt[k].astype(np.int64) + tah[k], minlength=nc * nc).reshape(nc, nc)

    iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    sureler = np.array(sureler)
    ek = {f"IoU_{s}": round(float(iou[i]), 4) for i, s in enumerate(SINIFLAR)}
    ek.update({f"recall_{s}": round(float(recall[i]), 4) for i, s in enumerate(SINIFLAR)})
    ek["piksel_dogrulugu"] = round(float(np.diag(cm).sum() / max(cm.sum(), 1)), 4)

    # Karar doğruluğu: test-seti/kararlar.csv varsa (ad,karar) beklenen kararlarla karşılaştırılır.
    kc = test / "kararlar.csv"
    if kc.is_file():
        beklenen = dict(s.strip().split(",")[:2] for s in kc.read_text(encoding="utf-8").splitlines()[1:] if s.strip())
        ortak = [k for k in beklenen if k in kararlar]
        if ortak:
            ek["karar_dogrulugu"] = round(sum(kararlar[k] == beklenen[k].strip().upper() for k in ortak) / len(ortak), 4)

    sonuc = {
        "metrik_adi": "mIoU",
        "metrik_degeri": round(float(iou.mean()), 4),
        "fps": round(float(1000 / sureler.mean()), 2),
        "gecikme_ort_ms": round(float(sureler.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": ek,
    }
    Path(a.sonuc).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (Path(a.sonuc).parent / "kararlar.json").write_text(json.dumps(kararlar, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
