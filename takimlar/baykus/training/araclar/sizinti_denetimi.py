"""Eğitim verisi ile jüri test seti arasında kare sızıntısı denetimi (algısal özet: 64 bit dHash).

Her eğitim karesinin ve her test karesinin dHash'i (9x8 gri, yatay fark) hesaplanır; her test karesi için
en yakın eğitim karesinin Hamming uzaklığı bulunur. Uzaklık 0 = birebir/çok yakın kopya; <= 4 = aynı karenin
yeniden sıkıştırılmış ya da yeniden boyutlandırılmış hali olabilir (elle bakılır).
Sabit kameralı veri setlerinde (Anti-UAV300) aynı oturumun farklı dizileri aynı arka planı paylaşır; dHash bunları
0 uzaklıkla eşler. Bu yüzden ikinci adım: dHash <= 4 olan her aday çift için 64x64 gri ortalama mutlak fark (MAE)
ve drone kutularının örtüşmesi (IoU, oransal koordinatta) hesaplanır. "Kopya" = MAE < 3 VE kutular örtüşüyor
(IoU >= 0,5; ikisinde de kutu yoksa örtüşüyor sayılır). "Aynı sahne" = dHash <= 4 ama kopya değil.

Kullanım: .venv/bin/python araclar/sizinti_denetimi.py [--cikti egitim/cikti/sizinti_denetimi.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
# egitim_tarifi.sh ile aynı eğitim kümeleri (klasör, json, görüntü alt klasörü)
EGITIM = [
    ("dut", "veri/dut/det_train/train", "train_temiz.json", "img"),
    ("halmstad", "veri/halmstad_coco/train", "train_temiz.json", "images"),
    ("neo", "veri/kendi/neo_coco/egitim", "egitim.json", "images"),
    ("neo_sentetik", "veri/kendi/neo_sentetik/egitim", "train.json", "images"),
    ("antiuav", "veri/antiuav300_coco/train", "train_yari.json", "images"),
    ("ofis_neg", "veri/ofis_neg/egitim", "train.json", "images"),
]


def dhash(yol: str) -> int:
    try:
        g = np.asarray(Image.open(yol).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    except Exception:
        return -1
    b = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if x else "0" for x in b), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="egitim/cikti/sizinti_denetimi.json")
    ap.add_argument("--test", default="teslim/test-seti/goruntuler")
    a = ap.parse_args()

    egitim: list[tuple[str, str]] = []
    kutu_e: list[list] = []
    kutular_coco: dict = {}
    for ad, klasor, js, alt in EGITIM:
        p = KOK / klasor / "annotations" / js
        if not p.exists():
            print(f"UYARI: {p} yok, atlandı", file=sys.stderr)
            continue
        d = json.loads(p.read_text())
        for an in d.get("annotations", []):
            kutular_coco.setdefault((str(p), an["image_id"]), []).append(an["bbox"])
        for g in d["images"]:
            egitim.append((ad, str(KOK / klasor / alt / g["file_name"])))
            kutu_e.append(kutular_coco.get((str(p), g["id"]), []) and [
                (b[0] / g["width"], b[1] / g["height"], (b[0] + b[2]) / g["width"], (b[1] + b[3]) / g["height"])
                for b in kutular_coco[(str(p), g["id"])]])
    test = sorted(str(p) for p in (KOK / a.test).iterdir() if not p.name.startswith("."))
    print(f"eğitim {len(egitim)} kare, test {len(test)} kare", file=sys.stderr)

    with ProcessPoolExecutor() as h:
        eh = list(h.map(dhash, [y for _, y in egitim], chunksize=256))
        th = list(h.map(dhash, test, chunksize=64))
    gecerli = [i for i, v in enumerate(eh) if v >= 0]
    E = np.array([eh[i] for i in gecerli], dtype=np.uint64)

    def bit_say(x: np.ndarray) -> np.ndarray:
        return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)

    def kucuk(yol: str) -> np.ndarray:
        return np.asarray(Image.open(yol).convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32)

    def test_kutulari(yol: str) -> list:
        e = KOK / a.test / ".." / "etiketler" / (Path(yol).stem + ".txt")
        out = []
        for satir in (e.read_text().splitlines() if e.exists() else []):
            q = satir.split()
            if len(q) >= 5:
                cx, cy, w, h = map(float, q[1:5])
                out.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        return out

    def iou(a_, b_) -> float:
        x1, y1, x2, y2 = max(a_[0], b_[0]), max(a_[1], b_[1]), min(a_[2], b_[2]), min(a_[3], b_[3])
        k = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        u = (a_[2] - a_[0]) * (a_[3] - a_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - k
        return k / u if u > 0 else 0.0

    def ortusuyor(ka, kb) -> bool:
        if not ka and not kb:
            return True
        if not ka or not kb:
            return False
        return all(max(iou(x, y) for y in kb) >= 0.5 for x in ka)

    satirlar = []
    for yol, hv in zip(test, th):
        d = bit_say(E ^ np.uint64(hv))
        k = int(d.argmin())
        s_ = {"test": Path(yol).name, "uzaklik": int(d[k]),
              "en_yakin": str(Path(egitim[gecerli[k]][1]).relative_to(KOK)), "kume": egitim[gecerli[k]][0]}
        adaylar = np.where(d <= 4)[0]
        if len(adaylar):
            tk, tg = test_kutulari(yol), kucuk(yol)
            en_iyi = None
            for j in adaylar[np.argsort(d[adaylar])][:200]:
                gi = gecerli[int(j)]
                mae = float(np.abs(kucuk(egitim[gi][1]) - tg).mean())
                ort = ortusuyor(tk, kutu_e[gi])
                if en_iyi is None or (ort, -mae) > (en_iyi[1], -en_iyi[0]):
                    en_iyi = (mae, ort, gi)
            s_.update({"en_kucuk_mae": round(en_iyi[0], 2), "kutu_ortusuyor": en_iyi[1],
                       "mae_esi": str(Path(egitim[en_iyi[2]][1]).relative_to(KOK)),
                       "kopya": en_iyi[0] < 3 and en_iyi[1]})
        satirlar.append(s_)
    uz = np.array([s["uzaklik"] for s in satirlar])
    ozet = {
        "egitim_kare": len(E), "okunamayan_egitim": len(eh) - len(gecerli), "test_kare": len(test),
        "uzaklik_0": int((uz == 0).sum()), "uzaklik_1_4": int(((uz >= 1) & (uz <= 4)).sum()),
        "uzaklik_5_10": int(((uz >= 5) & (uz <= 10)).sum()), "uzaklik_11_ustu": int((uz > 10).sum()),
        "en_kucuk": int(uz.min()), "ortanca": float(np.median(uz)),
        "kopya": sum(1 for s in satirlar if s.get("kopya")),
        "ayni_sahne_kopya_degil": sum(1 for s in satirlar if s["uzaklik"] <= 4 and not s.get("kopya")),
        "kopya_kaynak": {k: sum(1 for s in satirlar if s.get("kopya") and s["test"].startswith(k + "_"))
                         for k in ("neo", "dut", "antiuav")},
        "kaynak_bazinda_en_kucuk": {
            k: int(min(s["uzaklik"] for s in satirlar if s["test"].startswith(k + "_")))
            for k in ("neo", "dut", "antiuav")},
    }
    (KOK / a.cikti).write_text(json.dumps({"ozet": ozet, "kopyalar": [s for s in satirlar if s.get("kopya")],
                                           "en_yakin_20": sorted(satirlar, key=lambda s: (s["uzaklik"], s.get("en_kucuk_mae", 99)))[:20]},
                                           ensure_ascii=False, indent=1))
    print(json.dumps(ozet, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
