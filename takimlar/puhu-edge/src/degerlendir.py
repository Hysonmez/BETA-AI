"""Etiketli test setinde mAP@0.5 ve tek kare işlem süresini ölç."""
import json
from pathlib import Path
from time import monotonic

import numpy as np

from boru import akis
from ortak import ESIK, ASAMALAR, KOK, SINIFLAR, Komut, Uygulama, baslat, goruntuler, iou, oku


def etiketler(yol):
    kutular = []
    for no, satir in enumerate(yol.read_text(encoding="utf-8").splitlines(), 1):
        if not satir.strip():
            continue
        try:
            c, x, y, w, h = map(float, satir.split())
            if c not in (0, 1) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError:
            raise ValueError(f"{yol} satır {no} geçersiz YOLO etiketi.") from None
        kutular.append([x-w/2, y-h/2, x+w/2, y+h/2, c])
    return np.array(kutular, dtype=float).reshape(-1, 5)


def ap50(gercek, tahmin, sinif):
    """Görüntü başına bire bir eşleştirme, 101 duyarlılık noktasında ara değerleme."""
    hedef = [g[g[:, 4] == sinif, :4] for g in gercek]
    adet = sum(map(len, hedef))
    if not adet:
        return None
    kullanildi = [np.zeros(len(g), bool) for g in hedef]
    sirali = [(i, k) for i, kare in enumerate(tahmin) for k in kare if k[5] == sinif]
    sirali.sort(key=lambda t: -t[1][4])
    dogru = np.zeros(len(sirali))
    for j, (i, kutu) in enumerate(sirali):
        if kullanildi[i].all():
            continue
        oran = iou(kutu, hedef[i])
        oran[kullanildi[i]] = -1
        en_iyi = oran.argmax()
        if oran[en_iyi] >= 0.5:
            kullanildi[i][en_iyi] = True
            dogru[j] = 1
    tp = dogru.cumsum()
    kesinlik = tp / np.arange(1, len(tp) + 1)
    zarf = np.maximum.accumulate(np.r_[kesinlik, 0][::-1])[::-1]
    indis = np.searchsorted(tp * 100, np.arange(101) * adet)
    return float(zarf[indis].mean())


def degerlendir(uygulama, dizin, boru_hatti=False):
    siniflar = (dizin / "siniflar.txt").read_text(encoding="utf-8").splitlines()
    if tuple(s.strip() for s in siniflar) != SINIFLAR:
        raise ValueError("siniflar.txt sırasıyla Insan ve Arac içermeli.")
    yollar = goruntuler(dizin / "goruntuler")
    if len({p.stem for p in yollar}) != len(yollar):
        raise ValueError("Aynı kök ada sahip görüntüler var.")
    gercek = [etiketler(dizin / "etiketler" / (p.stem + ".txt")) for p in yollar]
    ek = {}
    for c, ad in enumerate(SINIFLAR):
        adet = sum(int(np.count_nonzero(g[:, 4] == c)) for g in gercek)
        if not adet:
            raise ValueError(f"{ad} için etiket yok.")
        ek[f"GT_{ad}"] = adet
    tahmin, sureler = [], []
    for yol in yollar:
        kare = oku(yol)
        if not sureler:
            for _ in range(3):
                uygulama.calistir(kare)
        kutular, _, _, sure = uygulama.calistir(kare)
        tahmin.append(kutular)
        sureler.append(sure)
    if boru_hatti:
        with uygulama.boru_olcumu():
            bas = monotonic()
            kaynak = ((oku(yol), 0) for yol in yollar)
            adet = sum(1 for _ in akis(uygulama, kaynak, ESIK))
            if adet != len(yollar):
                raise RuntimeError("Boru hattında test seti tamamlanamadı.")
            ek["fps_boru_hatti"] = adet / (monotonic() - bas)
    ap = {f"AP50_{ad}": ap50(gercek, tahmin, c) for c, ad in enumerate(SINIFLAR)}
    ek.update(ap)
    toplam = np.sum(sureler, axis=1)
    for ad, sure in zip(ASAMALAR, np.transpose(sureler)):
        ek[f"{ad}_ort_ms"] = float(np.mean(sure))
        ek[f"{ad}_p95_ms"] = float(np.percentile(sure, 95))
    return dict(metrik_adi="mAP@0.5", metrik_degeri=sum(ap.values()) / len(ap),
                fps=1000 / float(toplam.mean()), gecikme_ort_ms=float(toplam.mean()),
                gecikme_p95_ms=float(np.percentile(toplam, 95)), ornek_sayisi=len(yollar),
                ek_metrikler=ek)


def main():
    p = Komut(__doc__)
    p.add_argument("--test-seti", type=Path, default=KOK / "test-seti")
    p.add_argument("--sonuc", type=Path, default=Path("sonuc.json"))
    p.add_argument("--boru-hatti", action="store_true",
                   help="Tüm seti ikinci kez işle ve okuma dahil boru hattı hızını ölç")
    a = p.parse_args()
    sonuc = degerlendir(Uygulama(a.model, a.cpu), a.test_seti, a.boru_hatti)
    print("Ardışık FPS = 1000 / ortalama gecikme (ms). Ön işlem, gecegor, "
          "kutu çözümü ve NMS dahil. Okuma, üç ısınma, AP ve yazma hariç.")
    metin = json.dumps(sonuc, indent=2, allow_nan=False)
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(metin + "\n", encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    baslat(main)
