"""Eğitim betiklerinin ortak veri yükleyicisi."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from onisleme import KESIT, ON_PAY, vurus_bul  # noqa: E402
from veri import oku  # noqa: E402


def yukle(veri_klasoru, pay=48):
    """veri/etiketler.csv (etiketle.py çıktısı) -> ham kesitler.

    Her kayıt vuruş anına hizalanır ve 0,5 s + zaman kaydırma artırması için pay örnek fazladan kesilir.
    Dönüş: X (N, KESIT + 2*pay), y, panel, hucre (N, 2), dosyalar
    """
    with open(os.path.join(veri_klasoru, "etiketler.csv"), encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    X, y, panel, hucre, dosyalar, atlanan = [], [], [], [], [], 0
    for r in satirlar:
        x = oku(os.path.join(veri_klasoru, r["dosya"]))
        i = vurus_bul(x)
        if i is None:
            atlanan += 1
            continue
        b = max(i - ON_PAY, 0)
        x = np.pad(x, (pay, KESIT + pay))[b: b + KESIT + 2 * pay]
        X.append(x.astype(np.float32))
        y.append(int(r["etiket"]))
        panel.append(int(r["panel"]))
        hucre.append((int(r["satir"]), int(r["sutun"])))
        dosyalar.append(r["dosya"])
    if atlanan:
        print(f"uyarı: {atlanan} kayıtta vuruş bulunamadı, atlandı")
    return np.stack(X), np.array(y), np.array(panel), np.array(hucre), dosyalar


def bolme(panel, dogrulama, test):
    egitim = (panel != dogrulama) & (panel != test)
    return egitim, panel == dogrulama, panel == test
