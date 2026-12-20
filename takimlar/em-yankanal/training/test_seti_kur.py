#!/usr/bin/env python3
"""Bir oturum klasöründeki kayıtlardan test-seti/kayitlar/<sinif>/ oluşturur (eski içeriği siler).
Kullanım (takım klasöründen):  python3 training/test_seti_kur.py veri/oturum_c_YYYYMMDD_HHMM/kesif
Eğitimde kullanacağınız oturumlar bu klasörde olmamalı; test oturumu eğitime verilmez.
"""
import glob, os, shutil, sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESLE = {"ortam": "ortam", "bosta": "telefon", "cpu": "telefon", "ekran_kapali": "telefon", "kamera_arka": "kamera"}


def main():
    kaynak = sys.argv[1]
    hedef = os.path.join(KOK, "test-seti", "kayitlar")
    for s in ("ortam", "telefon", "kamera"):
        shutil.rmtree(os.path.join(hedef, s), ignore_errors=True); os.makedirs(os.path.join(hedef, s))
    n = {"ortam": 0, "telefon": 0, "kamera": 0}
    for yol in sorted(glob.glob(os.path.join(kaynak, "*_r[0-9].csv"))):
        ad = os.path.basename(yol); k = ad[:-4].rsplit("_r", 1)[0]
        if k in ESLE:
            shutil.copy(yol, os.path.join(hedef, ESLE[k], ad)); n[ESLE[k]] += 1
    print("test-seti hazır:", n)


if __name__ == "__main__":
    main()
