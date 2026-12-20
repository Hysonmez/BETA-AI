"""Veri toplama aracı: bir panelin hücrelerine sırayla vurur, her vuruşu ayrı WAV olarak kaydeder.

    python3 src/kayit.py --panel 3 --vurucu /dev/ttyACM0 --vurus 20 --kosul gun2_gurultu_acik_masada
    python3 src/kayit.py --panel 3 --vurucu el --hucreler 00,01,02      # el ile, yalnız birkaç hücre
    python3 src/kayit.py --gurultu 60                                  # 60 s arka plan gürültüsü (veri artırma için)

Kayıtlar: veri/kayitlar/panel{N}/p{N}_{satir}{sutun}_{vurus}.wav (vuruş anından 2 ms önce başlar, 0,6 s)
Günlük:   veri/kayit_gunlugu.csv (tarih, koşul, tepe seviyesi — veri seti belgesi için)
Piezo temas sensörü havadaki sesi (konuşma dahil) çok zayıf alır; yine de kayıtta konuşmayın (KVKK).
"""
import argparse
import csv
import datetime
import os
import sys

import numpy as np

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, K)
from onisleme import ON_PAY, vurus_bul  # noqa: E402
from ses import SensorGirisi  # noqa: E402
from veri import IZGARA, SR, ad, yaz  # noqa: E402
from vurucu import olustur  # noqa: E402

KAYIT_S = 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=os.path.join(K, "..", "veri"))
    ap.add_argument("--panel", type=int)
    ap.add_argument("--vurus", type=int, default=20)
    ap.add_argument("--ilk-vurus", type=int, default=1, help="Aynı hücreye ikinci oturumda devam için (örn. 21)")
    ap.add_argument("--hucreler", help="Virgülle: 00,01,45 (varsayılan: bütün hücreler)")
    ap.add_argument("--kosul", default="", help="Kayıt koşulu etiketi (gün, gürültü, masada/askıda, mesafe)")
    ap.add_argument("--vurucu", default="el", help="Seri port (/dev/ttyACM0) veya 'el'")
    ap.add_argument("--cihaz", default="default", help="ALSA cihazı (arecord -l), örn. plughw:1,0")
    ap.add_argument("--gurultu", type=float, help="Bu kadar saniye arka plan gürültüsü kaydet ve çık")
    a = ap.parse_args()

    mik = SensorGirisi(a.cihaz)
    if a.gurultu:
        bas = mik.simdi()
        x = mik.al(bas, int(a.gurultu * SR), zaman_asimi=a.gurultu + 5)
        yol = os.path.join(a.veri, "gurultu", f"gurultu_{datetime.datetime.now():%Y%m%d_%H%M%S}.wav")
        yaz(yol, x)
        print("yazıldı:", yol)
        return
    if a.panel is None:
        sys.exit("--panel gerekli")

    vurucu = olustur(a.vurucu)
    hucreler = ([(int(h[0]), int(h[1])) for h in a.hucreler.split(",")] if a.hucreler
                else [(r, c) for r in range(IZGARA) for c in range(IZGARA)])
    klasor = os.path.join(a.veri, "kayitlar", f"panel{a.panel}")
    gunluk = os.path.join(a.veri, "kayit_gunlugu.csv")
    yeni = not os.path.exists(gunluk)
    os.makedirs(a.veri, exist_ok=True)
    with open(gunluk, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if yeni:
            w.writerow(["zaman", "dosya", "panel", "satir", "sutun", "vurus", "kosul", "tepe", "vurucu"])
        for r, c in hucreler:
            input(f"\nHücre {r}{c}: vurucuyu/şablonu bu hücreye getirin, Enter'a basın (Ctrl+C: çıkış) ")
            v = a.ilk_vurus
            while v < a.ilk_vurus + a.vurus:
                x = mik.vurus_al((r, c), v, vurucu)
                i = vurus_bul(x) if x is not None else None
                if i is None:
                    print("  vuruş algılanmadı, tekrar")
                    continue
                kes = x[max(i - ON_PAY, 0): max(i - ON_PAY, 0) + int(KAYIT_S * SR)]
                tepe = float(np.abs(kes).max())
                if tepe > 0.99:
                    print("  UYARI: kırpılma var (ön yükselteç kazancını ya da ses kartı giriş seviyesini düşürün) — kayıt atlanıyor")
                    continue
                if len(kes) < int(0.5 * SR):
                    print("  pencere kısa, tekrar")
                    continue
                dosya = ad(a.panel, r, c, v)
                yaz(os.path.join(klasor, dosya), kes)
                w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), dosya, a.panel, r, c, v,
                            a.kosul, round(tepe, 3), a.vurucu])
                f.flush()
                print(f"  {dosya}  tepe {tepe:.2f}")
                v += 1
    mik.kapat()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nçıkıldı")
