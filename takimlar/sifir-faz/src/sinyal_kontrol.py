"""Kapı 1 (7 Aralık) sinyal kontrolü: piezo + ses kartı zinciri temiz bir vuruş sinyali veriyor mu?

    python3 src/sinyal_kontrol.py --vurucu /dev/ttyACM0 --cihaz plughw:1,0 --vurus 5    # canlı
    python3 src/sinyal_kontrol.py --vurucu el --vurus 5                                 # el ile vur
    python3 src/sinyal_kontrol.py --dosya a.wav b.wav                                   # kayıtlı dosyalar

Her vuruş için tepe seviyesi, kırpılma, gürültü tabanı, SNR, sönüm süresi ve baskın frekansı yazar;
dalga formu + log-mel görüntüsünü cikti/sinyal_*.png olarak kaydeder.
Ölçüt: kırpılma yok, tepe 0,2-0,9 arası, SNR > 30 dB, aynı hücrede tepe değişimi < %15.
Sağlam ve hasarlı hücrede sönüm süresi / baskın frekans belirgin farklı olmalı.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, K)
from onisleme import ON_PAY, gurultu_tabani, log_mel, kes_normalle, vurus_bul  # noqa: E402
from veri import SR, oku  # noqa: E402


def olc(x):
    i = vurus_bul(x)
    if i is None:
        return None
    on = x[: max(i - 160, 0)]
    taban = gurultu_tabani(on) if len(on) > 256 else None
    s = x[max(i - ON_PAY, 0): max(i - ON_PAY, 0) + SR // 2]
    tepe = float(np.abs(s).max())
    zarf = np.sqrt(np.convolve(s ** 2, np.ones(80) / 80, mode="same")) + 1e-9
    db = 20 * np.log10(zarf / zarf.max())
    t = int(np.argmax(zarf))
    alt = np.nonzero(db[t:] < -20)[0]
    S = np.abs(np.fft.rfft(s * np.hanning(len(s))))
    return {
        "tepe": tepe,
        "kirpilma": tepe > 0.99,
        "snr_db": 10 * np.log10(float(np.mean(s[:800] ** 2)) / taban) if taban else None,
        "sonum_ms": (alt[0] if len(alt) else len(db) - t) / SR * 1000,
        "baskin_hz": float(np.fft.rfftfreq(len(s), 1 / SR)[np.argmax(S[5:]) + 5]),
        "kesit": s,
    }


def gorsel(o, yol, baslik):
    img = np.full((360, 900, 3), 30, np.uint8)
    s = o["kesit"]
    y = (90 - s[:: max(len(s) // 560, 1)][:560] * 80).astype(int)
    for k in range(1, len(y)):
        cv2.line(img, (20 + k - 1, int(y[k - 1]) + 30), (20 + k, int(y[k]) + 30), (120, 220, 120), 1)
    lm = log_mel(kes_normalle(s))
    m = cv2.normalize(lm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)[::-1]
    img[200:328, 20:580] = cv2.applyColorMap(cv2.resize(m, (560, 128), interpolation=cv2.INTER_NEAREST),
                                             cv2.COLORMAP_VIRIDIS)
    satirlar = [baslik, f"tepe {o['tepe']:.2f}{'  KIRPILMA!' if o['kirpilma'] else ''}",
                f"SNR {o['snr_db']:.1f} dB" if o["snr_db"] is not None else "SNR ?",
                f"sonum (-20 dB) {o['sonum_ms']:.1f} ms", f"baskin frekans {o['baskin_hz']:.0f} Hz"]
    for k, t in enumerate(satirlar):
        cv2.putText(img, t, (610, 50 + 32 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(yol, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dosya", nargs="*")
    ap.add_argument("--vurucu", default="el")
    ap.add_argument("--cihaz", default="default")
    ap.add_argument("--vurus", type=int, default=5)
    ap.add_argument("--etiket", default="", help="Görselde yazacak not, örn. 'hucre 33 delaminasyon'")
    ap.add_argument("--cikti", default=os.path.join(K, "..", "cikti"))
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)

    if a.dosya:
        kaynaklar = [(os.path.basename(f), oku(f)) for f in a.dosya]
    else:
        from ses import SensorGirisi
        from vurucu import olustur
        g, v = SensorGirisi(a.cihaz), olustur(a.vurucu)
        kaynaklar = []
        for k in range(a.vurus):
            if v is None:
                print("vurun...")
            x = g.vurus_al(None, k, v)
            if x is not None:
                kaynaklar.append((f"vurus{k + 1}", x))
            time.sleep(0.3)
        g.kapat()

    tepeler = []
    for ad, x in kaynaklar:
        o = olc(x)
        if o is None:
            print(f"{ad}: vuruş algılanamadı (sinyal çok zayıf ya da gürültü tabanı yüksek)")
            continue
        tepeler.append(o["tepe"])
        snr = f"{o['snr_db']:5.1f}" if o["snr_db"] is not None else "  ?  "
        print(f"{ad}: tepe {o['tepe']:.2f}{' KIRPILMA' if o['kirpilma'] else ''}  SNR {snr} dB  "
              f"sönüm {o['sonum_ms']:6.1f} ms  baskın {o['baskin_hz']:6.0f} Hz")
        gorsel(o, os.path.join(a.cikti, f"sinyal_{time.strftime('%H%M%S')}_{ad}.png"), f"{a.etiket} {ad}".strip())
    if len(tepeler) > 1:
        print(f"tepe değişimi (std/ortalama): %{100 * np.std(tepeler) / np.mean(tepeler):.1f}  "
              "(vuruş kuvveti tutarlılığı; < %15 hedef)")


if __name__ == "__main__":
    main()
