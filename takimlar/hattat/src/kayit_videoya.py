"""canli.py --kayit ile kaydedilen kareleri gerçek zamanlı, kesintisiz bir videoya çevirir.

Her kare, kartta üretildiği andan bir sonraki kare gelene kadar ekranda kalır: tarayıcıda canlı yayını izleyen
birinin gördüğünün aynısıdır. Kesme yoktur; yalnız istenirse baştan/sondan kırpılır (tek, kesintisiz parça).

  python3 src/kayit_videoya.py --klasor kayit/ --cikti demo.mp4 --bas 20 --sure 90
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", required=True)
    ap.add_argument("--cikti", default="demo.mp4")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--bas", type=float, default=0.0, help="kaydın başından atlanacak sn")
    ap.add_argument("--sure", type=float, default=None, help="video uzunluğu (sn); verilmezse kaydın sonuna kadar")
    a = ap.parse_args()

    kareler = []
    for yol in sorted(Path(a.klasor).glob("*.jpg")):
        try:
            kareler.append((float(yol.stem.split("_", 1)[1]), yol))
        except (IndexError, ValueError):
            continue
    if not kareler:
        raise SystemExit(f"{a.klasor}: kare yok")
    kareler.sort()
    t0 = kareler[0][0] + a.bas
    t_son = kareler[-1][0] if a.sure is None else min(kareler[-1][0], t0 + a.sure)

    ilk = cv2.imread(str(kareler[0][1]))
    h, w = ilk.shape[:2]
    yazici = cv2.VideoWriter(a.cikti, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    i, yazilan, gecerli, gecerli_yol = 0, 0, None, None
    t = t0
    while t < t_son - 1e-9:  # bitiş hariç: --sure 90 tam 900 kare (10 fps) yazar, 901 değil
        while i + 1 < len(kareler) and kareler[i + 1][0] <= t:
            i += 1
        if kareler[i][1] != gecerli_yol:
            gecerli, gecerli_yol = cv2.imread(str(kareler[i][1])), kareler[i][1]
        yazici.write(gecerli)
        yazilan += 1
        t = t0 + yazilan / a.fps
    yazici.release()
    print(f"{a.cikti}: {yazilan} kare, {yazilan / a.fps:.1f} sn, {w}x{h} "
          f"(kaynak {len(kareler)} kare, ortalama {len(kareler) / max(kareler[-1][0] - kareler[0][0], 1e-6):.1f} kare/sn)")


if __name__ == "__main__":
    main()
