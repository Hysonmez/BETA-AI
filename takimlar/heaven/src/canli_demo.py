"""Canlı demo: panel görüntülerini zaman sırasıyla bir kamera akışı gibi işler.

Fiziksel kart olmadığında uzaktan erişim kartının "Masaüstü" ekranında çalıştırılır.
Eğitimde hiç kullanılmamış bir günün kareleri (veri_hazirla.py -> demo/) sabit hızda
okunur, her kare TIDL ile işlenir. Ekranda: panel görüntüsü, tahmin edilen ve ölçülen
güç kaybı, ikisinin zaman içindeki eğrisi, FPS ve kullanılan sağlayıcı.

Kullanım (kartta, Masaüstü terminalinde):
    sudo su
    source /opt/t3-edgeai-env
    python3 src/canli_demo.py --kareler ~/demo --model model --hiz 8
Pencereyi kapatmak için q.

Gerekirse OpenCV: pip install --user opencv-python==4.10.0.84 (kalıcı olması için /home altına kurulur)
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Tahminci  # noqa: E402
from onisleme import goruntu_oku, tensore_cevir  # noqa: E402
from veri_adi import coz  # noqa: E402

ESIK = 10.0
GEN, YUK = 1200, 620
GRAFIK = (620, 80, 1170, 560)  # x0, y0, x1, y1
YESIL, KIRMIZI, BEYAZ, GRI, TURUNCU = (90, 200, 90), (60, 60, 230), (235, 235, 235), (120, 120, 120), (0, 165, 255)


def grafik_ciz(cv2, tuval, gercek, tahmin, ust):
    x0, y0, x1, y1 = GRAFIK
    cv2.rectangle(tuval, (x0, y0), (x1, y1), GRI, 1)
    for deger in (0, ESIK, ust):
        y = int(y1 - (y1 - y0) * deger / ust)
        cv2.line(tuval, (x0, y), (x1, y), (60, 60, 60), 1)
        cv2.putText(tuval, f"%{deger:.0f}", (x0 - 45, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRI, 1)
    for seri, renk in ((gercek, YESIL), (tahmin, TURUNCU)):
        if len(seri) < 2:
            continue
        xs = np.linspace(x0, x1, seri.maxlen)[-len(seri):]
        ys = y1 - (y1 - y0) * np.clip(np.array(seri), 0, ust) / ust
        cv2.polylines(tuval, [np.stack([xs, ys], 1).astype(np.int32)], False, renk, 2)
    cv2.putText(tuval, "olculen", (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YESIL, 2)
    cv2.putText(tuval, "tahmin (T3-GEM-O1)", (x0 + 110, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TURUNCU, 2)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--kareler", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "model")
    p.add_argument("--hiz", type=float, default=8.0, help="saniyedeki kare (akış hızı)")
    p.add_argument("--adim", type=int, default=6, help="her N. kareyi oynat (5 sn'lik kayıtları hızlandırır)")
    args = p.parse_args()

    try:
        import cv2
    except ImportError:
        print("OpenCV yok: pip install --user opencv-python==4.10.0.84", file=sys.stderr)
        return 1

    kareler = sorted((q for q in args.kareler.iterdir() if coz(q.name)), key=lambda q: coz(q.name).zaman)
    kareler = kareler[:: args.adim]
    if not kareler:
        print(f"{args.kareler} içinde DeepSolarEye karesi yok", file=sys.stderr)
        return 1

    tahminci = Tahminci(args.model)
    gercek, tahmin = deque(maxlen=240), deque(maxlen=240)
    ust = max(30.0, max(coz(q.name).kayip_yuzde for q in kareler) * 1.1)
    sureler = deque(maxlen=30)
    cv2.namedWindow("Gunes paneli kirlenme kaybi", cv2.WINDOW_AUTOSIZE)
    try:
        for kare in kareler:
            bas = time.perf_counter()
            goruntu = goruntu_oku(kare)
            t0 = time.perf_counter()
            y = tahminci.tahmin(tensore_cevir(goruntu))
            sureler.append((time.perf_counter() - t0) * 1000)
            kayit = coz(kare.name)
            gercek.append(kayit.kayip_yuzde)
            tahmin.append(y)

            tuval = np.full((YUK, GEN, 3), 25, np.uint8)
            panel = cv2.resize(cv2.cvtColor(goruntu, cv2.COLOR_RGB2BGR), (480, 480), interpolation=cv2.INTER_NEAREST)
            tuval[80:560, 40:520] = panel
            cv2.putText(tuval, "Kirlenme kaynakli guc kaybi - T3-GEM-O1", (40, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, BEYAZ, 2)
            cv2.putText(tuval, kayit.zaman.strftime("%Y-%m-%d %H:%M:%S"), (40, 590),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRI, 1)
            renk = KIRMIZI if y >= ESIK else YESIL
            cv2.putText(tuval, f"Tahmin: %{y:5.1f}   Olculen: %{kayit.kayip_yuzde:5.1f}",
                        (620, 595), cv2.FONT_HERSHEY_SIMPLEX, 0.75, BEYAZ, 2)
            if y >= ESIK:
                cv2.putText(tuval, "TEMIZLIK ONERILIR", (330, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
            cv2.putText(tuval, f"{tahminci.saglayici}  |  cikarim {np.mean(sureler):.1f} ms  "
                               f"({1000 / max(np.mean(sureler), 1e-3):.0f} FPS)",
                        (620, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRI, 1)
            grafik_ciz(cv2, tuval, gercek, tahmin, ust)
            cv2.imshow("Gunes paneli kirlenme kaybi", tuval)

            bekle = max(1, int((1 / args.hiz - (time.perf_counter() - bas)) * 1000))
            if cv2.waitKey(bekle) & 0xFF == ord("q"):
                break
    finally:
        tahminci.kapat()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
