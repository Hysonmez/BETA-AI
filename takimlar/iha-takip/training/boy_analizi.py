"""Hedef boyutuna göre başarım: dedektör tek başına ve takip sistemi (test-seti/).

1. Dedektör: hedefin görünür olduğu her karede tüm kare aranır (kartla aynı parça düzeni). Hedefi
   IoU >= 0,5 ile örten bir tespit var mı? Güven eşiği 0,3 ve 0,5 (doğrulama eşiği) için ayrı sayılır.
2. Takip: kartta alınan kare kare kutular (degerlendir.py çıktısı, kutular_<ad>.csv) gerçek kutuyla
   karşılaştırılır; IoU >= 0,5 olan karelerin oranı (takipçi tek başına / sistem).
Boy = max(genişlik, yükseklik), piksel.

Kullanım:
  python boy_analizi.py --test-seti ../test-seti --model ../model --kutular <kart çıktısı> --cikis boy.csv
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kurtarma import iou_dizi  # noqa: E402

BANTLAR = [(0, 8, "<8 px"), (8, 16, "8-16 px"), (16, 32, "16-32 px"), (32, 64, "32-64 px"), (64, 10 ** 9, ">64 px")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kutular", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--ornek", default=None, help="bant başına örnek kare montajı (png)")
    a = ap.parse_args()

    import onnxruntime as ort
    lib = Path(ort.__file__).parents[1] / "torch" / "lib"
    if lib.is_dir():
        ort.preload_dlls(directory=str(lib))
    from tespit import Dedektor
    ded = Dedektor(Path(a.model) / "dedektor", saglayicilar=["CUDAExecutionProvider", "CPUExecutionProvider"])

    satirlar, ornekler = [], {b[2]: [] for b in BANTLAR}
    for v in sorted((Path(a.test_seti) / "girdi").glob("*.mp4")):
        d = np.loadtxt(Path(a.test_seti) / "hedef" / f"{v.stem}.txt", delimiter=",", ndmin=2)
        gt, gor = d[:, :4], d[:, 4] > 0
        kt = np.loadtxt(Path(a.kutular) / f"kutular_{v.stem}.csv", delimiter=",", skiprows=1, ndmin=2)
        kap = cv2.VideoCapture(str(v))
        for j in range(len(gt)):
            ok, kare = kap.read()
            if not ok:
                break
            if not gor[j]:
                continue
            kutular, guven = ded.ara(kare)
            g = gt[j]
            boy = max(g[2], g[3])
            iou = iou_dizi(kutular, np.repeat(g[None], len(kutular), 0)) if len(kutular) else np.zeros(0)
            en_iyi = float(guven[iou >= 0.5].max()) if (iou >= 0.5).any() else 0.0
            a_iou = float(iou_dizi(kt[j:j + 1, 1:5], g[None])[0]) if j < len(kt) else 0.0
            b_iou = float(iou_dizi(kt[j:j + 1, 5:9], g[None])[0]) if j < len(kt) else 0.0
            satirlar.append((v.stem, j, boy, en_iyi, a_iou, b_iou))
            bant = next(b[2] for b in BANTLAR if b[0] <= boy < b[1])
            if a.ornek and len(ornekler[bant]) < 4 and j % 37 == 5:
                k = np.argmax(np.where(iou >= 0.5, guven, -1)) if len(iou) and (iou >= 0.5).any() else None
                ornekler[bant].append((kare.copy(), g, kutular[k] if k is not None else None, en_iyi, v.stem, j))
        kap.release()
        print(v.stem, "tamam", flush=True)
    r = np.array([s[2:] for s in satirlar], float)
    with open(a.cikis, "w", encoding="utf-8") as f:
        f.write("video,kare,boy,tespit_guveni,iou_takipci,iou_sistem\n")
        for s in satirlar:
            f.write("%s,%d,%.1f,%.3f,%.3f,%.3f\n" % s)

    print("\nhedef boyu   kare   dedektör bulma (IoU>=0,5)      takip: IoU>=0,5 olan kareler")
    print("                     güven>=0,3   güven>=0,5      takipçi tek   sistem")
    for lo, hi, ad in BANTLAR:
        m = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if not m.any():
            continue
        print("%-10s %6d     %5.1f%%       %5.1f%%          %5.1f%%      %5.1f%%" % (
            ad, m.sum(), 100 * np.mean(r[m, 1] >= 0.3), 100 * np.mean(r[m, 1] >= 0.5),
            100 * np.mean(r[m, 2] >= 0.5), 100 * np.mean(r[m, 3] >= 0.5)))
    print("%-10s %6d     %5.1f%%       %5.1f%%          %5.1f%%      %5.1f%%" % (
        "hepsi", len(r), 100 * np.mean(r[:, 1] >= 0.3), 100 * np.mean(r[:, 1] >= 0.5),
        100 * np.mean(r[:, 2] >= 0.5), 100 * np.mean(r[:, 3] >= 0.5)))

    if a.ornek:
        hucreler = []
        for lo, hi, ad in BANTLAR:
            for kare, g, k, gv, vad, j in ornekler[ad][:4]:
                x, y, w, h = g
                cx, cy = x + w / 2, y + h / 2
                yar = max(48, 1.6 * max(w, h))
                x0, y0 = int(max(0, cx - yar)), int(max(0, cy - yar))
                x1, y1 = int(min(kare.shape[1], cx + yar)), int(min(kare.shape[0], cy + yar))
                kes = kare[y0:y1, x0:x1].copy()
                olc = 220 / max(kes.shape[:2])
                kes = cv2.resize(kes, (int(kes.shape[1] * olc), int(kes.shape[0] * olc)), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(kes, (int((x - x0) * olc), int((y - y0) * olc)),
                              (int((x + w - x0) * olc), int((y + h - y0) * olc)), (0, 255, 0), 1)
                if k is not None:
                    cv2.rectangle(kes, (int((k[0] - x0) * olc), int((k[1] - y0) * olc)),
                                  (int((k[0] + k[2] - x0) * olc), int((k[1] + k[3] - y0) * olc)), (0, 220, 255), 2)
                tuval = np.zeros((250, 220, 3), np.uint8)
                tuval[:kes.shape[0], :kes.shape[1]] = kes
                yazi = "%s %dpx  %s" % (ad.split()[0], round(max(w, h)), ("guven %.2f" % gv) if gv > 0 else "BULUNAMADI")
                cv2.putText(tuval, yazi, (3, 243), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (255, 255, 255) if gv > 0 else (80, 80, 255), 1)
                hucreler.append(tuval)
            while len(hucreler) % 4:
                hucreler.append(np.zeros((250, 220, 3), np.uint8))
        satir = [np.hstack(hucreler[i:i + 4]) for i in range(0, len(hucreler), 4)]
        cv2.imwrite(a.ornek, np.vstack(satir))
        print("örnekler:", a.ornek)


if __name__ == "__main__":
    main()
