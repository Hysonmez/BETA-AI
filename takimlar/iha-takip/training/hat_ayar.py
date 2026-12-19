"""Kurtarma modülünün eşiklerini uçtan uca, geri beslemeli hatla ayarlar (test seti KULLANILMAZ).

Seçicinin çağrı başına ölçüsü (secici_egit.py) geri beslemenin kalıcılığını görmez: yanlış bir
geçiş takipçiyi yanlış nesneyle yeniden başlatır ve iz uzun süre bozuk kalır. Burada hattın kendisi
(src/degerlendir.py'deki döngü) ayar videolarında koşturulur ve video başına AUC ortalaması
karşılaştırılır.

Ayar videoları: seçici verisindeki 408 Test videosundan her 4.'sü (sabit kural). Seçici bu videolar
DIŞARIDA bırakılarak eğitilir (secici_egit.py --dislanan), yoksa kendi gördüğü videolarda ölçülmüş olur.

1. aşama: ayar videolarında dedektör tespitleri bir kez hesaplanıp saklanır (yapılandırmadan bağımsız).
2. aşama: her (R, KUTU_EN_AZ) çifti için sistem akışı bu tespitlerle koşturulur.

Kullanım:
  python hat_ayar.py tespit --kaynak <UAV-Anti-UAV/Test> --model ../model --secici-veri adaylar.npz --onbellek tespit.npz
  python hat_ayar.py ayar --kaynak <UAV-Anti-UAV/Test> --model ../model --secici secici_ayar.npz --onbellek tespit.npz
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))

EN_COK_KARE = 900
R_IZGARA = [0.10, 0.20, 0.35, 0.50]
KUTU_IZGARA = [0.20, 0.35, 0.50, 1.01]     # 1.01: geri besleme yok
_d = {}


def ayar_videolari(secici_veri):
    videolar = sorted(str(v) for v in np.load(secici_veri)["videolar"])
    return videolar[::4]


def gt_oku(d):
    satirlar = []
    for satir in open(d / "groundtruth_rect.txt"):
        p = [q for q in satir.replace("\t", ",").replace(" ", ",").strip().split(",") if q]
        satirlar.append([float(q) for q in p[:4]] if len(p) >= 4 else [0.0, 0.0, 0.0, 0.0])
    gt = np.nan_to_num(np.array(satirlar))
    yok = np.loadtxt(d / "absent.txt", ndmin=1).astype(int)
    n = min(len(gt), len(yok), EN_COK_KARE)
    gor = (yok[:n] == 0) & (gt[:n, 2] > 0) & (gt[:n, 3] > 0)
    return gt[:n], gor


def _baslat(model, saglayicilar, is_parcacigi, secici_yolu):
    import onnxruntime as ort
    if "CUDAExecutionProvider" in saglayicilar:
        lib = Path(ort.__file__).parents[1] / "torch" / "lib"
        if lib.is_dir():
            ort.preload_dlls(directory=str(lib))
    from kurtarma import Secici
    from takipci import VitTakipci
    from tespit import Dedektor
    if secici_yolu is None:
        _d["dedektor"] = Dedektor(Path(model) / "dedektor", saglayicilar=saglayicilar, is_parcacigi=is_parcacigi)
    else:
        _d["secici"] = Secici(secici_yolu)
    _d["ag"] = VitTakipci.oturum_ac(Path(model) / "takipci" / "vittrack.onnx", is_parcacigi,
                                    saglayicilar=saglayicilar)


def _tespit_video(d):
    import cv2
    from kurtarma import ADIM
    d = Path(d)
    gt, gor = gt_oku(d)
    if not gor[0] or gt[0][2] < 4 or gt[0][3] < 4:
        return d.name, None
    kap = cv2.VideoCapture(str(next(d.glob("*.mp4"))))
    sonuc = {}
    for j in range(len(gt)):
        ok, kare = kap.read()
        if not ok:
            break
        if j and j % ADIM == 0:
            sonuc[j] = _d["dedektor"].ara(kare)
    kap.release()
    return d.name, sonuc


def _ayar_video(arg):
    from degerlendir import auc, video_isle
    d, tespitler, R, kutu, a_akisi = arg
    d = Path(d)
    gt, gor = gt_oku(d)
    _d["secici"].R = R
    s = video_isle(next(d.glob("*.mp4")), gt, gor, None, _d["ag"], _d["secici"], kutu_en_az=kutu,
                   tespit=lambda kare, j: tespitler[j], a_akisi=a_akisi)
    return d.name, auc(s["a_iou"]) if a_akisi else None, auc(s["b_iou"]), s["kurtarma"], s["yeniden"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asama", choices=["tespit", "ayar"])
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--onbellek", required=True)
    ap.add_argument("--secici-veri", help="tespit: ayar videolarının listesi için")
    ap.add_argument("--secici", help="ayar: ayar videoları dışlanarak eğitilmiş seçici")
    ap.add_argument("--isci", type=int, default=4)
    ap.add_argument("--is-parcacigi", type=int, default=2)
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    saglayicilar = (["CUDAExecutionProvider", "CPUExecutionProvider"] if a.cuda else ["CPUExecutionProvider"])
    ctx = mp.get_context("spawn")

    if a.asama == "tespit":
        videolar = [str(Path(a.kaynak) / v) for v in ayar_videolari(a.secici_veri)]
        print("%d ayar videosu" % len(videolar), flush=True)
        onbellek, bas = {}, time.time()
        with ctx.Pool(a.isci, initializer=_baslat, initargs=(a.model, saglayicilar, a.is_parcacigi, None)) as h:
            for i, (ad, s) in enumerate(h.imap_unordered(_tespit_video, videolar), 1):
                if s is not None:
                    onbellek[ad] = s
                if i % 10 == 0:
                    print("%d/%d  %.1f dk" % (i, len(videolar), (time.time() - bas) / 60), flush=True)
        np.save(a.onbellek, onbellek, allow_pickle=True)
        print("kaydedildi:", a.onbellek, len(onbellek))
        return

    onbellek = np.load(a.onbellek, allow_pickle=True).item()
    adlar = sorted(onbellek)
    print("%d ayar videosu" % len(adlar), flush=True)
    sonuclar = []
    with ctx.Pool(a.isci, initializer=_baslat, initargs=(a.model, saglayicilar, a.is_parcacigi, a.secici)) as h:
        a_auc = None
        for R in R_IZGARA:
            for kutu in KUTU_IZGARA:
                bas = time.time()
                isler = [(str(Path(a.kaynak) / ad), onbellek[ad], R, kutu, a_auc is None) for ad in adlar]
                r = list(h.imap_unordered(_ayar_video, isler))
                if a_auc is None:
                    a_auc = float(np.mean([x[1] for x in r]))
                    print("takipçi tek başına: %.4f" % a_auc, flush=True)
                b = float(np.mean([x[2] for x in r]))
                sonuclar.append((R, kutu, b, sum(x[3] for x in r), sum(x[4] for x in r)))
                print("R=%.2f  KUTU_EN_AZ=%.2f  sistem %.4f (%+.4f)  kurtarma %d  yeniden başlatma %d  %.1f dk" % (
                    R, kutu, b, b - a_auc, sonuclar[-1][3], sonuclar[-1][4], (time.time() - bas) / 60), flush=True)
    en_iyi = max(sonuclar, key=lambda x: x[2])
    print("EN İYİ: R=%.2f KUTU_EN_AZ=%.2f sistem %.4f (takipçi %.4f)" % (en_iyi[0], en_iyi[1], en_iyi[2], a_auc))


if __name__ == "__main__":
    main()
