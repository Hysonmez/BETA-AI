"""Seçici eğitim verisi, kart hattının kendi koduyla (src/: aynı dedektör, takipçi ve ölçüler).

UAV-Anti-UAV Test bölümünün test-seti/liste.csv'de OLMAYAN videolarında VitTrack serbestçe
(geri beslemesiz) koşturulur. Her ADIM karede dedektör tüm kareyi arar, modül durumu kartta
olduğu gibi güncellenir ve o karedeki her aday için 18 ölçü ile doğru kutuyla IoU'su kaydedilir.
Her videonun ilk 900 karesi kullanılır (test setindeki gibi).

Bilgisayarda onnxruntime CUDA ile çalışır (yalnız hız için; ölçüler aynı kodla hesaplanır).

Kullanım:
  python secici_veri.py --kaynak <UAV-Anti-UAV/Test> --model ../model --test-seti ../test-seti --cikis adaylar.npz
"""
import argparse
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))

EN_COK_KARE = 900
_d = {}


def gt_oku(dosya):
    satirlar = []
    for satir in open(dosya):
        p = [q for q in satir.replace("\t", ",").replace(" ", ",").strip().split(",") if q]
        satirlar.append([float(q) for q in p[:4]] if len(p) >= 4 else [0.0, 0.0, 0.0, 0.0])
    return np.nan_to_num(np.array(satirlar))


def _baslat(model, saglayicilar, is_parcacigi):
    import onnxruntime as ort
    if "CUDAExecutionProvider" in saglayicilar:
        # Windows'ta CUDA/cuDNN DLL'leri torch'un lib klasöründen (torch'u yüklemeden)
        lib = Path(ort.__file__).parents[1] / "torch" / "lib"
        if lib.is_dir():
            ort.preload_dlls(directory=str(lib))
    from takipci import VitTakipci
    from tespit import Dedektor
    _d["dedektor"] = Dedektor(Path(model) / "dedektor", saglayicilar=saglayicilar, is_parcacigi=is_parcacigi)
    _d["ag"] = VitTakipci.oturum_ac(Path(model) / "takipci" / "vittrack.onnx", is_parcacigi,
                                    saglayicilar=saglayicilar)


def _video(arg):
    import cv2
    from kurtarma import ADIM, Kurtarma, iou_dizi
    from takipci import VitTakipci
    vno, d = arg
    d = Path(d)
    gt = gt_oku(d / "groundtruth_rect.txt")
    yok = np.loadtxt(d / "absent.txt", ndmin=1).astype(int)
    n = min(len(gt), len(yok), EN_COK_KARE)
    if yok[0] != 0 or gt[0][2] < 4 or gt[0][3] < 4:
        return vno, None
    kap = cv2.VideoCapture(str(next(d.glob("*.mp4"))))
    ok, kare = kap.read()
    if not ok:
        return vno, None
    kt = tuple(int(round(v)) for v in gt[0])
    tk = VitTakipci(_d["ag"])
    tk.init(kare, kt)
    modul = Kurtarma(None, kare, gt[0])
    kutu = np.array(kt, float)
    satirlar = []
    for j in range(1, n):
        ok, kare = kap.read()
        if not ok:
            break
        b, k = tk.update(kare)
        if b:
            kutu = np.array(k, float)
        if j % ADIM:
            continue
        kutular, guven = _d["dedektor"].ara(kare)
        aday, tab, dog = modul.veri(kare, j // ADIM, kutu, kutular, guven)
        if tab is None:
            continue
        gorunur = yok[j] == 0 and gt[j][2] > 0 and gt[j][3] > 0
        iou_gt = iou_dizi(aday, np.repeat(gt[j][None], len(aday), 0)) if gorunur else np.zeros(len(aday))
        tk_iou = float(iou_dizi(kutu[None], gt[j][None])[0]) if gorunur else 0.0
        ek = np.column_stack([np.full(len(aday), vno), np.full(len(aday), j // ADIM),
                              np.full(len(aday), int(dog)), iou_gt, np.full(len(aday), tk_iou)])
        satirlar.append(np.hstack([ek, tab]))
    kap.release()
    return vno, (np.vstack(satirlar) if satirlar else np.zeros((0, 23)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--isci", type=int, default=6)
    ap.add_argument("--cpu", action="store_true", help="CUDA yerine CPU (işçi başına --is-parcacigi iş parçacığı)")
    ap.add_argument("--is-parcacigi", type=int, default=2)
    ap.add_argument("--sinir", type=int, default=0)
    a = ap.parse_args()

    with open(Path(a.test_seti) / "liste.csv") as f:
        test_videolari = {r["kaynak_video"] for r in csv.DictReader(f)}
    videolar = sorted(p for p in Path(a.kaynak).iterdir() if p.is_dir() and p.name not in test_videolari)
    if a.sinir:
        videolar = videolar[::max(len(videolar) // a.sinir, 1)][:a.sinir]
    print("%d video (test setindeki %d video dışarıda)" % (len(videolar), len(test_videolari)), flush=True)
    saglayicilar = ["CPUExecutionProvider"] if a.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]

    sonuc = {}
    bas = time.time()
    with mp.get_context("spawn").Pool(a.isci, initializer=_baslat,
                                      initargs=(a.model, saglayicilar, a.is_parcacigi)) as havuz:
        for i, (vno, s) in enumerate(havuz.imap_unordered(_video, list(enumerate(map(str, videolar)))), 1):
            if s is not None:
                sonuc[vno] = s
            if i % 20 == 0 or i == len(videolar):
                n = sum(len(v) for v in sonuc.values())
                print("%3d/%d video  %d aday  %.1f dk" % (i, len(videolar), n, (time.time() - bas) / 60), flush=True)
    from kurtarma import OLCULER
    tum = np.vstack([sonuc[k] for k in sorted(sonuc)])
    np.savez_compressed(a.cikis, veri=tum, sutunlar=np.array(["video", "t", "dogrulandi", "iou_gt", "tk_iou"] + OLCULER),
                        videolar=np.array([p.name for p in videolar]))
    print("kaydedildi:", a.cikis, tum.shape)


if __name__ == "__main__":
    main()
