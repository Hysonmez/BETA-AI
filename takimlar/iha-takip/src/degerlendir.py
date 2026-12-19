"""test-seti/ üzerinde takip başarımı: VitTrack + kurtarma modülü + geri besleme.

Her video için hedef ilk karede verilir (tek geçiş, OPE). Metrik: başarı eğrisinin altındaki alan (AUC).
IoU eşiği 0'dan 1'e 21 adımda taranır, her eşikte IoU'su eşiği geçen karelerin oranı alınır ve
ortalanır; video başına hesaplanıp videolar üzerinden ortalanır. Yalnız hedefin görünür olduğu kareler
sayılır.

Kullanım:
  python3 src/degerlendir.py --test-seti test-seti --model-dizini model --sonuc /tmp/sonuc.json [--cpu]
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from kurtarma import ADIM, Kurtarma, Secici, iou_dizi
from takipci import VitTakipci
from tespit import Dedektor

ESIKLER = np.linspace(0, 1, 21)
KAYIP_ESIK = 0.10


def auc(iou):
    return float(np.mean([np.mean(np.asarray(iou) > e) for e in ESIKLER]))


def merkez_hatasi(a, b):
    return float(np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2))


def hedef_oku(yol):
    """Satır başına x,y,g,h,gorunur."""
    d = np.loadtxt(yol, delimiter=",", ndmin=2)
    return d[:, :4], d[:, 4].astype(bool)


def video_isle(yol, gt, gor, dedektor, ag, secici, yaz=None, kutu_en_az=None, tespit=None):
    """Bir videoyu sistemle işler. tespit: (kare, kare_no) -> (kutular, guven); verilmezse dedektör tüm
    kareyi arar (eşik ayarında, training/hat_ayar.py, önceden hesaplanmış tespitler verilir)."""
    if kutu_en_az is None:
        kutu_en_az = secici.kutu_en_az
    if tespit is None:
        def tespit(kare, _):
            return dedektor.ara(kare)
    kap = cv2.VideoCapture(str(yol))
    ok, kare = kap.read()
    if not ok:
        raise RuntimeError(f"video okunamadı: {yol}")
    kt = tuple(int(round(v)) for v in gt[0])
    tk = VitTakipci(ag)
    tk.init(kare, kt)
    modul = Kurtarma(secici, kare, gt[0])
    kutu = np.array(kt, float)
    s = dict(iou=[], hata=[], cozme_ms=[], takip_ms=[], hat_ms=[], modul_ms=[], kurtarma=0, yeniden=0)
    for j in range(len(gt)):
        if j:
            t0 = time.perf_counter()
            ok, kare = kap.read()
            if not ok:
                break
            t1 = time.perf_counter()
            b, k = tk.update(kare)
            if b:
                kutu = np.array(k, float)
            t2 = time.perf_counter()
            if j % ADIM == 0:
                kutular, guven = tespit(kare, j)
                kutu, degisti, g = modul.karar(kare, j // ADIM, kutu, kutular, guven)
                if degisti:
                    s["kurtarma"] += 1
                    if g >= kutu_en_az:                       # geri besleme
                        tk = VitTakipci(ag)
                        tk.init(kare, tuple(int(round(v)) for v in kutu))
                        s["yeniden"] += 1
                s["modul_ms"].append((time.perf_counter() - t2) * 1000)
            t3 = time.perf_counter()
            s["cozme_ms"].append((t1 - t0) * 1000)
            s["takip_ms"].append((t2 - t1) * 1000)
            s["hat_ms"].append((t3 - t0) * 1000)
        if yaz is not None:
            yaz.write("%d,%.1f,%.1f,%.1f,%.1f\n" % (j, *kutu))
        if gor[j]:
            s["iou"].append(float(iou_dizi(kutu[None], gt[j][None])[0]))
            s["hata"].append(merkez_hatasi(kutu, gt[j]))
    kap.release()
    s["kare"] = j + 1
    s["modul"] = modul.cagri
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model-dizini", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcıyı kullanma (hız karşılaştırması için)")
    ap.add_argument("--sinir", type=int, default=0, help="yalnız ilk N video (deneme)")
    ap.add_argument("--is-parcacigi", type=int, default=4, help="takipçinin CPU iş parçacığı")
    ap.add_argument("--pc-cuda", action="store_true", help="yalnız bilgisayarda geliştirme: onnxruntime CUDA")
    a = ap.parse_args()
    saglayicilar = None
    if a.pc_cuda:
        import torch  # noqa: F401  (Windows'ta CUDA/cuDNN DLL'leri torch'tan yüklensin)
        saglayicilar = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    test, model = Path(a.test_seti), Path(a.model_dizini)
    cikti = Path(a.sonuc).parent
    cikti.mkdir(parents=True, exist_ok=True)
    dedektor = Dedektor(model / "dedektor", cpu_zorla=a.cpu, saglayicilar=saglayicilar)
    ag = VitTakipci.oturum_ac(model / "takipci" / "vittrack.onnx", a.is_parcacigi, saglayicilar=saglayicilar)
    secici = Secici(model / "secici" / "secici.npz")
    print(f"dedektör: {'TIDL (C7x/MMA)' if dedektor.tidl else 'CPU'}, takipçi: CPU ({a.is_parcacigi} iş parçacığı)",
          flush=True)

    videolar = sorted((test / "girdi").glob("*.mp4"))
    if a.sinir:
        videolar = videolar[:a.sinir]
    satirlar, hepsi = [], []
    bas = time.time()
    try:
        for i, v in enumerate(videolar, 1):
            gt, gor = hedef_oku(test / "hedef" / f"{v.stem}.txt")
            with open(cikti / f"kutular_{v.stem}.csv", "w") as f:
                f.write("kare,x,y,g,h\n")
                s = video_isle(v, gt, gor, dedektor, ag, secici, yaz=f)
            hepsi.append(s)
            satirlar.append((v.stem, s["kare"], auc(s["iou"]), s["kurtarma"], s["yeniden"]))
            print("%2d/%d %-14s %5d kare  AUC %.3f  (kurtarma %d, yeniden başlatma %d)  %.0f sn" % (
                i, len(videolar), v.stem, s["kare"], satirlar[-1][2], s["kurtarma"], s["yeniden"],
                time.time() - bas), flush=True)
    finally:
        dedektor.kapat()           # TIDL oturumu her durumda kapansın (C7x kaynakları açık kalmasın)

    iou = np.concatenate([s["iou"] for s in hepsi])
    hata = np.concatenate([s["hata"] for s in hepsi])
    hat = np.concatenate([s["hat_ms"] for s in hepsi])   # kare başına: çözme + takip + (varsa) modül
    sonuc = {
        "metrik_adi": "Basari AUC (tek nesne takibi, OPE)",
        "metrik_degeri": round(float(np.mean([r[2] for r in satirlar])), 4),
        "fps": round(1000.0 / float(hat.mean()), 2),
        "gecikme_ort_ms": round(float(hat.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(hat, 95)), 2),
        "ornek_sayisi": len(satirlar),
        "ek_metrikler": {
            "kayip_kare_orani": round(float(np.mean(iou < KAYIP_ESIK)), 4),
            "iou_0_5_kare_orani": round(float(np.mean(iou >= 0.5)), 4),
            "hassasiyet_20px": round(float(np.mean(hata <= 20)), 4),
            "kare_sayisi": int(sum(s["kare"] for s in hepsi)),
            "modul_cagri": int(sum(s["modul"] for s in hepsi)),
            "kurtarma": int(sum(s["kurtarma"] for s in hepsi)),
            "yeniden_baslatma": int(sum(s["yeniden"] for s in hepsi)),
            "dedektor_ms_parca": round(float(np.mean(dedektor.sureler)), 2) if dedektor.sureler else 0.0,
            "takipci_ms": round(float(np.mean(np.concatenate([s["takip_ms"] for s in hepsi]))), 2),
            "modul_ms": round(float(np.mean(np.concatenate([s["modul_ms"] for s in hepsi]))), 2),
            "tidl_aktif": 1 if dedektor.tidl else 0,
        },
    }
    Path(a.sonuc).write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))
    with open(cikti / "videolar.csv", "w") as f:
        f.write("video,kare,auc,kurtarma,yeniden_baslatma\n")
        for r in satirlar:
            f.write("%s,%d,%.4f,%d,%d\n" % r)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
