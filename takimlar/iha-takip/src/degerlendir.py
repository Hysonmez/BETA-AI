"""test-seti/ üzerinde takip başarımı: takipçi tek başına (A) ve takipçi + kurtarma modülü (B).

Her video için hedef ilk karede verilir (tek geçiş, OPE). İki akış aynı videoyu aynı anda işler:
  A) VitTrack tek başına
  B) VitTrack + kurtarma modülü + geri besleme (sistemin kendisi)
Metrik: başarı eğrisinin altındaki alan (AUC). IoU eşiği 0'dan 1'e 21 adımda taranır, her eşikte
IoU'su eşiği geçen karelerin oranı alınır ve ortalanır; video başına hesaplanıp videolar üzerinden
ortalanır. Yalnız hedefin görünür olduğu kareler sayılır.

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


def video_isle(yol, gt, gor, dedektor, ag, secici, yaz=None, kutu_en_az=None, tespit=None, a_akisi=True):
    """tespit: (kare, kare_no) -> (kutular, guven). Verilmezse dedektör tüm kareyi arar; eşik ayarında
    (training/hat_ayar.py) önceden hesaplanmış tespitler verilir. a_akisi=False: yalnız sistem akışı."""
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
    a_tk, b_tk = VitTakipci(ag), VitTakipci(ag)
    a_tk.init(kare, kt)
    b_tk.init(kare, kt)
    modul = Kurtarma(secici, kare, gt[0])
    a_kutu = np.array(kt, float)
    b_kutu = np.array(kt, float)
    s = dict(a_iou=[], b_iou=[], a_hata=[], b_hata=[], b_ms=[], a_ms=[], cozme_ms=[], modul_ms=[],
             kurtarma=0, yeniden=0)
    n = len(gt)
    for j in range(n):
        if j:
            t0 = time.perf_counter()
            ok, kare = kap.read()
            if not ok:
                break
            t1 = time.perf_counter()
            if a_akisi:
                a_ok, a_k = a_tk.update(kare)
                if a_ok:
                    a_kutu = np.array(a_k, float)
            t2 = time.perf_counter()
            b_ok, b_k = b_tk.update(kare)
            if b_ok:
                b_kutu = np.array(b_k, float)
            if j % ADIM == 0:
                tm = time.perf_counter()
                kutular, guven = tespit(kare, j)
                b_kutu, degisti, g = modul.karar(kare, j // ADIM, b_kutu, kutular, guven)
                if degisti:
                    s["kurtarma"] += 1
                    if g >= kutu_en_az:                       # geri besleme
                        b_tk = VitTakipci(ag)
                        b_tk.init(kare, tuple(int(round(v)) for v in b_kutu))
                        s["yeniden"] += 1
                s["modul_ms"].append((time.perf_counter() - tm) * 1000)
            t3 = time.perf_counter()
            s["cozme_ms"].append((t1 - t0) * 1000)
            s["a_ms"].append((t2 - t1) * 1000)
            s["b_ms"].append((t3 - t2) * 1000)
        if yaz is not None:
            yaz.write("%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n" % (j, *a_kutu, *b_kutu))
        if gor[j]:
            s["a_iou"].append(float(iou_dizi(a_kutu[None], gt[j][None])[0]))
            s["b_iou"].append(float(iou_dizi(b_kutu[None], gt[j][None])[0]))
            s["a_hata"].append(merkez_hatasi(a_kutu, gt[j]))
            s["b_hata"].append(merkez_hatasi(b_kutu, gt[j]))
    kap.release()
    s["kare"] = j + 1
    s["modul"] = modul.cagri
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model-dizini", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcıyı kullanma (karşılaştırma için)")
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
    for i, v in enumerate(videolar, 1):
        gt, gor = hedef_oku(test / "hedef" / f"{v.stem}.txt")
        with open(cikti / f"kutular_{v.stem}.csv", "w") as f:
            f.write("kare,a_x,a_y,a_g,a_h,b_x,b_y,b_g,b_h\n")
            s = video_isle(v, gt, gor, dedektor, ag, secici, yaz=f)
        hepsi.append(s)
        a_auc, b_auc = auc(s["a_iou"]), auc(s["b_iou"])
        satirlar.append((v.stem, s["kare"], a_auc, b_auc, s["kurtarma"], s["yeniden"]))
        print("%2d/%d %-14s %5d kare  A %.3f  B %.3f  (kurtarma %d, yeniden başlatma %d)  %.0f sn" % (
            i, len(videolar), v.stem, s["kare"], a_auc, b_auc, s["kurtarma"], s["yeniden"],
            time.time() - bas), flush=True)

    a_auc = float(np.mean([r[2] for r in satirlar]))
    b_auc = float(np.mean([r[3] for r in satirlar]))
    a_iou = np.concatenate([s["a_iou"] for s in hepsi])
    b_iou = np.concatenate([s["b_iou"] for s in hepsi])
    a_hata = np.concatenate([s["a_hata"] for s in hepsi])
    b_hata = np.concatenate([s["b_hata"] for s in hepsi])
    b_ms = np.concatenate([s["b_ms"] for s in hepsi])
    a_ms = np.concatenate([s["a_ms"] for s in hepsi])
    cozme = np.concatenate([s["cozme_ms"] for s in hepsi])
    hat = b_ms + cozme                       # sistemin kare başına süresi: çözme + takip + modül
    sonuc = {
        "metrik_adi": "Basari AUC (takip, OPE; VitTrack + kurtarma modulu)",
        "metrik_degeri": round(b_auc, 4),
        "fps": round(1000.0 / float(hat.mean()), 2),
        "gecikme_ort_ms": round(float(hat.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(hat, 95)), 2),
        "ornek_sayisi": len(satirlar),
        "ek_metrikler": {
            "auc_takipci_tek": round(a_auc, 4),
            "auc_kazanc": round(b_auc - a_auc, 4),
            "kayip_kare_orani_sistem": round(float(np.mean(b_iou < KAYIP_ESIK)), 4),
            "kayip_kare_orani_takipci": round(float(np.mean(a_iou < KAYIP_ESIK)), 4),
            "hassasiyet_20px_sistem": round(float(np.mean(b_hata <= 20)), 4),
            "hassasiyet_20px_takipci": round(float(np.mean(a_hata <= 20)), 4),
            "kare_sayisi": int(sum(s["kare"] for s in hepsi)),
            "modul_cagri": int(sum(s["modul"] for s in hepsi)),
            "kurtarma": int(sum(s["kurtarma"] for s in hepsi)),
            "yeniden_baslatma": int(sum(s["yeniden"] for s in hepsi)),
            "dedektor_ms_parca": round(float(np.mean(dedektor.sureler)), 2) if dedektor.sureler else 0.0,
            "takipci_ms": round(float(a_ms.mean()), 2),
            "modul_ms": round(float(np.mean(np.concatenate([s["modul_ms"] for s in hepsi]))), 2),
            "tidl_aktif": 1 if dedektor.tidl else 0,
        },
    }
    Path(a.sonuc).write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))
    with open(cikti / "videolar.csv", "w") as f:
        f.write("video,kare,auc_takipci,auc_sistem,kurtarma,yeniden_baslatma\n")
        for r in satirlar:
            f.write("%s,%d,%.4f,%.4f,%d,%d\n" % r)
    dedektor.kapat()
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
