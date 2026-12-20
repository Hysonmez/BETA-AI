"""ONNX modeli hizlandirici (C7x/MMA) icin derler ve bilgisayarda benzetimle dogrular.
Ubuntu x86 + Python 3.10 + TI araclari 11_00_06_00 ister; hizlandirici_derle.ipynb bunu Colab'da kurar.
  python derle.py derle  --model m.onnx --kareler KLASOR --cikti artifacts
  python derle.py dogrula --model m.onnx --kareler KLASOR --cikti artifacts"""
import argparse
import glob
import os
import shutil
import sys

import cv2
import numpy as np
import onnxruntime as ort

from model_calistir import Model, hazirla

ap = argparse.ArgumentParser()
ap.add_argument("is_", choices=("derle", "dogrula"))
ap.add_argument("--model", required=True)
ap.add_argument("--kareler", required=True, help="resim ve/veya video iceren klasor")
ap.add_argument("--cikti", required=True)
ap.add_argument("--tidl", default=os.environ.get("TIDL_TOOLS_PATH", ""))
ap.add_argument("--adet", type=int, default=15)
ap.add_argument("--yineleme", type=int, default=10)
ap.add_argument("--bit", type=int, default=8, choices=(8, 16))
ap.add_argument("--dogruluk", type=int, default=1, choices=(0, 1))
ap.add_argument("--islemcide", default="", help="islemciye birakilacak katman turleri, or. MatMul,Softmax")
a = ap.parse_args()


def kareleri_oku(klasor, adet):
    """Resimleri ve videolardan esit aralikli kareleri toplar."""
    yollar = sorted(y for y in glob.glob(os.path.join(klasor, "**", "*"), recursive=True) if os.path.isfile(y))
    resim = [y for y in yollar if y.lower().endswith((".jpg", ".jpeg", ".png"))]
    video = [y for y in yollar if y.lower().endswith((".mkv", ".mp4", ".avi", ".mov"))]
    hepsi = []
    for y in resim[::max(1, len(resim) // adet)][:adet]:
        hepsi.append(cv2.imread(y))
    for y in video:
        v, i, aday = cv2.VideoCapture(y), 0, []
        while len(aday) < 100:
            if not v.grab():
                break
            if i % 30 == 0:
                aday.append(v.retrieve()[1])
            i += 1
        hepsi += aday
    hepsi = [k for k in hepsi if k is not None]
    sec = np.linspace(0, len(hepsi) - 1, min(adet, len(hepsi))).astype(int)
    return [hepsi[i] for i in sec]


def derle(kareler):
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        sys.exit("Bu ortamda TIDLCompilationProvider yok")
    if not os.path.isdir(a.tidl):
        sys.exit("tidl_tools klasoru bulunamadi, --tidl ile verin")
    gecici = a.cikti + "_yeni"  # yarim kalan derleme eskisini bozmasin
    shutil.rmtree(gecici, ignore_errors=True)
    os.makedirs(gecici)
    sec = {"tidl_tools_path": a.tidl, "artifacts_folder": gecici, "tensor_bits": a.bit, "debug_level": 1,
           "accuracy_level": a.dogruluk,
           "advanced_options:calibration_frames": len(kareler),
           "advanced_options:calibration_iterations": a.yineleme if a.dogruluk else 1}
    if a.islemcide:
        sec["deny_list:layer_type"] = a.islemcide
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(a.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                             provider_options=[sec, {}], sess_options=so)
    g = s.get_inputs()[0]
    for i, k in enumerate(kareler):
        s.run(None, {g.name: hazirla(k, *g.shape[2:])[0]})
        print("kalibrasyon %d/%d" % (i + 1, len(kareler)), flush=True)
    del s
    if not os.path.exists(gecici + "/allowedNode.txt") or not glob.glob(gecici + "/*_net.bin"):
        sys.exit("Derleme tamamlanmadi: cikti dosyalari olusmadi")
    shutil.rmtree(a.cikti, ignore_errors=True)
    os.rename(gecici, a.cikti)
    print("TAMAM:", a.cikti)


def dogrula(kareler):
    """8-bit derlenmis model ile orijinali ayni karelerde karsilastirir (benzetim yavastir)."""
    asil, hizli = Model(a.model), Model(a.model, a.cikti)
    if hizli.donanim != "hizlandirici":
        sys.exit("Derlenmis model yuklenemedi")
    asil_kutu = 0
    for i, k in enumerate(kareler):
        x = hazirla(k, asil.h, asil.w)[0]
        p, q = (m.oturum.run(None, {m.ad: x}) for m in (asil, hizli))
        sp, sq = (max(float(c.max()) for c in r[1::2]) for r in (p, q))
        ska = lambda v: 1 / (1 + np.exp(-v))
        b1, b2 = asil.bul(k), hizli.bul(k)
        asil_kutu += len(b1)
        print("kare %d | en yuksek skor: asil %.3f, derlenmis %.3f | kutu: asil %d, derlenmis %d" % (
            i, ska(sp), ska(sq), len(b1), len(b2)), flush=True)
    if not asil_kutu:
        print("UYARI: asil model bu karelerde IHA bulmadi; bu kontrol isabet hakkinda bir sey soylemez.")


if __name__ == "__main__":
    kareler = kareleri_oku(a.kareler, a.adet)
    if not kareler:
        sys.exit("Okunabilir resim veya video yok: " + a.kareler)
    print(len(kareler), "kare")
    (derle if a.is_ == "derle" else dogrula)(kareler)
