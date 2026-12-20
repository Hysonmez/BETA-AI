#!/usr/bin/env python3
"""
Derlenmis modeli T3 Gemstone O1 uzerinde calistirir ve olcer.

  - yukleniyor mu            (artifacts karta uyuyor mu)
  - gercekten C7x'te mi      (TIDL saglayicisi acik mi)
  - ne kadar hizli           (gecikme, p95, fps)
  - ne kadar dogru           (maske verilirse TOPLU IoU)
  - CPU'ya gore kac kat      (--cpu-karsilastir)

ONEMLI: asagidaki ORT ve STD, Mac'teki veri.py ile BIREBIR AYNI.
Degistirirsen model hata vermez, sadece maskeler sacmalar.

Ornek (takim klasorunden, root ile; TIDL /dev/mem ister):
    sudo -E python3 src/kartta.py --onnx model/model.onnx --artifacts model/artifacts \\
        --girdi test-seti/goruntuler --maskeler test-seti/maskeler --cpu-karsilastir
"""
import argparse, glob, os, sys, time
import numpy as np
from PIL import Image

GIRDI = 512
ORT_ = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD_ = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
BORU = 1
UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")


def on_isle(yol):
    im = Image.open(yol).convert("RGB").resize((GIRDI, GIRDI), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    g = (g - ORT_) / STD_
    return np.ascontiguousarray(g.transpose(2, 0, 1)[None], dtype=np.float32)


def maske_oku(yol):
    im = Image.open(yol)
    a = np.array(im.convert("L") if im.mode not in ("P", "L") else im,
                 dtype=np.uint8)
    if a.shape != (GIRDI, GIRDI):
        a = np.array(Image.fromarray(a).resize((GIRDI, GIRDI), Image.NEAREST))
    return a


def oturum_kur(onnx, artifacts, tidl=True):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if not tidl:
        return ort.InferenceSession(onnx, providers=["CPUExecutionProvider"],
                                    sess_options=so)
    return ort.InferenceSession(
        onnx,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"tidl_tools_path": "", "artifacts_folder":
                           os.path.abspath(artifacts)}, {}],
        sess_options=so)


def kosu(oturum, yollar, maskeler, etiket, isinma=3):
    ad = oturum.get_inputs()[0].name
    gecikme, kesisim, birlesim, oranlar = [], 0, 0, []
    for i, y in enumerate(yollar):
        x = on_isle(y)
        t0 = time.perf_counter()
        cikti = oturum.run(None, {ad: x})[0]
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= isinma:
            gecikme.append(dt)
        tahmin = cikti[0].argmax(axis=0).astype(np.uint8)
        oranlar.append((tahmin == BORU).mean() * 100.0)
        if maskeler:
            m = maske_oku(maskeler[i])
            kesisim += int(((tahmin == BORU) & (m == BORU)).sum())
            birlesim += int(((tahmin == BORU) | (m == BORU)).sum())
    g = np.array(sorted(gecikme)) if gecikme else np.array([float("nan")])
    print(f"\n[{etiket}]  {len(yollar)} kare")
    print(f"  gecikme ort {g.mean():8.2f} ms   p50 {np.median(g):8.2f}   "
          f"p95 {g[int(len(g)*0.95)]:8.2f}   min {g[0]:8.2f}")
    print(f"  saf cikarim fps        {1000.0/g.mean():8.2f}")
    print(f"  boru pikseli ortalama  {np.mean(oranlar):8.2f} %")
    if maskeler and birlesim:
        print(f"  TOPLU IoU              {kesisim/birlesim:8.4f}   "
              f"({kesisim} / {birlesim} piksel)")
    return g.mean(), (kesisim / birlesim if birlesim else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--maskeler", default=None)
    ap.add_argument("--kare", type=int, default=0, help="0 = hepsi")
    ap.add_argument("--cpu-karsilastir", action="store_true")
    a = ap.parse_args()

    import onnxruntime as ort
    mevcut = ort.get_available_providers()
    print("saglayicilar:", mevcut)
    if "TIDLExecutionProvider" not in mevcut:
        sys.exit("HATA: TIDLExecutionProvider yok.\n"
                 "  Yanlis onnxruntime kullaniyorsun (PyPI surumu TIDL icermez).\n"
                 "  Kartta TI'nin surumu gerekli. Olcersen CPU'yu C7x sanirsin.")

    yollar = sorted(sum((glob.glob(os.path.join(a.girdi, u))
                         for u in UZANTILAR), []))
    if a.kare:
        yollar = yollar[: a.kare]
    if not yollar:
        sys.exit(f"goruntu yok: {a.girdi}")

    maskeler = None
    if a.maskeler:
        maskeler = []
        for y in yollar:
            kok = os.path.splitext(os.path.basename(y))[0]
            bulundu = None
            for u in (".png", ".PNG"):
                aday = os.path.join(a.maskeler, kok + u)
                if os.path.exists(aday):
                    bulundu = aday
                    break
            if bulundu is None:
                sys.exit(f"maske bulunamadi: {kok}")
            maskeler.append(bulundu)

    print(f"\nTIDL oturumu aciliyor ...")
    o = oturum_kur(a.onnx, a.artifacts, tidl=True)
    bagli = o.get_providers()
    print("oturum acildi. bagli saglayicilar:", bagli)
    if "TIDLExecutionProvider" not in bagli:
        sys.exit("HATA: oturum TIDL'e baglanmadi, sessizce CPU'ya dustu.\n"
                 "  artifacts klasoru yanlis ya da eksik olabilir: "
                 + os.path.abspath(a.artifacts))
    t_tidl, iou = kosu(o, yollar, maskeler, "C7x + MMA (TIDL)")

    if a.cpu_karsilastir:
        print(f"\nCPU oturumu aciliyor (yavas, sabirli ol) ...")
        oc = oturum_kur(a.onnx, a.artifacts, tidl=False)
        n = min(len(yollar), 12)
        t_cpu, iou_cpu = kosu(oc, yollar[:n],
                              maskeler[:n] if maskeler else None,
                              "CPU (4x Cortex-A53)")
        print(f"\n  HIZLANMA  {t_cpu / t_tidl:.1f}x")
        if iou is not None and iou_cpu is not None:
            print(f"  IoU farki  C7x {iou:.4f}  CPU {iou_cpu:.4f}  "
                  f"(nicemleme etkisi)")

    print("\nNot: boru pikseli ortalamasi SubPipe'ta %16 civariydi.")
    print("Cok dusukse model sahneyi taniyamiyor ya da kalibrasyon bozuk.")


if __name__ == "__main__":
    main()
