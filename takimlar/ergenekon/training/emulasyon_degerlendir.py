#!/usr/bin/env python3
"""Derlenmiş TIDL modelinin doğruluğunu bilgisayarda (TI PC emülasyonu) test seti üzerinde ölçer.

Emülasyon görüntü başına ~50 sn sürer ve tek çekirdek kullanır; bu betik test setini --is sayıda
sürece bölüp paralel çalıştırır, sonuçları birleştirip src/degerlendir.py ile aynı mAP hesabını yapar.
Kart erişimi olmadan nicemleme ayarlarını karşılaştırmak ve kayan noktalı modelle farkı görmek içindir;
hız ölçmez (hız yalnızca kartta ölçülür).

  export SOC=am67a TIDL_TOOLS_PATH=<edgeai-tidl-tools>/tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
  python training/emulasyon_degerlendir.py --test-seti test-seti --model derleme/model.onnx \
      --artifacts derleme/artifacts --cikti derleme/emulasyon --is 12
  python training/emulasyon_degerlendir.py ... --cpu        # kayan noktalı (float32) referans
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
from arac_tipi import AracTipiModeli, SINIFLAR, coz, geri_olcekle, nms, on_isle  # noqa: E402
from degerlendir import GORUNTU_UZANTILARI, etiket_oku, goruntu_oku  # noqa: E402
from metrik import TespitMetrigi  # noqa: E402


def goruntu_listesi(test):
    return sorted(p for p in (Path(test) / "goruntuler").iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)


def isci(a, parca, toplam):
    model = AracTipiModeli(a.model, artifacts=None if a.cpu else a.artifacts, yalniz_cpu=a.cpu)
    if not a.cpu and model.hizlandirici == "CPU":
        raise SystemExit("TIDL sağlayıcısı yüklenemedi (TIDL_TOOLS_PATH / LD_LIBRARY_PATH?)")
    sonuc = {}
    liste = goruntu_listesi(a.test_seti)[parca::toplam]
    t0 = time.time()
    for i, yol in enumerate(liste):
        img = goruntu_oku(yol)
        x, oran, dolgu = on_isle(img)
        tahmin = coz(model.ham(x))
        sonuc[yol.stem] = geri_olcekle(nms(tahmin, guven=0.001, iou=0.7, coklu_etiket=True), oran, dolgu, img.shape)
        print(f"[{parca}] {i + 1}/{len(liste)} {time.time() - t0:.0f} sn", flush=True)
    np.savez(Path(a.cikti) / f"parca_{parca:02d}.npz", **sonuc)


def birlestir(a):
    test = Path(a.test_seti)
    tahminler = {}
    for f in sorted(Path(a.cikti).glob("parca_*.npz")):
        with np.load(f) as z:
            tahminler.update({k: z[k] for k in z.files})
    metrik = TespitMetrigi(SINIFLAR)
    eksik = 0
    for yol in goruntu_listesi(test):
        if yol.stem not in tahminler:
            eksik += 1
            continue
        img = goruntu_oku(yol)
        gercek = etiket_oku(test / "etiketler" / (yol.stem + ".txt"), img.shape[1], img.shape[0])
        metrik.ekle(tahminler[yol.stem].reshape(-1, 6), gercek)
    if eksik:
        raise SystemExit(f"{eksik} görüntünün tahmini eksik; bazı süreçler başarısız olmuş olabilir")
    ozet = metrik.ozet()
    rapor = {
        "model": Path(a.model).name,
        "artifacts": None if a.cpu else str(a.artifacts),
        "calisma": "CPU float32" if a.cpu else "TIDL PC emülasyonu",
        "ornek_sayisi": len(tahminler),
        "mAP@0.5": round(ozet["mAP50"], 4),
        "mAP@0.5:0.95": round(ozet["mAP50_95"], 4),
        "kesinlik": round(ozet["kesinlik"], 4),
        "duyarlilik": round(ozet["duyarlilik"], 4),
        **{f"AP50_{k}": round(v, 4) for k, v in ozet["sinif_ap50"].items()},
    }
    (Path(a.cikti) / "ozet.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--is", dest="is_sayisi", type=int, default=8, help="Paralel süreç sayısı")
    ap.add_argument("--cpu", action="store_true", help="Kayan noktalı referans (onnxruntime CPU)")
    ap.add_argument("--parca", default=None, help=argparse.SUPPRESS)  # iç kullanım: i/K
    a = ap.parse_args()
    Path(a.cikti).mkdir(parents=True, exist_ok=True)

    if a.parca:
        i, k = map(int, a.parca.split("/"))
        isci(a, i, k)
        return
    if not a.cpu and not a.artifacts:
        raise SystemExit("--artifacts gerekli (ya da --cpu)")
    for f in Path(a.cikti).glob("parca_*.npz"):
        f.unlink()
    k = 1 if a.cpu else a.is_sayisi
    temel = [sys.executable, "-I", __file__, "--test-seti", a.test_seti, "--model", a.model, "--cikti", a.cikti]
    temel += ["--cpu"] if a.cpu else ["--artifacts", a.artifacts]
    t0 = time.time()
    surecler = [subprocess.Popen(temel + ["--parca", f"{i}/{k}"],
                                 stdout=open(Path(a.cikti) / f"gunluk_{i:02d}.txt", "w"), stderr=subprocess.STDOUT)
                for i in range(k)]
    kodlar = [s.wait() for s in surecler]
    print(f"{k} süreç bitti ({time.time() - t0:.0f} sn), çıkış kodları: {kodlar}")
    birlestir(a)


if __name__ == "__main__":
    main()
