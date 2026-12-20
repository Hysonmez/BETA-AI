#!/usr/bin/env python3
"""
Çatlak Radarı - ONNX modelini T3-GEM-O1 (AM67A) hızlandırıcısı için TIDL ile derler.

Ne yapar:
  1. ONNX modeline şekil çıkarımı uygular (TIDL bunu ister).
  2. TIDLCompilationProvider ile modeli derler; kalibrasyon görüntüleriyle 8 bit (ya da 16 bit) nicemler.
  3. Kaç düğümün hızlandırıcıya aktarıldığını raporlar (hepsi aktarılmalı).
  4. (İsteğe bağlı) Derlenen modeli bilgisayarda TIDL benzetimiyle test setinde çalıştırır,
     float ONNX ile karşılaştırıp nicemleme kaybını (IoU farkı) ölçer.

Nerede çalışır: Ubuntu 22.04 (WSL olabilir), Python 3.10, edgeai-tidl-tools kurulu ve ortam yüklü:
    cd ~/edgeai-tidl-tools && source ./setup_env.sh am67a
KARTTA ÇALIŞMAZ (kart kendi modelini derleyemez).

Örnek:
    python3 tidl_derle.py --model model.onnx --kalibrasyon kalibrasyon/ --cikti artifacts/ \
        --test-seti test-seti/
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("HATA: opencv yok. pip install opencv-python-headless")
import onnx
import onnxruntime as rt


def goruntu_hazirla(yol: str, h: int, w: int) -> np.ndarray:
    """Eğitimdeki ile aynı: RGB, 0-255 float, NCHW. Normalizasyon modelin içinde."""
    img = cv2.imread(yol, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"okunamadı: {yol}")
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.transpose(2, 0, 1)[None].astype(np.float32)


def resimler(klasor: str) -> list[str]:
    return sorted(p for p in glob.glob(os.path.join(klasor, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))


def sinif_haritasi(c):
    """(1,2,H,W) skor (ArgMax'sız model) ya da (1,1,H,W) sınıf haritası → (H,W) 0/1."""
    c = np.asarray(c)
    return (c[0, 1] > c[0, 0]).astype(np.uint8) if c.shape[1] == 2 else c[0, 0]


def iou_hesapla(tahminler, maskeler):
    tp = fp = fn = 0
    for t, m in zip(tahminler, maskeler):
        g = m != 255
        tp += int(((t == 1) & (m == 1) & g).sum())
        fp += int(((t == 1) & (m == 0) & g).sum())
        fn += int(((t == 0) & (m == 1) & g).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "f1": 2 * pr * rc / max(pr + rc, 1e-9), "precision": pr, "recall": rc}


def main() -> None:
    p = argparse.ArgumentParser(description="ONNX → TIDL (AM67A) derlemesi")
    p.add_argument("--model", required=True)
    p.add_argument("--kalibrasyon", required=True, help="Kalibrasyon görüntüleri klasörü (eğitim verisinden, test DEĞİL)")
    p.add_argument("--cikti", required=True, help="Artifacts klasörü (repoda: model/artifacts)")
    p.add_argument("--bit", type=int, default=8, choices=[8, 16])
    p.add_argument("--kare", type=int, default=10, help="Kalibrasyon kare sayısı (önerilen 10)")
    p.add_argument("--iterasyon", type=int, default=5, help="Bias kalibrasyon iterasyonu (yalnızca --dogruluk 1)")
    p.add_argument("--dogruluk", type=int, default=1, choices=[0, 1],
                   help="0: hızlı temel kalibrasyon, 1: bias kalibrasyonu (daha doğru, daha yavaş)")
    p.add_argument("--test-seti", default="", help="goruntuler/ + maskeler/ içeren klasör; nicemleme kaybını ölçer")
    p.add_argument("--debug", type=int, default=0)
    p.add_argument("--veri-donusum", type=int, default=3, choices=[0, 1, 2, 3],
                   help="Giriş/çıkış float↔int dönüşümünü C7x'te yap (3 = ikisi de; 0 = ARM CPU'da, yavaş)")
    a = p.parse_args()

    tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools or not Path(tidl_tools).is_dir():
        sys.exit("HATA: TIDL_TOOLS_PATH tanımlı değil. Önce: cd ~/edgeai-tidl-tools && source ./setup_env.sh am67a")
    if os.environ.get("SOC", "am67a") not in ("am67a", "j722s"):
        print(f"UYARI: SOC={os.environ.get('SOC')}; bu kart için am67a olmalı.")
    if "TIDLCompilationProvider" not in rt.get_available_providers():
        sys.exit(f"HATA: Bu onnxruntime TIDL derlemesini desteklemiyor: {rt.get_available_providers()}\n"
                 "edgeai-tidl-tools'un kurduğu onnxruntime-tidl paketini kullanın (setup.sh).")

    # 1) Şekil çıkarımı uygulanmış kopya
    cikti = Path(a.cikti).resolve()
    if cikti.exists():
        shutil.rmtree(cikti)
    cikti.mkdir(parents=True)
    model_yol = str(cikti.parent / "model_sekilli.onnx")
    onnx.shape_inference.infer_shapes_path(a.model, model_yol)
    m = onnx.load(model_yol)
    toplam_dugum = len(m.graph.node)
    giris = m.graph.input[0]
    _, _, h, w = [d.dim_value for d in giris.type.tensor_type.shape.dim]
    print(f"Model: {a.model} | giriş {giris.name} 1x3x{h}x{w} | {toplam_dugum} düğüm")
    print("İşlemler:", sorted({n.op_type for n in m.graph.node}))

    kal = resimler(a.kalibrasyon)
    if len(kal) < 2:
        sys.exit(f"HATA: {a.kalibrasyon} içinde {len(kal)} görüntü var; en az 2 gerekli.")
    kare = min(a.kare, len(kal))

    secenekler = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": str(cikti),
        "tensor_bits": a.bit,
        "accuracy_level": a.dogruluk,
        "debug_level": a.debug,
        "advanced_options:calibration_frames": kare,
        "advanced_options:calibration_iterations": a.iterasyon,
        "advanced_options:add_data_convert_ops": a.veri_donusum,
    }
    print("Not: Son kalibrasyon görüntüsünden sonra TIDL nicemlemeyi CPU'da taklit ederek yapar; "
          "bu aşama dakikalar sürebilir. Sayaç son karede beklerken çalışmaya devam ediyordur.")
    print("Derleme seçenekleri:", {k: v for k, v in secenekler.items() if k != "tidl_tools_path"})

    # 2) Derleme: kalibrasyon görüntüleri oturumdan geçirilir
    so = rt.SessionOptions()
    so.log_severity_level = 3
    t0 = time.time()
    oturum = rt.InferenceSession(model_yol, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler, {}], sess_options=so)
    for i, yol in enumerate(kal[:kare]):
        oturum.run(None, {giris.name: goruntu_hazirla(yol, h, w)})
        print(f"  kalibrasyon {i + 1}/{kare} {'(nicemleme hesaplanıyor, bekleyin...)' if i + 1 == kare - 1 else ''}", end="\r", flush=True)
    del oturum
    print(f"\nDerleme bitti: {time.time() - t0:.0f} s")

    # 3) Hızlandırıcıya aktarım raporu
    dosyalar = sorted(os.listdir(cikti))
    altgraflar = [f for f in dosyalar if f.endswith("_tidl_net.bin")]
    print("Artifacts:", dosyalar)
    izinli = cikti / "allowedNode.txt"
    if izinli.exists():
        satir = [s.strip() for s in izinli.read_text().splitlines() if s.strip()]
        # allowedNode.txt: 1. satır alt graf sayısı, 2. satır düğüm sayısı (TIDL 11)
        if len(satir) > 1 and satir[0].isdigit() and satir[1].isdigit():
            aktarilan = int(satir[1])
        else:
            aktarilan = int(satir[0]) if satir and satir[0].isdigit() else len(satir)
        print(f"\nHızlandırıcıya aktarılan düğüm: {aktarilan} / {toplam_dugum}  |  alt graf sayısı: {len(altgraflar)}")
        if aktarilan < toplam_dugum or len(altgraflar) != 1:
            print("UYARI: Bazı düğümler CPU'da çalışacak. Derleme çıktısındaki 'unsupported' satırlarına bakın.")
        else:
            print("✓ Modelin tamamı tek alt grafta hızlandırıcıda.")
    if not altgraflar:
        sys.exit("HATA: *_tidl_net.bin üretilmedi; derleme başarısız. --debug 1 ile tekrar deneyin.")

    # 4) Nicemleme kaybı: float ONNX (CPU) ile TIDL benzetimi (PC) aynı test setinde
    if a.test_seti:
        gor = resimler(os.path.join(a.test_seti, "goruntuler"))
        mas = [os.path.join(a.test_seti, "maskeler", Path(g).stem + ".png") for g in gor]
        maskeler = []
        for mp in mas:
            mm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
            maskeler.append(np.where(mm == 255, 255, (mm > 0).astype(np.uint8)))
        cpu = rt.InferenceSession(model_yol, providers=["CPUExecutionProvider"])
        tidl = rt.InferenceSession(model_yol, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                   provider_options=[{"tidl_tools_path": tidl_tools, "artifacts_folder": str(cikti)}, {}],
                                   sess_options=so)
        t_cpu, t_tidl = [], []
        for g in gor:
            x = goruntu_hazirla(g, h, w)
            t_cpu.append(sinif_haritasi(cpu.run(None, {giris.name: x})[0]))
            t_tidl.append(sinif_haritasi(tidl.run(None, {giris.name: x})[0]))
        f, q = iou_hesapla(t_cpu, maskeler), iou_hesapla(t_tidl, maskeler)
        print(f"\nTest seti ({len(gor)} görüntü, {w}x{h}):")
        print(f"  float ONNX (CPU)      : IoU {f['iou']:.4f}  F1 {f['f1']:.4f}  P {f['precision']:.3f}  R {f['recall']:.3f}")
        print(f"  TIDL {a.bit} bit (benzetim): IoU {q['iou']:.4f}  F1 {q['f1']:.4f}  P {q['precision']:.3f}  R {q['recall']:.3f}")
        fark = (f["iou"] - q["iou"]) * 100
        print(f"  Nicemleme kaybı: {fark:+.2f} IoU puanı" + ("   ← büyük; --bit 16 deneyin" if fark > 5 else ""))

    son = cikti.parent / "model.onnx"
    if Path(model_yol).resolve() != son.resolve():
        shutil.copy2(model_yol, son)
    print(f"\nKarta/repoya gidecekler (derlenen modelle birebir aynı dosyalar):")
    print(f"  {son}  →  takimlar/altai/model/model.onnx")
    print(f"  {cikti}/  →  takimlar/altai/model/artifacts/")


if __name__ == "__main__":
    main()
