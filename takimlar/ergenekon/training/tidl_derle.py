#!/usr/bin/env python3
"""Kesik ONNX modelini T3 Gemstone O1 (TI AM67A, C7x/MMA) hızlandırıcısı için TIDL ile derler.

Bilgisayarda (x86_64, Python 3.10) TI edgeai-tidl-tools 11_00_06_00 ortamında çalışır:
  export SOC=am67a
  export TIDL_TOOLS_PATH=<edgeai-tidl-tools>/tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
  python training/tidl_derle.py --onnx model/arac_tipi_yolo26m_640.onnx \
      --kalibrasyon kalibrasyon_goruntuleri/ --cikti model/artifacts

Kartın C7x yazılımı 11_00_00_00 olduğu için derleme bu sürüme göre yapılır
(advanced_options:c7x_firmware_version). Kalibrasyon görüntüleri eğitim verisinden seçilmelidir;
test-seti/ görüntüleri kalibrasyonda kullanılmaz.
"""
import argparse
import glob
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from arac_tipi import on_isle  # noqa: E402  (kartla aynı ön işleme)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--kalibrasyon", required=True, help="Kalibrasyon görüntüleri klasörü (.jpg/.png)")
    ap.add_argument("--cikti", required=True, help="Yazılacak artifacts klasörü")
    ap.add_argument("--kare", type=int, default=50, help="Kalibrasyon kare sayısı")
    ap.add_argument("--iterasyon", type=int, default=5, help="Kalibrasyon iterasyonu")
    ap.add_argument("--bit", type=int, default=8, choices=(8, 16), help="Nicemleme bit sayısı")
    ap.add_argument("--cikis-16bit", action="store_true",
                    help="Baş çıktılarını 16 bit tut (kutu/sınıf hassasiyeti için)")
    ap.add_argument("--katman-16bit", default="",
                    help="16 bit tutulacak katmanların ONNX düğüm adı önekleri (virgülle), ör. /model.0/")
    ap.add_argument("--hata-ayikla", type=int, default=0,
                    help="TIDL debug_level (1 ve üstü derlemeyi çok yavaşlatır: her karede katman izi yazar)")
    ap.add_argument("--dogruluk", type=int, default=1, choices=(0, 1, 2, 9),
                    help="accuracy_level: 0 temel, 1 gelişmiş sapma kalibrasyonu, 2 min/max, "
                         "9 histogram tabanlı aktivasyon kırpma + ağırlık kırpma + sapma kalibrasyonu")
    ap.add_argument("--olcek-tipi", type=int, default=4, choices=(0, 1, 4),
                    help="quantization_scale_type: 0 simetrik, 1 2'nin kuvveti, 4 asimetrik kanal bazlı (önerilen)")
    ap.add_argument("--karma", type=float, default=0,
                    help="mixed_precision_factor (ör. 1.2): kabul edilen gecikme artışıyla otomatik 16 bit katman seçimi")
    ap.add_argument("--reddet-tip", default="", help="CPU'da bırakılacak ONNX katman türleri (virgülle)")
    ap.add_argument("--reddet-ad", default="", help="CPU'da bırakılacak düğüm çıktı adları (virgülle)")
    a = ap.parse_args()

    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools:
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil")
    goruntuler = sorted(p for p in glob.glob(os.path.join(a.kalibrasyon, "*"))
                        if p.lower().endswith((".jpg", ".jpeg", ".png")))[: a.kare]
    if not goruntuler:
        raise SystemExit("Kalibrasyon görüntüsü bulunamadı")

    # TIDL derleyicisi şekil bilgisini ister
    onnx.shape_inference.infer_shapes_path(a.onnx, a.onnx)
    model = onnx.load(a.onnx, load_external_data=False)
    cikis_adlari = [o.name for o in model.graph.output]
    on16 = list(cikis_adlari) if a.cikis_16bit else []
    onekler = [s.strip() for s in a.katman_16bit.split(",") if s.strip()]
    for n in model.graph.node:
        if any(n.name.startswith(o) for o in onekler):
            on16 += [c for c in n.output if c not in on16]
    if onekler and len(on16) == len(cikis_adlari if a.cikis_16bit else []):
        raise SystemExit(f"--katman-16bit önekleriyle eşleşen düğüm yok: {onekler}")

    cikti = Path(a.cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    cikti.mkdir(parents=True)

    secenekler = {
        "tidl_tools_path": tools,
        "artifacts_folder": str(cikti.resolve()),
        "tensor_bits": a.bit,
        "accuracy_level": a.dogruluk,
        "advanced_options:quantization_scale_type": a.olcek_tipi,
        "debug_level": a.hata_ayikla,
        "max_num_subgraphs": 16,
        "advanced_options:calibration_frames": len(goruntuler),
        "advanced_options:calibration_iterations": a.iterasyon,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }
    if a.karma:
        secenekler["advanced_options:mixed_precision_factor"] = a.karma
    if a.reddet_tip:
        secenekler["deny_list:layer_type"] = a.reddet_tip
    if a.reddet_ad:
        secenekler["deny_list:layer_name"] = a.reddet_ad
    if a.dogruluk == 9:
        secenekler.update({"advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
                           "advanced_options:bias_calibration": 1})
    if on16:
        secenekler["advanced_options:output_feature_16bit_names_list"] = ",".join(on16)
        print(f"16 bit katman çıktıları ({len(on16)}): {', '.join(on16)}")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    print(f"derleniyor: {a.onnx} | {len(goruntuler)} kare, {a.iterasyon} iterasyon, {a.bit} bit, accuracy_level={a.dogruluk}, scale_type={a.olcek_tipi}, karma={a.karma}")
    t0 = time.time()
    oturum = ort.InferenceSession(a.onnx, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenekler, {}], sess_options=so)
    giris = oturum.get_inputs()[0].name
    for i, yol in enumerate(goruntuler):
        x, _, _ = on_isle(cv2.imread(yol))
        oturum.run(None, {giris: x})
        print(f"  kalibrasyon {i + 1}/{len(goruntuler)}", flush=True)
    del oturum  # artifacts oturum kapanırken yazılır
    print(f"bitti: {time.time() - t0:.0f} sn -> {cikti}")
    for p in sorted(cikti.iterdir()):
        print(f"  {p.name}  {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
