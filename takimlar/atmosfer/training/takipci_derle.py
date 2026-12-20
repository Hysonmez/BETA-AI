"""VitTrack (vittrack.onnx) -> AM67A TIDL derlemesi (edgeai-tidl-tools 11_00_06_00, x86 Ubuntu 22.04).

Takipçi her karede çalıştığı için hızlandırıcıya taşınırsa A53'teki en büyük yük kalkar. Ağın iki
girişi var (şablon 128x128, arama 256x256); kalibrasyon girdileri takipçinin kendi ön işlemesiyle,
eğitim videolarından alınan şablon/arama kırpımlarıyla hazırlanır. Dönüştürücü katmanları (LayerNorm,
Softmax, GELU) 8 bit'e duyarlı olduğundan varsayılan 16 bit'tir. TIDL'in desteklemediği düğümler
onnxruntime tarafından otomatik olarak işlemciye bırakılır; çıktıda kaç düğümün hızlandırıcıya
düştüğü yazılır.

Kullanım (TIDL_TOOLS_PATH tanımlı olmalı):
  python3 takipci_derle.py --onnx ../model/takipci/vittrack.onnx --videolar <video klasoru> --cikis ../model/takipci
"""
import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as rt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from takipci import ARAMA, SABLON, _blob, _kirp  # noqa: E402


def kalibrasyon(videolar, adet):
    """Eğitim videolarından (UAV-Anti-UAV Train): hedefin göründüğü rastgele bir karede doğru kutu
    çevresinden şablon, birkaç kare sonrasından arama kırpımı (takipteki gibi)."""
    dosyalar = sorted(Path(videolar).rglob("*.mp4"))
    random.Random(0).shuffle(dosyalar)
    girdiler = []
    for yol in dosyalar:
        gt_yol = yol.parent / "groundtruth_rect.txt"
        if not gt_yol.exists():
            continue
        gt = []
        for satir in open(gt_yol):
            p = [q for q in satir.replace("	", ",").replace(" ", ",").strip().split(",") if q]
            gt.append([float(q) for q in p[:4]] if len(p) >= 4 else [0.0] * 4)
        gor = [j for j, k in enumerate(gt[:-5]) if k[2] >= 4 and k[3] >= 4]
        if not gor:
            continue
        j = random.Random(str(yol)).choice(gor)
        kap = cv2.VideoCapture(str(yol))
        kap.set(cv2.CAP_PROP_POS_FRAMES, j)
        ok1, kare1 = kap.read()
        for _ in range(4):
            ok2, kare2 = kap.read()
        kap.release()
        if not (ok1 and ok2):
            continue
        kutu = [int(round(v)) for v in gt[j]]
        sablon = _blob(_kirp(kare1, kutu, 2)[0], SABLON)
        arama = _blob(_kirp(kare2, kutu, 4)[0], ARAMA)
        girdiler.append({"template": sablon, "search": arama})
        if len(girdiler) >= adet:
            break
    return girdiler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--videolar", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--adet", type=int, default=24)
    ap.add_argument("--bit", type=int, default=16, choices=[8, 16])
    a = ap.parse_args()

    cikis = Path(a.cikis)
    artifacts = cikis / "artifacts"
    if artifacts.exists():
        shutil.rmtree(artifacts)
    artifacts.mkdir(parents=True)
    if Path(a.onnx).resolve() != (cikis / "vittrack.onnx").resolve():
        shutil.copy(a.onnx, cikis / "vittrack.onnx")
    girdiler = kalibrasyon(a.videolar, a.adet)
    print("kalibrasyon girdisi:", len(girdiler))
    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "tensor_bits": a.bit,
        "debug_level": 1,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(girdiler),
        "advanced_options:calibration_iterations": 12,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = rt.InferenceSession(str(cikis / "vittrack.onnx"), sess_options=so,
                                 providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler, {}])
    for g in girdiler:
        oturum.run(None, g)
    oturum = None
    shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    print("derleme bitti:", sorted(p.name for p in artifacts.iterdir()))
    allowed, meta = artifacts / "allowedNode.txt", artifacts / "onnxrtMetaData.txt"
    if allowed.exists() and meta.exists():
        sayilar = [int(x) for x in allowed.read_text().split()]
        alt, i, tidl = sayilar[0], 1, 0
        for _ in range(alt):
            tidl += sayilar[i]
            i += sayilar[i] + 1
        toplam = int(meta.read_text().split("numGraphNodes=")[1].split()[0])
        print(f"hızlandırıcıda: {tidl}/{toplam} düğüm, {alt} alt çizge")


if __name__ == "__main__":
    main()
