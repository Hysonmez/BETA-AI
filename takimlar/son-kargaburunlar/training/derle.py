"""ONNX modelini T3 Gemstone O1 (AM67A) hızlandırıcısı için TIDL ile derler.

Ortam: x86 Ubuntu 22.04 (WSL2), edgeai-tidl-tools 11_00_06_00, SOC=am67a.
Önce: source ~/tidl-ortam.sh

  python derle.py --onnx calismalar/sifirdan/saat.onnx --cikti ../model/sifirdan
  python derle.py --onnx ... --cikti ... --gercek /yol/gercek-dogrulama   # kalibrasyona gerçek kareler ekler

Çıktı klasörüne saat.onnx ve artifacts/ yazılır; kartta TIDLExecutionProvider bu
artifacts/ klasörüyle çalışır. Derlemeden sonra aynı doğrulama kümesi bilgisayarda
hem CPU'da (float) hem de TIDL benzetiminde (8-bit) çalıştırılıp hata karşılaştırılır.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ortak import BOYUT, dairesel_hata, etiketli_kume, vektorden_dakika
from sentetik_saat import SaatUretici


def secenekler(artifacts: Path, kalibrasyon_kare: int, bit: int) -> dict:
    return {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": bit,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "deny_list": "",
        "accuracy_level": 1,
        "advanced_options:calibration_frames": kalibrasyon_kare,
        "advanced_options:calibration_iterations": 5,
        "advanced_options:add_data_convert_ops": 3,
        # Kartta yüklü C7x firmware sürümü (forum yanıtı, community.t3gemstone.org/t/984)
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }


def girdi(img_rgb: np.ndarray) -> np.ndarray:
    return img_rgb.transpose(2, 0, 1)[None].astype(np.float32)


def kume_hatasi(oturum, ornekler) -> dict:
    ad = oturum.get_inputs()[0].name
    v = np.concatenate([oturum.run(None, {ad: girdi(img)})[0] for img, _ in ornekler])
    hata = dairesel_hata(vektorden_dakika(v), np.array([t for _, t in ornekler]))
    return {"ort_hata_dk": round(float(hata.mean()), 2), "medyan_hata_dk": round(float(np.median(hata)), 2),
            "5dk_ici": round(float((hata <= 5).mean()), 3), "adet": len(ornekler)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--kalibrasyon", type=int, default=64, help="kalibrasyon karesi sayısı")
    ap.add_argument("--bit", type=int, default=8, choices=[8, 16])
    ap.add_argument("--gercek", type=Path, default=None)
    ap.add_argument("--dogrulama", type=int, default=300)
    ap.add_argument("--sadece-derle", action="store_true", help=argparse.SUPPRESS)  # alt süreç için
    a = ap.parse_args()

    a.cikti.mkdir(parents=True, exist_ok=True)
    model = a.cikti / "saat.onnx"
    artifacts = a.cikti / "artifacts"
    uretici = SaatUretici(BOYUT)
    gercek = etiketli_kume(a.gercek) if a.gercek else []
    so = ort.SessionOptions()
    so.log_severity_level = 3

    if a.sadece_derle:
        kalib = [uretici.ornek(np.random.default_rng([777, i])) for i in range(a.kalibrasyon)]
        if gercek:  # gerçek karelerin bir kısmı kalibrasyona da girer (dağılımı temsil etsin diye)
            kalib = kalib[: a.kalibrasyon // 2] + gercek[: a.kalibrasyon // 2]
        print(f"derleniyor: {model} ({len(kalib)} kalibrasyon karesi, {a.bit}-bit)", flush=True)
        derleyici = ort.InferenceSession(str(model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                         provider_options=[secenekler(artifacts, len(kalib), a.bit), {}],
                                         sess_options=so)
        ad = derleyici.get_inputs()[0].name
        for img, _ in kalib:
            derleyici.run(None, {ad: girdi(img)})
        # TIDL derleyicisi oturum kapanırken çökebiliyor; çıktılar yazıldıktan sonra temizlemeden çık
        sys.stdout.flush()
        os._exit(0)

    if a.onnx.resolve() != model.resolve():
        shutil.copy(a.onnx, model)
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir()
    alt = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--sadece-derle"])
    if not (artifacts / "subgraph_0_tidl_net.bin").exists():
        sys.exit(f"derleme başarısız (çıkış kodu {alt.returncode}); artifacts/ boş")
    print("artifacts:", sorted(p.name for p in artifacts.iterdir()))

    # Hangi katmanlar hızlandırıcıda? allowedNode.txt hızlandırıcıya verilen düğümleri listeler
    izinli = artifacts / "allowedNode.txt"
    if izinli.exists():
        satirlar = izinli.read_text().split()  # ilk satır: alt grafik sayısı, sonra her biri için düğüm sayısı + indisler
        import onnx
        toplam = len(onnx.load(str(model)).graph.node)
        hizlandirici = len(satirlar) - 2 if len(satirlar) >= 2 else 0
        print(f"hızlandırıcıya verilen düğüm: {hizlandirici} / ONNX toplam düğüm: {toplam} "
              f"(alt grafik sayısı: {satirlar[0] if satirlar else '?'})")

    dogrulama = [uretici.ornek(np.random.default_rng([4242, i])) for i in range(a.dogrulama)]
    cpu = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"], sess_options=so)
    tidl = ort.InferenceSession(str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": str(artifacts),
                                                   "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"]}, {}],
                                sess_options=so)
    rapor = {"sentetik": {"cpu_float": kume_hatasi(cpu, dogrulama), "tidl_benzetim": kume_hatasi(tidl, dogrulama)}}
    if gercek:
        rapor["gercek"] = {"cpu_float": kume_hatasi(cpu, gercek), "tidl_benzetim": kume_hatasi(tidl, gercek)}
    print(json.dumps(rapor, ensure_ascii=False, indent=1))
    (a.cikti / "derleme_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
