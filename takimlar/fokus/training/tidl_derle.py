#!/usr/bin/env python3
"""T3-GEM-O1 (TI AM67A, Edge AI SDK 11.0) için TIDL derleme ve katman denetim betiği.

Kullanım (T3-GEM-O1 üzerinde root ve /opt/t3-edgeai-env yüklüyken):
    sudo bash -c "source /opt/t3-edgeai-env && python3 training/tidl_derle.py \
        --onnx model/student_geoloc.onnx \
        --kalibrasyon-dizini model/kalibrasyon \
        --artefakt-dizini model/tidl_artifacts \
        --tensor-bits 16"

Not: Kalibrasyon görüntüleri yalnızca eğitim/harita bölgesinden seçilir; test-seti/
kesinlikle kalibrasyonda kullanılmaz (sıfır veri sızıntısı).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# src/ altındaki ortak ön işlemeyi kullan
KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.on_isleme import goruntu_hazirla


def kalibrasyon_goruntulerini_yukle(dizin: Path, en_fazla: int = 32) -> list[np.ndarray]:
    uzantilar = {".jpg", ".jpeg", ".png", ".bmp"}
    dosyalar = sorted(p for p in dizin.iterdir() if p.is_file() and p.suffix.lower() in uzantilar)[:en_fazla]
    if not dosyalar:
        raise FileNotFoundError(f"Kalibrasyon dizininde görüntü bulunamadı: {dizin}")
    tensörler = []
    for yol in dosyalar:
        bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        tensörler.append(goruntu_hazirla(bgr))
    return tensörler


def tidl_artefakt_ozetle(artefakt_dizini: Path) -> dict:
    """Derlenen TIDL artefakt klasöründen alt-graf ve katman dağılımı özetini çıkarır."""
    dosyalar = sorted(p.name for p in artefakt_dizini.rglob("*") if p.is_file())
    altgraf_dosyalari = [ad for ad in dosyalar if ad.endswith("_tidl_net.bin")]
    izinli_dugum_dosyasi = artefakt_dizini / "allowedNode.txt"

    izinli_dugum_sayisi = None
    if izinli_dugum_dosyasi.is_file():
        satirlar = [s.strip() for s in izinli_dugum_dosyasi.read_text(encoding="utf-8", errors="ignore").splitlines() if s.strip()]
        # allowedNode.txt ilk satır genellikle toplam düğüm sayısını içerir
        izinli_dugum_sayisi = max(0, len(satirlar) - 1)

    return {
        "artefakt_dizini": str(artefakt_dizini),
        "dosya_sayisi": len(dosyalar),
        "tidl_altgraf_sayisi": len(altgraf_dosyalari),
        "tidl_altgraf_dosyalari": altgraf_dosyalari,
        "izinli_dugum_sayisi": izinli_dugum_sayisi,
    }


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="ONNX modelini TI AM67A TIDL için derler.")
    ayristirici.add_argument("--onnx", type=Path, required=True)
    ayristirici.add_argument("--kalibrasyon-dizini", type=Path, required=True)
    ayristirici.add_argument("--artefakt-dizini", type=Path, default=Path("model/tidl_artifacts"))
    ayristirici.add_argument("--tensor-bits", type=int, default=16, choices=[8, 16])
    ayristirici.add_argument("--accuracy-level", type=int, default=1, choices=[0, 1])
    ayristirici.add_argument("--kalibrasyon-kare", type=int, default=24)
    ayristirici.add_argument("--debug-level", type=int, default=1)
    ayristirici.add_argument("--rapor", type=Path, default=Path("model/tidl_derleme_raporu.json"))
    ayarlar = ayristirici.parse_args()

    saglayicilar = ort.get_available_providers()
    if "TIDLCompilationProvider" not in saglayicilar:
        print(
            f"HATA: TIDLCompilationProvider bulunamadı. Mevcut sağlayıcılar: {saglayicilar}\n"
            "Bu betiği T3-GEM-O1 üzerinde root yetkisiyle ve `source /opt/t3-edgeai-env` sonrası çalıştırın.",
            file=sys.stderr,
        )
        return 2

    if ayarlar.artefakt_dizini.exists():
        shutil.rmtree(ayarlar.artefakt_dizini)
    ayarlar.artefakt_dizini.mkdir(parents=True, exist_ok=True)

    kalibrasyon_verisi = kalibrasyon_goruntulerini_yukle(
        ayarlar.kalibrasyon_dizini, en_fazla=ayarlar.kalibrasyon_kare
    )
    kare_sayisi = len(kalibrasyon_verisi)

    derleme_secenekleri = {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": str(ayarlar.artefakt_dizini.resolve()),
        "tensor_bits": ayarlar.tensor_bits,
        "accuracy_level": ayarlar.accuracy_level,
        "debug_level": ayarlar.debug_level,
        "advanced_options:calibration_frames": kare_sayisi,
        "advanced_options:calibration_iterations": kare_sayisi,
        "advanced_options:quantization_scale_type": 4,
    }

    t0 = time.perf_counter()
    oturum_secenekleri = ort.SessionOptions()
    oturum = ort.InferenceSession(
        str(ayarlar.onnx.resolve()),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[derleme_secenekleri, {}],
        sess_options=oturum_secenekleri,
    )
    girdi_adi = oturum.get_inputs()[0].name
    for tensor in kalibrasyon_verisi:
        oturum.run(None, {girdi_adi: tensor})
    sure_sn = round(time.perf_counter() - t0, 2)

    rapor = {
        "onnx": str(ayarlar.onnx),
        "tensor_bits": ayarlar.tensor_bits,
        "accuracy_level": ayarlar.accuracy_level,
        "kalibrasyon_kare": kare_sayisi,
        "derleme_suresi_sn": sure_sn,
        "ozet": tidl_artefakt_ozetle(ayarlar.artefakt_dizini),
    }
    ayarlar.rapor.parent.mkdir(parents=True, exist_ok=True)
    ayarlar.rapor.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
