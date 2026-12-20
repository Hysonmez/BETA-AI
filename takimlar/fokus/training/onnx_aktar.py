#!/usr/bin/env python3
"""Öğrenci konumlandırma ağını TIDL-dostu statik ONNX biçimine aktarır ve denetler.

Örnek kullanım:
    python training/onnx_aktar.py --cikti model/student_geoloc.onnx
    python training/onnx_aktar.py --kontrol-noktasi model/damitilmis_en_iyi.pt --cikti model/student_geoloc.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

# training/ altından import edebilmek için
BU_DIZIN = Path(__file__).resolve().parent
if str(BU_DIZIN) not in sys.path:
    sys.path.insert(0, str(BU_DIZIN))

from mimari import model_olustur

# TI AM67A Edge AI SDK 11.0 (TIDL) tarafından tek alt-grafta doğrudan hızlandırılan operatörler
TIDL_TEK_ALTGRAF_OPERATORLERI = {
    "Conv",
    "BatchNormalization",
    "Relu",
    "Clip",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "Add",
    "Flatten",
    "Reshape",
    "Gemm",
    "MatMul",
    "Pad",
    "Constant",
    "Identity",
}


def onnx_denetle(onnx_yolu: Path) -> dict:
    """ONNX grafiğini doğrular ve TIDL operatör uyumluluğunu raporlar."""
    model = onnx.load(str(onnx_yolu))
    onnx.checker.check_model(model)

    op_sayaci = Counter(dugum.op_type for dugum in model.graph.node)
    desteklenmeyen = sorted(op for op in op_sayaci if op not in TIDL_TEK_ALTGRAF_OPERATORLERI)

    giris = model.graph.input[0]
    cikis = model.graph.output[0]
    giris_sekli = [d.dim_value for d in giris.type.tensor_type.shape.dim]
    cikis_sekli = [d.dim_value for d in cikis.type.tensor_type.shape.dim]

    return {
        "dosya": str(onnx_yolu),
        "boyut_mb": round(onnx_yolu.stat().st_size / (1024 * 1024), 2),
        "opset": model.opset_import[0].version,
        "giris_adi": giris.name,
        "giris_sekli": giris_sekli,
        "cikis_adi": cikis.name,
        "cikis_sekli": cikis_sekli,
        "toplam_dugum": len(model.graph.node),
        "operator_dagilimi": dict(sorted(op_sayaci.items())),
        "desteklenmeyen_operatorler": desteklenmeyen,
        "tek_altgraf_uyumlu": len(desteklenmeyen) == 0,
    }


def aktar(
    cikti_yolu: Path,
    omurga: str = "resnet18",
    vektor_boyutu: int = 256,
    kontrol_noktasi: str | None = None,
    on_egitimli: bool = True,
    opset: int = 13,
) -> dict:
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    model = model_olustur(
        omurga=omurga,
        vektor_boyutu=vektor_boyutu,
        on_egitimli=on_egitimli,
        kontrol_noktasi=kontrol_noktasi,
    )
    model.eval()

    # Statik batch=1 giriş: TIDL derlemesi sabit şekillerle en kararlı sonucu verir.
    ornek_giris = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    export_kwargs = dict(
        f=str(cikti_yolu),
        input_names=["girdi"],
        output_names=["vektor"],
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.5+ sürümlerinde eski TorchScript aktarıcısı (dynamo=False)
    # Conv+BN katlamasını TIDL için daha temiz üretir.
    try:
        torch.onnx.export(model, (ornek_giris,), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (ornek_giris,), **export_kwargs)

    # TIDL ayrıştırıcısı ara tensör boyutlarını (value_info) beklediği için şekil çıkarımı uygula
    onnx_modeli = onnx.shape_inference.infer_shapes(onnx.load(str(cikti_yolu)))
    onnx.save(onnx_modeli, str(cikti_yolu))

    # PyTorch vs ONNX Runtime sayısal doğrulama
    with torch.no_grad():
        pt_cikti = model(ornek_giris).numpy()

    oturum = ort.InferenceSession(str(cikti_yolu), providers=["CPUExecutionProvider"])
    ort_cikti = oturum.run(None, {"girdi": ornek_giris.numpy()})[0]
    maks_fark = float(np.max(np.abs(pt_cikti - ort_cikti)))
    if maks_fark > 1e-3:
        raise RuntimeError(f"PyTorch ve ONNX çıktıları uyuşmuyor! maks_fark={maks_fark:.6f}")

    rapor = onnx_denetle(cikti_yolu)
    rapor["pytorch_onnx_maks_fark"] = round(maks_fark, 7)
    rapor["omurga"] = omurga
    rapor["kontrol_noktasi"] = kontrol_noktasi or ("imagenet_pretrained" if on_egitimli else "rastgele")
    return rapor


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Öğrenci ağı TIDL-dostu ONNX biçimine aktarır.")
    ayristirici.add_argument("--omurga", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    ayristirici.add_argument("--vektor-boyutu", type=int, default=256)
    ayristirici.add_argument("--kontrol-noktasi", default=None, help="Eğitilmiş .pt ağırlık dosyası")
    ayristirici.add_argument("--on-egitimli-yok", action="store_true", help="ImageNet ağırlıklarını indirme")
    ayristirici.add_argument("--opset", type=int, default=13)
    ayristirici.add_argument("--cikti", type=Path, default=Path("model/student_geoloc.onnx"))
    ayristirici.add_argument("--rapor", type=Path, default=None, help="Opsiyonel JSON rapor yolu")
    ayarlar = ayristirici.parse_args()

    rapor = aktar(
        cikti_yolu=ayarlar.cikti,
        omurga=ayarlar.omurga,
        vektor_boyutu=ayarlar.vektor_boyutu,
        kontrol_noktasi=ayarlar.kontrol_noktasi,
        on_egitimli=not ayarlar.on_egitimli_yok,
        opset=ayarlar.opset,
    )
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    if ayarlar.rapor:
        ayarlar.rapor.parent.mkdir(parents=True, exist_ok=True)
        ayarlar.rapor.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not rapor["tek_altgraf_uyumlu"]:
        print(f"UYARI: TIDL tek alt-graf dışı operatörler: {rapor['desteklenmeyen_operatorler']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
