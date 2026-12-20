"""Projenin her yerinde kullanılan sabitler."""

from __future__ import annotations

from pathlib import Path

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
MODEL_DIZINI = TAKIM_DIZINI / "model"
MODEL_YOLU = MODEL_DIZINI / "fastdepth_gallipoli_ft.onnx"
ARTIFACT_DIZINI = MODEL_DIZINI / "tidl_artifacts"  # TIDL 16 bit derlemesi (edgeai-tidl-tools 11_00_06_00)

# Metriğe katılan gerçek derinlik aralığı (metre)
EN_AZ_DERINLIK = 0.15
EN_FAZLA_DERINLIK = 6.0
