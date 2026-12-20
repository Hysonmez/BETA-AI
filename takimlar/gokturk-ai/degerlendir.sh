#!/usr/bin/env bash
# GEM-SWARM değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz çalıştırır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Üç modeli de T3-GEM-O1'in işlemcisinde (onnxruntime, CPUExecutionProvider) test-seti/ ile çalıştırır:
#   optik kanal sağlığı (ana metrik: optik_macro_f1), RF bağlantı sağlığı, YOLOv8n İHA tespiti.
# Çıktılar: $CIKTI_DIZINI/sonuc.json, optik_tahminler.csv, iha_tespitler.csv
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --test-seti "$TEST_SETI" \
    --model-dizini "$TAKIM_DIZINI/model" \
    --cikti "$CIKTI_DIZINI"
