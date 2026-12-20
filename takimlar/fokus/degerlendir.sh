#!/usr/bin/env bash
# T3 Gemstone Challenge Edge AI — Çevrimdışı Değerlendirme Betiği
# olcum/calistir.py bu betiği internetsiz ortamda çalıştırır.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --model "$TAKIM_DIZINI/model/student_geoloc.onnx" \
    --indeks "$TAKIM_DIZINI/model/harita_indeksi.npz" \
    --artefakt "$TAKIM_DIZINI/model/tidl_artifacts" \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --tahminler "$CIKTI_DIZINI/tahminler.csv" \
    --yaricap-px 112.0
