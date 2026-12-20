#!/usr/bin/env bash
# DecoyGuard-Edge (Kök-Mergen) — Offline Jüri Değerlendirme Betiği
# olcum/calistir.py tarafından internetsiz ortamda çalıştırılır.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(pwd)}"
TEST_SETI="${TEST_SETI:-${TAKIM_DIZINI}/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-${TAKIM_DIZINI}/cikti}"

mkdir -p "${CIKTI_DIZINI}"

python3 "${TAKIM_DIZINI}/src/evaluate.py" \
    --model "${TAKIM_DIZINI}/model/decoy_classifier.onnx" \
    --test-seti "${TEST_SETI}" \
    --sonuc "${CIKTI_DIZINI}/sonuc.json"
