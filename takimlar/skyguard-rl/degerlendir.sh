#!/usr/bin/env bash
# SkyGuard-RL değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internet
# bağlantısı olmadan ve root olarak çalıştırır (/opt/t3-edgeai-env yüklü).
#
# Model: model/skyguard_yolov8n_kesik.onnx + model/artifacts/ (AM67A için derlenmiş TIDL dosyaları)
# Metrik: test-seti/ üzerinde mAP@0.5 (İHA ve kuş sınıflarının ortalaması)
# Derlenmiş TIDL dosyaları yoksa ya da TIDLExecutionProvider bulunamazsa CPU ile çalışır ve
# bunu sonuc.json'daki "tidl_kullanildi" alanına yazar.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-cikti}"
mkdir -p "$CIKTI_DIZINI"

python3 src/skyguard/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model model \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --tahmin-kaydet
