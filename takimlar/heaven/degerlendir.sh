#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). İnternet bağlantısı olmadan çalışır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Model, TEST_SETI'ndeki her görüntü için güç kaybını (yüzde) tahmin eder ve
# CIKTI_DIZINI/sonuc.json dosyasına MAE, FPS ve gecikmeyi yazar.
set -euo pipefail

python3 src/degerlendir.py \
  --test-seti "${TEST_SETI:-test-seti}" \
  --model model \
  --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json"
