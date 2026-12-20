#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). Betik internet bağlantısı olmadan çalışır; modeller ve TIDL
# derleme çıktıları repoda (model/direk, model/izolator) hazırdır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Çıktı: $CIKTI_DIZINI/sonuc.json (mAP@0.5, FPS, gecikme) ve $CIKTI_DIZINI/tahminler.json
set -euo pipefail

python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model-dizini model \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --tahminler "$CIKTI_DIZINI/tahminler.json"
