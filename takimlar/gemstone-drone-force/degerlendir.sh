#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). Betik internet bağlantısı olmadan çalışır; gereken her şey
# kurulum aşamasında (requirements.txt, apt.txt, model/indir.txt, kurulum.sh) hazırlanmış olmalıdır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Model test-seti/ içindeki her 1 s IMU penceresini sınıflandırır (saglam / arizali) ve
# $CIKTI_DIZINI/sonuc.json, tahminler.csv, yol.txt dosyalarını yazar. model/tidl/ içinde derlenmiş
# TIDL dosyaları varsa evrişimler C7x/MMA'da, yoksa tüm model CPU'da (onnxruntime) çalışır.
# YOL=cpu ile yalnız CPU yolu zorlanabilir.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST_SETI=${TEST_SETI:-test-seti}
CIKTI_DIZINI=${CIKTI_DIZINI:-cikti}
mkdir -p "$CIKTI_DIZINI"

python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --model-dizini model --yol "${YOL:-otomatik}"
