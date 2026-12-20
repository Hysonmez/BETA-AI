#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasörünün çalışma kopyasında, root olarak ve
# internet bağlantısı olmadan çalıştırır (ayrıntılar: olcum/README.md).
#
# Model (model/model_v04.onnx) model/artifacts/ altındaki TIDL derlemesiyle C7x/MMA hızlandırıcısında çalışır.
# Root değilse ya da TIDL yoksa ARM CPU'ya düşer; sonuc.json'da hizlandirici_kullanildi = 0 yazar.
#
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
# Yazılan: $CIKTI_DIZINI/sonuc.json (mIoU, FPS, gecikme, sınıf başına IoU) ve $CIKTI_DIZINI/tahminler/*.png
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"

python3 src/degerlendir.py \
  --test-seti "${TEST_SETI:-test-seti}" \
  --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json" \
  --tahminleri-kaydet "${CIKTI_DIZINI:-cikti}/tahminler"
