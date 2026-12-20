#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). Betik internet bağlantısı olmadan çalışır; gereken her şey
# repoda hazırdır (model/saat.onnx ve hızlandırıcı için derlenmiş model/artifacts/).
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Model test-seti/ornekler/ altındaki her fotoğraftaki saati okur; sonuç CIKTI_DIZINI/sonuc.json'a,
# fotoğraf başına tahminler CIKTI_DIZINI/tahminler.csv'ye yazılır.
set -euo pipefail

python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
