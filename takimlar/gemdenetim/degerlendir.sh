#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve root olarak çalıştırır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Modeli TIDL hızlandırıcısında (C7x + MMA) test-seti/ üzerinde çalıştırır ve şunları yazar:
#   $CIKTI_DIZINI/sonuc.json        AUROC (birincil), FPS, gecikme, ek metrikler
#   $CIKTI_DIZINI/skorlar.csv       görüntü başına anomali skoru ve karar
#   $CIKTI_DIZINI/kart_bilgisi.json ölçümün yapıldığı kart ve yazılım sürümleri
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-cikti}"
mkdir -p "$CIKTI_DIZINI"

python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --skor-csv "$CIKTI_DIZINI/skorlar.csv" \
    --mod tidl
