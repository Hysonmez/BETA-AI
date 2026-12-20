#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py bu dosyayı takım klasöründe, internetsiz, root olarak ve
# /opt/t3-edgeai-env yüklüyken çalıştırır (ayrıntılar: olcum/README.md).
#
# YOLOX-s-lite modelini TIDL hızlandırıcısında (model/artifacts) test-seti/ üzerinde çalıştırır,
# COCO kurallarıyla mAP@0.5 (ana metrik) ve mAP@0.5:0.95 hesaplar, FPS ve gecikmeyi ölçer,
# $CIKTI_DIZINI/sonuc.json dosyasını yazar. Tespitler $CIKTI_DIZINI/tahminler.json'a yazılır.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --model "$TAKIM_DIZINI/model" \
  --test-seti "$TEST_SETI" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
