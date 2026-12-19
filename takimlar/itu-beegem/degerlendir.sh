#!/usr/bin/env bash
# Değerlendirme: test-seti/goruntuler/<kelime>/<video> videolarını kartta tanır, $CIKTI_DIZINI/sonuc.json yazar.
# Çözme A53'te (PyAV), renk dönüşümü + normalizasyon + modeller C7x'te.
# Metrik: doğruluk (top-1). FPS: saniyede işlenen kare (çözme dahil). Gecikme: kare başına ölçekleme + modeller.
# El kırpması iskelet + takip yolundan (--el-bulucu iskelet_takip): 16 bit avuç bulucu kayıtlı test setinde doğruluğu
# artırmıyor ve kareyi yavaşlatıyor.
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/kart_tani.py "${TEST_SETI:-test-seti}" --el-bulucu iskelet_takip --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json"
