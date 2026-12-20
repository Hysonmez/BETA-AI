#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve root olarak çalıştırır
# (ayrıntılar: olcum/README.md). /opt/t3-edgeai-env ortamı calistir.py tarafından yüklenir.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Model C7x/MMA hızlandırıcısında (TIDLExecutionProvider) çalışır; aynı test seti CPU'da da çalıştırılıp
# hız ve doğruluk farkı ek_metrikler altında raporlanır. Hızlandırıcı yoksa model CPU'da çalışır ve
# sonuc.json'da tidl_aktif = 0 yazılır.
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1   # uyarı bantları günlükte doğru yerde görünsün
python3 -m kuzgun_sismo.degerlendir \
    --test-seti "${TEST_SETI:-test-seti}" \
    --model model/sismonet.onnx \
    --artifacts model/artifacts \
    --cikti "${CIKTI_DIZINI:-cikti}" \
    --saglayici otomatik \
    --cpu-karsilastirma
