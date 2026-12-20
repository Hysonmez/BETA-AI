#!/usr/bin/env bash
# Sahin degerlendirme betigi. olcum/calistir.py bu dosyayi takim klasorunde, internetsiz calistirir.
# Tanimli ortam degiskenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI (olcum/README.md).
#
# 1) src/konum.py : test-seti/ornekler'deki her kareyi kartta isler. etiketler.csv'den YALNIZ ipucu sutunlarini
#                   (pusula yonu, barometre yer izi, onceki konum) okur -> $CIKTI_DIZINI/tahminler.csv
# 2) src/puanla.py: tahminleri gercek konumlarla karsilastirir -> $CIKTI_DIZINI/sonuc.json
set -euo pipefail
cd "$TAKIM_DIZINI"

export OPENCV_LOG_LEVEL=ERROR
# Kartin 4 cekirdegi: 4 surec ayri kareleri isler, her biri tek is parcacigiyla (4 x 1 = 4 cekirdek).
# Kareler birbirinden bagimsiz -> sonuc surec sayisindan etkilenmez (17.12 kartta olculdu: 300/300 kare tek surecle
# birebir ayni; sure 1440 -> 577 sn). Harita bir kez yuklenir, surecler ortak kullanir (en cok ~0,7 GB bellek).
SUREC="${SUREC:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

python3 src/konum.py --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI" --surec "$SUREC"
python3 src/puanla.py --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
