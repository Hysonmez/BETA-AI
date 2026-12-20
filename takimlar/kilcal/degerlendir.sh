#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe internetsiz çalıştırır.
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI. Çıktı: $CIKTI_DIZINI/sonuc.json
set -euo pipefail

# Model türü. model/ altında <tur>_pcb1 ... <tur>_pcb4 bulunmalı (src/cikarim.py başındaki açıklama):
#   tidl16   TIDL (C7x/MMA), 16 bit derlenmiş model (teslim modeli; kurulum.sh model/tidl16_pcbN.tar'ı açar)
#   cpu_q8   onnxruntime CPU, INT8 nicemlenmiş model (yedek)
#   cpu_tam  onnxruntime CPU, FP32 model
# MODEL_TURU verilmezse tidl16 kullanılır; önce tek görüntüyle TIDL yoklanır. TIDL açılmaz, hata verir ya da
# takılırsa cpu_q8 yedeğine geçilir ve bu sonuc.json'da açıkça yazılır (ek_metrikler.yedege_gecildi = 1).
# MODEL_TURU elle verilirse yalnız o model çalışır, yedeğe geçiş yoktur.

# Süre bütçesi (sn): değerlendirme 1800 sn sınırına yaklaşırsa her kategoride kalan görüntüler atlanır
# ve sonuc.json'da ornek_sayisi / ek_metrikler.islenen_oran buna göre yazılır. 0 = kapalı.
SURE_BUTCESI_SN="${SURE_BUTCESI_SN:-1650}"
TOPLAM_SN=1800        # olcum/calistir.py süre sınırı
YOKLAMA_SINIR_SN=60   # tek görüntülük TIDL yoklaması (normalde birkaç saniye)
TIDL_SINIR_SN=360     # tidl16 240 görüntü kartta ~240 sn; aşarsa takılmış sayılır (cpu_q8 ~1285 sn sığsın)
PAY_SN=120            # yedek koşuda başlatma, metrik hesabı ve kapanış için ayrılan pay

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
mkdir -p "$CIKTI_DIZINI"

cikarim=(python3 "$TAKIM_DIZINI/src/cikarim.py" --model-dizini "$TAKIM_DIZINI/model"
         --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json")

sinirli() {  # <sn> komut...: süre dolarsa süreci kapatır (TERM, 5 sn sonra KILL) ve 124 döner
  "${@:2}" & local p=$! t=0
  while kill -0 "$p" 2>/dev/null; do
    if (( t >= $1 )); then kill -TERM "$p" 2>/dev/null; sleep 5; kill -KILL "$p" 2>/dev/null; return 124; fi
    sleep 1; t=$((t + 1))
  done
  wait "$p"
}

if [ -n "${MODEL_TURU:-}" ]; then
  "${cikarim[@]}" --tur "$MODEL_TURU" --sure-butcesi "$SURE_BUTCESI_SN"
  exit
fi

# 1) Yoklama (en çok iki deneme), 2) asıl tidl16 koşusu. Neden kodu: 1 yoklama hata, 2 yoklama takıldı,
# 3 asıl koşu hata, 4 asıl koşu takıldı.
neden=0
for deneme in 1 2; do
  kod=0; sinirli "$YOKLAMA_SINIR_SN" "${cikarim[@]}" --tur tidl16 --yokla || kod=$?
  [ "$kod" = 0 ] && { neden=0; break; }
  if [ "$kod" = 124 ]; then neden=2; else neden=1; fi
  echo "TIDL yoklaması başarısız (deneme $deneme, çıkış $kod)"
done
if [ "$neden" = 0 ]; then
  kod=0; sinirli "$TIDL_SINIR_SN" "${cikarim[@]}" --tur tidl16 --sure-butcesi "$SURE_BUTCESI_SN" --yedek-kodu 0 || kod=$?
  [ "$kod" = 0 ] && exit 0
  if [ "$kod" = 124 ]; then neden=4; else neden=3; fi
fi

case $neden in
  1) metin="TIDL yoklamasi hata verdi (TIDL acilamadi ya da TIDL ile calismadi)" ;;
  2) metin="TIDL yoklamasi ${YOKLAMA_SINIR_SN} sn icinde bitmedi" ;;
  3) metin="tidl16 kosusu hata verdi (cikis $kod)" ;;
  4) metin="tidl16 kosusu ${TIDL_SINIR_SN} sn icinde bitmedi" ;;
esac
kalan=$(( TOPLAM_SN - SECONDS - PAY_SN )); (( kalan < 60 )) && kalan=60
echo "YEDEGE GECILDI: $metin. Sonuc cpu_q8 (CPU) modelinden, TIDL DEGIL. Sure butcesi $kalan sn."
rm -f "$CIKTI_DIZINI/sonuc.json"
"${cikarim[@]}" --tur cpu_q8 --sure-butcesi "$kalan" --yedek-kodu "$neden" --yedek-nedeni "$metin"
