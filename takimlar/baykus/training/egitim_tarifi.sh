#!/bin/bash
# Teslim modellerinin eğitim tarifi (lisans temiz zincir). Repo kökünden çalıştırılır; veri setleri
# veri/ altına README'deki kaynaklardan indirilip COCO'ya çevrilmiş olmalı (training/araclar/*_coco.py).
#   Halmstad: açıklama tablosunda internet kaynağı olan 49 video çıkarılır (halmstad_internet_kaynakli_videolar.txt)
#   DUT: yalnız 1920×1080 ve 1280×720 kareler (standart dışı boyutlu internet/stok kareler çıkarılır)
# İki model aynı veriyle, aynı adımlarla eğitilir; tek fark model boyu (--model):
#   s    → değerlendirme ve canlı kip modeli (model/artifacts, model/model.onnx), YOLOX-s-lite, 28.11.2026;
#          ardından niceleme farkında eğitim (QAT, adım 3), 29.11–01.12.2026
#   nano → ana işlemci yedeği (model/yedek_cpu.onnx), YOLOX-nano-lite, 26.11.2026
# Kullanım: training/egitim_tarifi.sh [s|nano]   (varsayılan s)
set -euo pipefail
cd "$(dirname "$0")/.."
BOY="${1:-s}"
case "$BOY" in
  s)    BATCH=16; TEMEL=egitim/cikti/temel_s; CIKTI=egitim/cikti/s_lite_v1 ;;
  nano) BATCH=32; TEMEL=egitim/cikti/temel;   CIKTI=egitim/cikti/teslim ;;
  *) echo "boy: s ya da nano" >&2; exit 1 ;;
esac
D=veri/dut/det_train/train:train_temiz.json:img
H=veri/halmstad_coco/train:train_temiz.json:images
N=veri/kendi/neo_coco/egitim:egitim.json:images:3
S=veri/kendi/neo_sentetik/egitim:train.json:images
AU=veri/antiuav300_coco/train:train_yari.json:images
O2=veri/ofis_neg/egitim:train.json:images:2
DOG="--dogrulama-seti veri/fred_coco/val:val.json:images --dogrulama-seti veri/dut/det_val/val:val.json:img --dogrulama-seti veri/halmstad_coco/val:val.json:images"
# 1) Temel model: COCO ön eğitimli YOLOX ağırlıklarından (Megvii, Apache-2.0), DUT + Halmstad, 40 tur
python egitim/egit.py --model "$BOY" --egitim-seti $D --egitim-seti $H $DOG --cikti "$TEMEL" \
  --epoch 40 --batch $BATCH --isci 8 --deg-aralik 5
# 2) İnce ayar: temelden, tüm veri, 15 tur, lr 0,004, son 3 tur mozaiksiz
python egitim/ince_ayar.py --model "$BOY" --baslangic "$TEMEL/en_iyi.pth" \
  --egitim-seti $D --egitim-seti $H --egitim-seti $N --egitim-seti $S --egitim-seti $O2 --egitim-seti $AU $DOG \
  --cikti "$CIKTI" --epoch 15 --lr 0.004 --mozaiksiz-son 3 --batch $BATCH --isci 8 --deg-aralik 3
# 3) Yalnız s: niceleme farkında eğitim (training/egitim/qat.py), önce 6 tur, sonra aynı başlangıçtan devamla 12 tur;
#    son turun ağırlıkları kullanılır (README açıklık notu). Çıktı QDQ ONNX'tir.
if [ "$BOY" = s ]; then
  python egitim/qat.py --baslangic "$CIKTI/en_iyi.pth" --cikti egitim/cikti/s_lite_qat_v1 \
    --egitim-seti $D --egitim-seti $H --egitim-seti $N --egitim-seti $S --egitim-seti $O2 --egitim-seti $AU $DOG \
    --epoch 6 --lr 0.0005 --batch 16 --isci 8 --bn-dondur 2 --gozlem-dondur 4
  python egitim/qat.py --baslangic "$CIKTI/en_iyi.pth" --devam egitim/cikti/s_lite_qat_v1/en_iyi.pth \
    --cikti egitim/cikti/s_lite_qat_v2 \
    --egitim-seti $D --egitim-seti $H --egitim-seti $N --egitim-seti $S --egitim-seti $O2 --egitim-seti $AU $DOG \
    --epoch 12 --lr 0.0003 --batch 16 --isci 8 --bn-dondur 0 --gozlem-dondur 8
fi
# 4) Kart için: sigmoid'siz 9 çıkışlı ONNX → tidl-derleme (training/tidl-derleme/derle-ozel.yml):
#    s:    QAT QDQ ONNX, prequantized_model=1, tamamı 8 bit, quantization_scale_type=4,
#          inference_mode=2, num_cores=2, accuracy_level=0 (önceki sürüm: 16 bit karma hassasiyet, README tablosu)
#    nano: 16 bit, inference_mode=2, num_cores=2, accuracy_level=0
python araclar/kart_icin_hazirla.py "$(basename "$CIKTI")"
