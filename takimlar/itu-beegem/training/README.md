# training/

Kartta çalıştırmak için eğitim ya da derleme gerekmez: hazır modeller `model/` altındadır. Bu sayfa modelleri
yeniden üretmek isteyenler içindir. Komutlar takım klasöründe çalıştırılır. Eğitim bir bilgisayarda (GPU
önerilir), derleme Ubuntu / WSL üzerinde TI araçlarıyla yapılır.

Betikler çıktıyı takım klasöründeki `onnx/` ve `artifacts_16/` dizinlerine yazar; karta koymak için bunlar
`model/onnx/` ve `model/artifacts/` altına kopyalanır.

## 1. Kurulum

```bash
pip install torch av==13.1.0 numpy onnx onnxruntime
pip install tensorflow-cpu tf2onnx    # yalnız TFLite -> ONNX dönüşümü için
bash training/ti_kurulum.sh           # TI derleme araçları (Ubuntu / WSL)
```

## 2. Veri

```bash
python training/autsl_indir.py autsl --sifreler train=...,val=...,test=...
python training/olumsuz_indir.py autsl_olumsuz
```

AUTSL şifreleri ChaLearn sayfasından, veri seti koşulları kabul edilerek alınır. Videolar, kareler ve çıkarılan
özellikler repoya konmaz.

## 3. Modelleri ONNX'e hazırlama

```bash
python training/poz_hazirla.py
python training/el_hazirla.py --indir
python -m tf2onnx.convert --tflite onnx/ti/hand_landmark_full.tflite --output onnx/ti/hand_landmark_full.onnx --opset 13
python training/el_hazirla.py
python training/avuc_hazirla.py --indir
python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite --output onnx/ti/palm_detection_full.onnx --opset 13
python training/avuc_hazirla.py
python training/avuc_hazirla.py --yeniden-yaz     # TIDL'in doğru hesapladığı katman biçimleri
python training/avuc_hazirla.py --dis-kucultme    # avuc_d.onnx: giriş 192×192
```

## 4. Özellik çıkarma

Her klibin iskelet ve el noktaları 15 FPS'te bir kez çıkarılır:

```bash
python training/ozellik_cikar.py autsl ozellik/ozellik_iskt --turler avuct,iskt --gpu
python training/ozellik_cikar.py autsl ozellik/kirpik_iskt --turler avuct,iskt --gpu --kirp
python training/karma_cikar.py karma ozellik/karma_iskt --veri autsl --bolum train,val --her 3 --turler avuct,iskt
python training/karma_cikar.py karma ozellik/karma_kirpik_iskt --veri autsl --bolum train,val --her 3 --turler avuct,iskt --kirp
python training/ozellik_cikar.py autsl_olumsuz ozellik/olumsuz_iskt --turler avuct,iskt --gpu
python training/ozellik_cikar.py autsl_olumsuz ozellik/olumsuz_kirpik_iskt --turler avuct,iskt --gpu --kirp
```

## 5. Zaman modelini eğitme ve dışa aktarma

```bash
for t in 0 1 2; do
  python training/egit_son.py son --el karisik --karma --olumsuz --kelime-kat 2 --tam-val \
         --canli <kayit-ozellikleri> --tohum $t --veri ozellik --cikti egitim_ciktisi
done
python training/disari_aktar.py egitim_ciktisi/son__t0.pt egitim_ciktisi/son__t1.pt egitim_ciktisi/son__t2.pt
```

`--canli`, kendi kayıtlarınızın özellik klasörüdür (isteğe bağlı). Kendi kayıtlarımızın
eğitim özellikleri paylaşılmaz.

## 6. Kart için derleme

```bash
python training/kalibrasyon_hazirla.py autsl ozellik/ozellik_iskt
python training/kalibrasyon_hazirla.py autsl --avuc
python3 training/derle.py                             # zaman, el ve iskelet
python3 training/derle.py artifacts_16 8 el           # el: karışık hassasiyet
python3 training/derle.py artifacts_16 16 avuc_d      # avuç bulucu
```

Kart yalnız TIDL 11_00_06_00 çıktısını açar.

## 7. Kontrol

```bash
python3 training/emule_et.py artifacts_16             # derlenmiş ve float modellerin farkı (PC)
sudo python3 src/kart_tani.py <video klasörü>         # kartta doğruluk ve hız
sudo python3 src/hiz_olc.py                           # kartta model süreleri
```
