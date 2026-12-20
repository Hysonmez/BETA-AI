# training/

Bilgisayarda (Ubuntu, x86-64) çalışan dönüştürme, derleme ve veri hazırlama betikleri. Bu yarışmada yeniden eğitim yapılmadı; model VİRA Vision'ın araç tipi modelidir (ana README, "Model"). Eğitim verisi bu klasörde değildir.

## Ortamlar

- **Dışa aktarma:** Python 3.12, `ultralytics==8.4.43`, `onnx==1.17.0`, `onnxslim==0.1.101`
- **Derleme ve emülasyon:** Python 3.10, TI [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) `11_00_06_00` (`SOC=am67a`), `onnxruntime-tidl==1.15.0`, `onnx==1.14.0`, `opencv-python==4.8.1.78`

Derleme ortamı için `TIDL_TOOLS_PATH` (araçların `tools/AM67A/tidl_tools` klasörü) ve `LD_LIBRARY_PATH` tanımlı olmalıdır.

## Sıra

```bash
# 1. PyTorch ağırlıkları -> ONNX (statik 1x3x640x640, opset 17)
python onnx_disa_aktar.py --pt vehicleType.pt --cikti arac_tipi_yolo26m_640.onnx

# 2. TIDL uyumu: grafiği son işlemeden önce kes, 5x5 MaxPool -> 2x(3x3), boşta Split -> Slice
python onnx_kes.py --girdi arac_tipi_yolo26m_640.onnx --cikti arac_tipi_yolo26m_640_tidl.onnx

# 3. Kalibrasyon görüntüleri: eğitim bölümünden sınıflar arasında dengeli seçim
python kalibrasyon_sec.py --goruntuler <egitim>/images --etiketler <egitim>/labels \
    --veri-yaml <veri>/data.yaml --cikti kalibrasyon --adet 20

# 4. C7x/MMA için derleme (INT8 PTQ; ayarlar ana README'de)
python tidl_derle.py --onnx arac_tipi_yolo26m_640_tidl.onnx --kalibrasyon kalibrasyon \
    --cikti artifacts --kare 20 --iterasyon 3 --dogruluk 1 --cikis-16bit

# 5. Nicemlenmiş modelin doğruluğu (TIDL PC emülasyonu, paralel)
python emulasyon_degerlendir.py --test-seti ../test-seti --model arac_tipi_yolo26m_640_tidl.onnx \
    --artifacts artifacts --cikti emulasyon --is 12
python emulasyon_degerlendir.py --test-seti ../test-seti --model arac_tipi_yolo26m_640_tidl.onnx \
    --cikti float --cpu                          # kayan noktalı referans

# 6. model/ klasörüne paketleme (45 MB'lık ONNX parçaları + SHA256 + artifacts)
python model_paketle.py --onnx arac_tipi_yolo26m_640_tidl.onnx --artifacts artifacts
```

`tidl_derle.py` ONNX dosyasına şekil bilgisi ekler; `model_paketle.py`'ye derlenen dosyanın kendisini verin.

## Test seti

`test-seti/`, eğitim verisinden bağımsız olarak Google Open Images V7'den hazırlandı ([test-seti/README.md](../test-seti/README.md)). Eğitim veri setinin kendi test bölümü kullanılmadı: `sizinti_tara.py` ile yapılan taramada o bölümün %22'sinin eğitim/doğrulama görüntülerinin yakın kopyası olduğu görüldü.

```bash
# 0. Eğitim veri setinin bölümleri arasında sızıntı taraması (dHash + aynı video/dakika grupları)
python sizinti_tara.py <veri: images/{train,valid,test}> sizinti.csv --esik 8

# 1. Open Images V7 meta verileri (doğrulama + test bölümleri), meta/ klasörüne:
#    v5/{validation,test}-annotations-bbox.csv, v7/oidv7-{val,test}-annotations-human-imagelabels.csv,
#    2018_04/{validation,test}/{validation,test}-images-with-rotation.csv  (storage.googleapis.com/openimages/)
# 2. Tek araçlı, araç tipi etiketi net görüntüleri seç ve indir (eğitim adlarıyla kimlik çakışması elenir)
python oi_sec.py meta/ secim/ --egitim-adlari egitim_adlari.txt --sinif-basi 55
xargs -P 16 -n 1 curl -sS -O < secim/indir.txt
# 3. Eğitim verisine görsel olarak benzeyenler (dHash, Hamming <= 10; sizinti_tara.py) ve elle inceleme
#    kararları (oi_inceleme.csv) uygulanır
# 4. Plaka ve yüz tespiti; Open Images'ın plaka ve yüz kutularıyla birleştirilir
python plaka_yuz_bul.py plaka <goruntuler> bulanik/ --model license-plate-finetune-v1s.pt
python plaka_yuz_bul.py yuz <goruntuler> bulanik/ --model face_detection_yunet_2023mar.onnx --ekle
# 5. test-seti/ (uzun kenar 640 px, bulanıklaştırma, ornek_0001 biçiminde adlar) ve atıf dosyası
python test_seti_hazirla.py --goruntuler <goruntuler> --etiketler <etiketler> --cikti ../test-seti \
    --adet 300 --uzun-kenar 640 --bulanik-kutular bulanik/ --eslesme yerel/eslesme.csv
python oi_atif.py --eslesme yerel/eslesme.csv --kaynak secim/kaynak.csv --cikti ../test-seti/kaynaklar.csv
```

Plaka sezicisi: [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) (`license-plate-finetune-v1s.pt`, AGPL-3.0); yüz sezicisi: [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (`face_detection_yunet_2023mar.onnx`, MIT). İkisi de yalnızca test setini hazırlarken bilgisayarda kullanıldı; repoda ve kartta yoktur. `--eslesme` tablosu (yeni ad -> Open Images kimliği) yerel izlenebilirlik içindir; aynı bilgi `kaynaklar.csv`'de de vardır.

## Demo videosu

Demo girdisi, takımın 20 Aralık 2026'da çektiği 49 saniyelik videodur. Plakalar ve yüzler bulanıklaştırıldıktan sonra canlı uygulama bu videoyu gerçek zaman hızında işledi; kayıt, uygulamanın kendi çıktısıdır.

```bash
python video_anonim.py girdi.mp4 demo_girdi.mp4 license-plate-finetune-v1s.pt face_detection_yunet_2023mar.onnx
python ../src/canli.py --kaynak demo_girdi.mp4 --cpu --akis-yok --plaka-bulanik --kayit demo.mp4 --kayit-fps 5
```
