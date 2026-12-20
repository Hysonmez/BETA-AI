# training/

Eğitim kartta yapılmadı; hepsi bir bilgisayarda, CPU ile yapıldı. Eğitim verileri bu klasörde değildir (şartname gereği); niteliği ana README'nin "Model" başlığındadır.

## optik/ — optik kanal sağlığı modeli

`egit_optik.py`: 10 kayıt oturumundan 2'sini test için ayırır, kalan 8 oturumla RandomForest eğitir, `model/optik_rf_v2.onnx`, `model/optik_model_bilgisi.json` ve `test-seti/optik.csv` dosyalarını üretir.

```bash
pip install scikit-learn==1.9.1 skl2onnx==1.20.0 pandas numpy
python3 egit_optik.py --veri optik_kayit.csv --cikti ../../model --test-cikti ../../test-seti
```

Özellikler ve etiketleme: 5 ham değer (ADC ortalama, standart sapma, tepe-tepe, lux, doygunluk oranı) + şekil oranı, değişim katsayısı, doygunluk bayrağı. Etiket 1 s penceredeki paket teslim oranından gelir. Hiperparametreler önceki oturum-dışarıda (LOSO) aramadan sabittir; `random_state=2026` ile sonuç tekrarlanabilir.

### Baseline, ablasyon ve paket sayacı analizi

```bash
python3 ablasyon_optik.py --veri optik_kayit.csv --cikti ../../docs/ablasyon          # LOSO, 12 yöntem (~1 dk)
python3 zamansal_analiz.py --veri optik_kayit.csv --pdr pdr.csv \
        --oof ../../docs/ablasyon/oof_tahminler.csv --cikti ../../docs/ablasyon        # sayaç/hibrit simülasyonu
python3 grafikler_optik.py --sonuc ../../docs/ablasyon                                   # README grafikleri
```

`ablasyon_optik.py` özellik formüllerini `egit_optik.py`'den içe aktarır (kopya değil). Teslim RF hiperparametreleri değiştirilmez; diğer yöntemler her fold'da iç LOSO ile ayarlanır. `zamansal_analiz.py` canlı uygulamadaki `RxDenetci` sınıfını doğrudan kullanır. `pdr.csv` (session_id, timestamp_ns, pdr_pct) etiketlemede kullanılan PDR'dır. Gecikme ve kayıp senaryoları simülasyondur.

## rf_baglanti/ — RF bağlantı sağlığı modeli

RF kanal simülasyonu (`rfsim/`, `comms_sim/`) ve eğitim hattı:

```bash
pip install scikit-learn==1.9.1 skl2onnx==1.20.0 pandas numpy onnxruntime joblib
python3 run_all.py          # step1-5: simülasyon -> öznitelik/etiket -> eğitim -> ONNX -> haberleşme simülasyonu
python3 step6_retrain.py    # v1 + v2 verisiyle son model (kartta çalışan model)
python3 yeniden_egit.py --tablo egitim_tablosu_v1v2.csv.gz      # v1+v2 birleşik tablosu elinizdeyse tek komutla yeniden üretim
```

`features.py` 9 özniteliğin başvuru tanımıdır; `features_tarayici.js` aynı tanımın 3B dünyadaki karşılığıdır (en fazla 5e-8 fark). Raporlar: `REPORT.md`, `REPORT_retrain_v2.md`.

## iha_tespiti/ — YOLOv8n İHA tespiti

```bash
pip install ultralytics playwright && playwright install chromium
python3 gen_driver.py 64 36       # 3B dünyadan kare + YOLO etiketi üretir (koşu bazında %70/%15/%15)
python3 train.py 12               # COCO ön-eğitimli yolov8n.pt'den ince ayar, CPU
python3 evaluate.py               # test bölümünde değerlendirme
yolo export model=runs/iha_v1/weights/best.pt format=onnx opset=17 imgsz=640
```

`datagen.js` sayfaya eklenir; HUD öğelerini gizler, ekip ve ekip dışı İHA'ları rastgele konumlara yerleştirir ve gövde noktalarından sıkı sınırlayıcı kutu hesaplar. Eğitim çıktısı: `train_log.txt`.

## Optik doğrulama sınırı

İki test oturumu son modelin eğitiminden ayrıldı. Önceki hiperparametre araması tüm oturumları kapsadığı için sonuçlar tamamen bağımsız bir dış test olarak yorumlanmamalıdır.
