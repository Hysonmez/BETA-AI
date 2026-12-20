# src/

Kart üzerinde çalışan kod. Yalnızca Python standart kütüphanesi, numpy ve onnxruntime kullanılır; üçü de
referans ortamda hazırdır. Kurulumdan sonra internet gerekmez.

| Yol | Ne yapar |
|---|---|
| `kuzgun_sismo/ayarlar.py` | Eğitim ve çıkarımın paylaştığı sabitler (pencere, örnekleme, eşikler) |
| `kuzgun_sismo/onislem.py` | Yeniden örnekleme, yüksek geçiren süzgeç, asinh ölçekleme, softmax |
| `kuzgun_sismo/calistirici.py` | ONNX Runtime oturumu: TIDLExecutionProvider (C7x/MMA) ya da CPU |
| `kuzgun_sismo/karar.py` | Olasılık eğrisinden P/S varış zamanı seçimi (alt kare tepe kestirimi) |
| `kuzgun_sismo/metrik.py` | ±0.5 s toleranslı F1, yanlış alarm oranı, PGA aralıklarına göre duyarlılık |
| `kuzgun_sismo/sta_lta.py` | Karşılaştırma için klasik STA/LTA tetikleyici |
| `kuzgun_sismo/veri.py` | `test-seti/` okuyucusu |
| `kuzgun_sismo/degerlendir.py` | `degerlendir.sh`'ın çağırdığı değerlendirme; `sonuc.json` yazar |
| `kuzgun_sismo/canli.py` | Canlı demo: canlı IMU şeridi + yapay deprem eklenmiş, etiketli kopya şeridi; olay günlüğü |
| `kuzgun_sismo/imu/` | ICM-20948 için bağımlılıksız SPI sürücüsü (FIFO okuma) |
| `araclar/imu_dene.py` | Kartta IMU erişimi, FIFO hızı ve gürültü tabanı denemesi |
| `araclar/imu_kaydet.py` | Eğitim/test için uzun gürültü kaydı (`.npz`) |
| `araclar/tidl_dene.py` | Derlenmiş modelin C7x'te çalıştığının ve CPU ile farkının denemesi |
