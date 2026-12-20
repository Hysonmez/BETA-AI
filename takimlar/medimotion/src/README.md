# Kart üzerindeki çalıştırma yolları

- `degerlendir_tam.py`: jüri giriş noktası; sabit COCO pilotunu çukur/kasis mAP50 ile ölçer.
- `tam_kare.py`: seçilen modelin letterbox + kareye ölçekleme görünümlerini sınıf bazında birleştirir.
- `degerlendir.py`: TIDL sağlayıcısı/gerçek çalışma zamanı doğrulaması ve COCO metrik yardımcıları; kendi komut satırı eski parçalı değerlendirme yoludur.
- `canli_yol.py`: kayıtlı yol videosundan canlı O1/TIDL gösterimi; IMU ve bu demodaki eşleşmeler sentetiktir.
- `parcali_test.py`: ayrı, çözünürlüğe uyarlanan pencere modu. Tam kare FPS'si bu modun FPS'si değildir.
- `imu_kaydet.py`, `imu_kalibrasyon.py`: ayrı gerçek sensör kayıt/kalibrasyon araçları; güncel demo grafiğine otomatik bağlandıkları iddia edilmez.
- `fuzyon.py`, `goruntu.py`, `tidl_test.py`, `canli_izle.py`, `yolox_test.py`: önceki prototip veya geliştirme yolları. Ana teslim komutu yerine kullanılmamalıdır.

Kurulum, seçilen sürüm ve kanıtlar için [takım README'sini](../README.md) izleyin.
