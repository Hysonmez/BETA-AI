# MONOLİT deney düzeneği

## Kartta tekrarlanabilen test

T3 Gemstone O1 Obsidian (AM67A, ARM64) üzerinde Edge AI 11.0 paketindeki ONNX Runtime kullanılır. Her kayıt için model 13 girdi alır. Betik model çalıştıktan sonra altı çıktıyı kayıtlı referanslarla karşılaştırır. Model ve veri dosyalarının SHA256 özetlerini de kontrol eder.

Depo kökünde aşağıdaki komutu çalıştırın. Ağ izolasyonu yalnızca test sürecine uygulanır. SSH bağlantısı açık kalır.

```bash
cd takimlar/monolit
sudo unshare --net bash -c 'source /opt/t3-edgeai-env && python3 -u src/kart_on_test.py --isolated'
```

Başarılı çalışmada yalnızca lo arayüzü görünür ve son satırda ISOLATED_CPU_REPLAY_PASS yazılır. Bu kontrol 10 örneği karşılaştırır, ardından v4_current örneğinde bir ısınma ve 20 ölçüm yapar. Saniyedeki çıkarım sayısı kamera kare hızı değildir.

## Simülasyon

Bilgisayardaki Gazebo oturumunda hava ve kara kameraları, derinlik, termal görüntü ve LiDAR kullanıldı. c9a6b3ed4ff1 oturumunda 7 aday ziyaret edildi, 7 aday doğrulandı, önceki oturumdan 0 kayıt aktarıldı. Bu sayı tek bir sahneyi açıklar. Kart ön testi ile simülasyon arasında canlı veri bağlantısı kurulmadı.
