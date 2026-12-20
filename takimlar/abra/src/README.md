# Kart uygulaması

Komutları T3 Gemstone O1 üzerinde repo kökünden çalıştırın. TIDL için `sudo` kullanın. [Test seti değerlendirmesi](degerlendir.py) ve canlı uygulama, modeli aynı [KartAbraModel](model_kart.py) sınıfıyla yükler.

## Canlı panel

USB kamerayı bağlayıp aşağıdaki komutu çalıştırın. Paneli `http://<kart-ip>:8095` adresinden açın. Uygulamayı `Ctrl+C` ile durdurabilirsiniz.

```bash
sudo python3 takimlar/abra/src/kart_dwa_canli.py
```

Monitör kullanıyorsanız HDMI kablosunu kart açıldıktan sonra takın. Aşağıdaki betik C7x kanalını denetler ve canlı paneli HDMI çıkışıyla başlatır.

```bash
sudo bash takimlar/abra/src/hdmi_baslat.sh
```

## Saha kaydı

```bash
sudo python3 takimlar/abra/src/kart_dwa_otonom.py --sure 90
```

Betik varsayılan olarak `takimlar/abra/src/otonom/` dizinine yazar. Çıktı dizinini `--cikti-dir` ile, kayıt süresini `--sure` ile seçebilirsiniz.

| Dosya | İçerik |
|---|---|
| `otonom_NNN_pano.avi` | Kamera ve rota, segmentasyon, kuş bakışı harita ve IMU bilgileri |
| `otonom_NNN_ham.avi` | Pano ile eş zamanlı 960 × 600 kamera görüntüsü |
| `otonom_NNN.csv` | Her karar için yön, hız, eğim ve işlem süreleri |
| `otonom_NNN_ozet.json` | Model, FPS, işlem süreleri ve karar dağılımı |

`--hdmi` monitör çıkışını açar. `--no-ham-kayit` ham görüntü kaydını kapatır. `--cpu` modelin ARM çekirdeklerinde çalışmasını sağlar.

Her açılışta otomatik kayıt isterseniz `sudo bash takimlar/abra/src/otonom_kur.sh` komutu `abra-dwa-otonom.service` hizmetini etkinleştirir. Hizmeti `sudo systemctl disable --now abra-dwa-otonom.service` ile kapatabilirsiniz.

## Kayıtlı videoyla deneme

`kayit.avi` için kendi video dosyanızın yolunu kullanın.

```bash
sudo python3 takimlar/abra/src/kart_dwa_test.py --video kayit.avi
```

## Görüntüden yön önerisine

1. [hat.py](hat.py) kameranın en güncel karesini alır. [model_kart.py](model_kart.py) sınıf haritasını ve göreli ters derinliği üretir.
2. [gemstone_karar.py](gemstone_karar.py) içindeki eğim filtresi IMU ölçümlerini işler.
3. [dwa_harita.py](dwa_harita.py) kuş bakışı haritayı oluşturur, olası hareketleri puanlar ve yönü seçer.
4. [gorsel.py](gorsel.py) yönü ve haritayı panelde gösterir. Görüntü çizimi ve kayıt, yön seçiminden ayrı yürür.
