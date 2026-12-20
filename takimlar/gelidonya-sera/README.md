# Gelidonya Sera: çevrimdışı don tahmini (T3 Gemstone O1)

Seranın sıcaklık sensörünün son 24 saatlik ölçümünden önümüzdeki 6 ve 12 saatteki en düşük sıcaklığı tahmin eden, tamamen kart üzerinde ve internetsiz çalışan bir makine öğrenmesi çözümü; tahmine göre ısıtıcı rölesini ve uyarıları yönetir.

## Problem ve kullanım senaryosu

Seralarda tek bir don gecesi ürünün tamamını kaybettirebilir. Sera çoğu zaman şebeke dışı ya da zayıf bağlantılı yerdedir; bu yüzden tahminin bulut yerine seranın içindeki kartta yapılması gerekir: internet kesilse de ısıtıcı ve uyarı çalışmaya devam eder, ölçümler seradan dışarı çıkmaz.

Model, sensörün geçmiş ölçümlerinden ve saat/ay bilgisinden, önümüzdeki 6 ve 12 saatte sıcaklığın ne kadar düşeceğini tahmin eder. Temkinli olmak için alt tahmin (%10'luk dilim) kullanılır:

- 6 saat içinde ürün eşiğine inecekse **ÖNLEM ALIN**,
- 12 saat içinde eşiğe 1 °C yaklaşacaksa **TAKİP EDİN**.

Isıtıcı kararı yapay zekâdan bağımsız, güvenlik kurallı basit bir histerezistir: sıcaklık *ürün don eşiği + 3 °C*'nin altına inince röle açılır, 2 °C ısınınca kapanır; sensör okunamazsa, sera 45 °C'yi geçerse ya da acil düğmeye basılırsa ısıtıcı kapalıdır.

## Donanım düzeneği

Üç Deneyap I2C modülü, Gemstone'un 40 pinli başlığındaki I2C hattına (pin 27 SDA / pin 28 SCL = `/dev/i2c-2`) zincirlenir: 3.3V, GND, SDA, SCL.

| Modül | I2C adresi |
|---|---|
| Sıcaklık-Nem-Basınç (SHT4x) | 0x44 |
| Toprak Nemi | 0x0F |
| Röle (ısıtıcı) | 0x0C |
| OLED ekran (isteğe bağlı, SSD1306 128x64) | 0x3D |

Çıktılar: yerel web paneli (`http://<kart-ip>:8080`), OLED ekran, olay kaydı (SQLite), röle. Donanımı denemek için: `sudo python3 src/i2c_tara.py` (modülleri listeler, bir ölçüm alır, röleyi 2 sn tıklatır).

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

Kart hazırlığı (şartname md. 4, referans ortam kurulumu):

1. T3 Gemstone OS Minimal v2026.1 imajını Gem-Imager ile O1'in eMMC belleğine yazın, karta SSH ya da seri portla bağlanın ve internete bağlayın.
2. `sudo apt update && sudo apt install t3-gem-o1-edgeai git`
3. `/boot/uEnv.txt` dosyasındaki `overlays=` satırının sonuna boşlukla `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` ekleyin ve `sudo reboot` yapın.
4. Doğrulama: `sudo su; source /opt/t3-edgeai-env; python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"` (çıktıda `TIDLExecutionProvider` görünmelidir; bu proje onu kullanmasa da ortam doğrulaması içindir).
5. Fork'u klonlayın: `git clone https://github.com/yasinmuazyuksel/challenge-01.git && cd challenge-01`

```bash
# Kurulum (internet açık): sanal ortam, Python paketleri, model denetimi
cd takimlar/gelidonya-sera
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
bash kurulum.sh        # hazır modeller yüklenemezse kartta yeniden eğitir (~1-3 dk)

# Uygulamayı çalıştırma (sensörler bağlıyken; panel: http://<kart-ip>:8080)
sudo .venv/bin/python src/ana.py
# Sunum modu: gerçek bir don gecesini hızlandırılmış oynatır (aşağıya bakın)
sudo .venv/bin/python src/ana.py --demo
# Sensörsüz deneme
.venv/bin/python src/ana.py --simulasyon

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gelidonya-sera
```

Ayarlar `src/ayarlar.yaml` içindedir (ürün ve eşikleri, ölçüm aralığı, I2C adresleri). İsteğe bağlı: açılışta otomatik başlayan servis için `sudo bash kurulum-servis.sh`.

**Sunum modu (`--demo`):** kart yeni açıldığında tahmin için 24 saatlik ölçüm gerekir; bunu beklememek için `--demo` gerçek bir don gecesini (Kumluca, 19–20 Ocak 2026, en düşük −1,8 °C) her 5 saniyede 1 saat ilerleterek oynatır. Panelde tahmin, "gerçekte olan" en düşük sıcaklıkla yan yana görünür. Bu gece **test döneminde** olduğundan modelin eğitiminde hiç yer almamıştır; yani gösterilen tahmin ezber değildir. Veri sahte değil, `veri/kumluca.csv`'deki gerçek ölçümlerdir.

## Model

- **Mimari:** `HistGradientBoostingRegressor` (gradyan artırmalı karar ağaçları), nicel (quantile) kayıpla. Her ufuk (6 ve 12 saat) için iki model: medyan (`p50`) ve alt %10'luk dilim (`p10`); toplam 4 model.
- **Girdi özellikleri (`src/ozellik.py`):** son sıcaklık, 1/2/3/6/12/24 saat önceye göre farklar, 6/12/24 saatlik en düşük, en yüksek ve ortalama, dünün aynı saati, saatin ve yılın gününün sin/cos kodlaması. Yalnızca sıcaklık sensörünün geçmişi kullanılır.
- **Model biçimi:** scikit-learn 1.5.2 `joblib` dosyaları.
- **Model dosyaları:** `model/model_6s.joblib`, `model/model_12s.joblib` (toplam ~4 MB, repodadır).
- **Görev türü:** regresyon (önümüzdeki 6 / 12 saatteki en düşük sıcaklık, °C).
- **Başarım metriği ve gerekçesi:** 6 saatlik en düşük sıcaklık tahmininin **ortalama mutlak hatası (MAE, °C; düşük = iyi)**. Uygulamanın don uyarısı doğrudan bu sayıya dayanır: °C cinsinden hata, "uyarı eşiğine ne kadar güvenilir?" sorusunun doğrudan cevabıdır ve "sıcaklık değişmez" varsayımıyla (naif tahmin) kıyaslanabilir. Ek metrikler: 12 saatlik MAE, RMSE, don örneklerinin yakalanma oranı ve yanlış alarm sayısı (`sonuc.json`).
- **Eğitim verisi:** `veri/kumluca.csv`; Kumluca (Antalya) için 1.1.2022 – 31.10.2026 saatlik gözlem sıcaklığı, 42.360 satır, tek sütun (`gozlem`, °C). Kaynak: Open-Meteo Historical Weather API, Kumluca (Antalya) saatlik 2 m sıcaklığı; `gozlem` değeri bir istasyon ölçümü değil, ECMWF IFS 9 km analiz (model ızgarası) değeridir. Kaynakta bulunan ecmwf/gfs/icon tahmin sütunları bu repoya alınmamıştır, yalnızca `gozlem` sütunu CSV olarak bırakılmıştır; değerler değiştirilmemiştir. Lisans: CC BY 4.0, Weather data by [Open-Meteo.com](https://open-meteo.com/) (kaynak model ECMWF); kullanım ticari değildir. Kartta çalışırken model sensörün kendi ölçümünü kullanır ve `--sensor` ile bu ölçümlerle yeniden eğitilebilir. Veri yalnızca hava sıcaklığıdır; kişisel veri, görüntü ya da ses içermez, 18 yaş altı kişilere ait veri yoktur. Bu dosya Jüri'nin yeniden eğitebilmesi için repoya eklenmiştir.
- **Test verisi:** `test-seti/` içinde 500 örnek (her biri 48 saatlik sıcaklık geçmişi + sonraki 6 ve 12 saatteki gerçek en düşük sıcaklık), biçimi `test-seti/README.md`'de. **Hepsi 13.11.2025 sonrasındandır; eğitim bu tarihten önce kesilir** (hedef pencere sınırı aşmasın diye 6/12 saat daha erken). Örneklerin 350'si test döneminden rastgele, 150'si en soğuk anlardan seçilmiştir (don yakalamayı ölçebilmek için); bu yüzden 500 örneklik MAE, test dönemi geneline göre biraz daha yüksektir (aşağıda).
- **Eğitim süreci:** `training/egit.py`, CPU'da yaklaşık 1–2 dakika. Eğitim: 1.1.2022 – 12.11.2025 (6 saat için 33.858 saat), test: 13.11.2025 sonrası (8.466 saat). Önemli ayarlar: 300 iterasyon, öğrenme oranı 0,05, yaprak sayısı 31, `random_state=0`. Modeli kartın kendi sensör verisiyle yeniden eğitmek için `python3 training/egit.py --sensor` kullanılır. Hiper-parametre araması yapılmamıştır.
- **Hızlandırıcıya derleme:** **yapılmadı.** Gradyan artırmalı ağaç modelleri TIDL'in desteklediği CNN/ONNX katman türleriyle ifade edilemez; model hızlandırıcıya derlenmemiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** **Çıkarımın tamamı CPU'da** çalışır, TIDL hızlandırıcısı kullanılmaz: özellik çıkarma (pandas/numpy) ve dört ağaç topluluğunun tahmini. Tahmin 5 dakikada bir yapıldığı için ve tek örnek başına süresi milisaniye mertebesinde olduğu için bu seçim uygulamanın gereksinimini karşılar.
- **Hazır model kullanıldıysa:** Hazır/önceden eğitilmiş model kullanılmadı; modeller sıfırdan bu veriyle eğitildi.

## Sonuçlar

`test-seti/` (500 örnek) üzerinde `src/degerlendir.py` ile (`sonuc.json`):

| | Değer |
|---|---|
| MAE, 6 saatlik en düşük sıcaklık (düşük = iyi) | 1,11 °C ("sıcaklık değişmez" varsayımı: 3,37 °C) |
| MAE, 12 saat | 1,52 °C ("sıcaklık değişmez" varsayımı: 5,10 °C) |
| Don (≤ 0 °C) örneklerinin yakalanması, 6 saat | 25/39 örnek, 16 yanlış alarm (örnek bazında) |
| FPS (tek örnek çıkarımı, CPU) | 41,2 (geliştirme ortamında ölçüldü) |
| Gecikme ortalama / p95 (ms) | 24,3 / 31,4 (geliştirme ortamında ölçüldü) |

Hata ve hız değerleri `src/degerlendir.py` ile (Python 3.10, `requirements.txt`'teki sabit paket sürümleri) 500 örnek üzerinde hesaplanmıştır; hız değerleri geliştirme ortamında ölçülmüştür. Kartta resmi ölçüm: `sudo python3 olcum/calistir.py --takim gelidonya-sera` (`sonuc.json`).

Test dönemi genelinde (`model/metrikler.json`; 13.11.2025 – 31.10.2026, eğitimde görülmemiş 8.460 saat): 6 saatte **0,91 °C** (naif varsayım 3,11 °C), 12 saatte **1,10 °C** (naif 4,78 °C). Hızlandırıcılı/CPU karşılaştırması yoktur (hızlandırıcı kullanılmadı).

Sınırlama: model, Kumluca'nın **dış hava** sıcaklığıyla eğitildi. En doğru sonuç için sensör seranın dışına ya da kapı yakınına konmalı; sera içi ölçüm biriktikçe model `--sensor` ile seraya uyarlanır. Hava tahmini kullanılmadığı için uyarı süresi günler değil saatlerdir.

## Demo videosu

https://youtu.be/GmNqSuvixws

Videoda kart ve düzenek, gerçek sensörle canlı çalışma ve `--demo` modunda test döneminden bir don gecesinin (eğitimde yer almayan veri) tahmini gösterilir.

## Bu yarışmadaki katkı

Bu klasör, Sera projesinin (bulut sürümü: Open-Meteo hava modelleri, PostgreSQL, Telegram uyarısı) T3 Gemstone O1'de internetsiz çalışan sürümüdür; bulut sürümü bu repoda yoktur. Bu yarışma için yapılanlar: O1'e taşıma (Deneyap modülleri için I2C sürücüleri), hava tahmini yerine sensör geçmişinden tahmin yapan çevrimdışı modelin eğitimi, yerel panel, OLED ve SQLite kaydı, eğitim/test ayrımının düzeltilmesi (test dönemi eğitimden çıkarıldı), `test-seti/` ve `degerlendir.sh`.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): kodun yarışma şablonuna uyarlanması, değerlendirme betiği (`src/degerlendir.py`), test setinin üretimi (`training/test_seti_olustur.py`), eğitim/test sızıntısının giderilmesi ve bu README'nin hazırlanması.

## Takım ve lisans

- **Takım:** GELİDONYA-SERA (klasör adı: `gelidonya-sera`)
- **Takım Kaptanı:** yasinmuazyuksel
- **Üyeler:** yasinmuazyuksel
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Eğitim verisi: Open-Meteo Historical Weather API (ECMWF IFS 9 km analizi), CC BY 4.0, https://open-meteo.com/en/licence
  - numpy (BSD-3-Clause), pandas (BSD-3-Clause), scipy (BSD-3-Clause), scikit-learn (BSD-3-Clause), joblib (BSD-3-Clause), PyYAML (MIT), smbus2 (MIT), Pillow (HPND).
  - Deneyap I2C modül protokolleri, üreticinin Arduino kütüphanelerindeki protokol bilgisinden uyarlanmıştır (kod kopyalanmamış, `src/sensorler.py` kendi yazımımızdır).
