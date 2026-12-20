# Sessiz Hayatlar

**Sessiz hayatlar, güvenli yarınlar.**

T3 Gemstone O1 üzerinde çevrim dışı çalışan, tahliye alarmlarını yapay zekâ ile algılayan ve işitme engelli bireylere görsel uyarı sağlayan akıllı güvenlik sistemi.

## Problem ve kullanım senaryosu

Fabrika, okul ve diğer çalışma ortamlarında kullanılan sesli tahliye alarmları, işitme engelli bireyler tarafından fark edilemeyebilir. Bu durum acil tahliye sırasında önemli bir güvenlik riski oluşturmaktadır.

Projenin çıkış noktası, endüstriyel bir çalışma ortamındaki tahliye tatbikatlarında işitme engelli çalışanların yaşayabileceği iletişim güçlükleridir.

Sessiz Hayatlar, ortam seslerini analiz ederek tahliye alarmı algılandığında ekran üzerinden görsel uyarı üretmektedir.

Sistemin uçta çalışması sayesinde internet bağlantısına ihtiyaç duyulmaz, ses verilerinin buluta gönderilmesi gerekmez ve bağlantı kesintilerinde sistem çalışmaya devam edebilir.

Prototip, mevcut sertifikalı yangın ve tahliye sistemlerinin yerine geçmek için değil, onları desteklemek amacıyla geliştirilmiştir.

## Donanım düzeneği

- T3 Gemstone O1 geliştirme kartı
- USB kamera üzerindeki mikrofon
- HDMI bağlantılı ekran
- MicroSD kart
- Güç adaptörü

Mikrofon aracılığıyla alınan sesler 16 kHz örnekleme hızında, tek kanallı olarak işlenmektedir.

Normal durumda yeşil ekran, tahliye alarmı algılandığında kırmızı ekran ve yazılı uyarı gösterilmektedir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Prototipin fiilen test edildiği ortam:

- T3 Gemstone OS Minimal v2026.3
- Ubuntu 22.04.5
- ARM64
- Linux 6.12.24-ti
- Python 3.10

Gerekli Python kütüphaneleri requirements.txt, sistem paketleri apt.txt dosyasında belirtilmiştir.

Depoyu indirme:

```bash
git clone https://github.com/sabanerkan/challenge-01.git
cd challenge-01
```

Takım klasörünü kontrol etme:

```bash
python3 olcum/kontrol.py --takim cift-cekirdek
```

Otomatik kurulum ve değerlendirme:

```bash
sudo python3 olcum/calistir.py --takim cift-cekirdek
```

Bağımlılıklar kurulduktan sonra, grafik masaüstü ortamında uygulamayı çalıştırma:

```bash
cd takimlar/cift-cekirdek
python3 src/alarm_gemstone.py
```

Model dosyaları yerel olarak kullanılmaktadır. Çıkarım sırasında internet bağlantısı gerekmemektedir.

Gemstone O1 üzerindeki prototipin internet bağlantısı kesilerek çevrim dışı çalışması doğrulanmıştır.

## Model

- **Mimari:** YAMNet ve lojistik regresyon tabanlı özel ses sınıflandırma modeli.
- **Model biçimi:** TensorFlow SavedModel ve Joblib PKL.
- **Model dosyaları:** model/ klasöründe bulunmaktadır.
- **Görev türü:** İkili ses sınıflandırma ve gerçek zamanlı alarm algılama.
- **Giriş:** 16 kHz, mono ses.
- **Sınıflar:** Alarm (1), Normal (0).
- **Başarım metriği ve gerekçesi:** F1 skoru. Alarmın kaçırılması ve yanlış alarm üretilmesi birlikte değerlendirilmek istendiğinden F1 skoru tercih edilmiştir.

### Eğitim verisi

Başlangıçta 66 ses kaydı toplanmıştır. SHA256 kontrolü ile 5 tekrar kayıt çıkarılmış ve 61 farklı kayıt elde edilmiştir.

İki ses dosyasının okunamaması nedeniyle 59 kayıt eğitim ve ön test sürecinde kullanılabilmiştir.

- Eğitim: 44 kayıt
- Ön test: 15 kayıt
- Ön test alarm sınıfı: 8 kayıt
- Ön test normal sınıfı: 7 kayıt

Sesler Freesound, Pixabay, YouTube ve özgün mikrofon kayıtlarından elde edilmiştir. Üçüncü taraf eğitim kayıtlarının lisansları topluca doğrulanmadığından bu kayıtlar depoda yeniden dağıtılmamaktadır.

### Test verisi

Jüri değerlendirmesi için eğitim verilerinden ayrı olarak dört yeni ses kaydı seçilmiştir.

- Alarm: 2 kayıt
- Normal: 2 kayıt
- Toplam: 4 kayıt
- Dosya biçimleri: WAV, MP3 ve FLAC

Test kayıtları Freesound üzerinden temin edilmiştir. Kaynak ve lisans bilgileri [test-seti/README.md](test-seti/README.md) dosyasında bulunmaktadır.

### Eğitim süreci

YAMNet kullanılarak ses kayıtlarından öznitelikler çıkarılmıştır. Bu öznitelikler lojistik regresyon modeliyle sınıflandırılmıştır.

Eğitim bilgisayar üzerinde gerçekleştirilmiştir.

- Test oranı: %25
- Random state: 42
- Maksimum iterasyon: 1000
- Sınıf ağırlıklandırması: Balanced

Eğitim sürecine ilişkin dosyalar training/ klasöründe bulunmaktadır.

### Gerçek zamanlı alarm algılama

Uygulama iki saniyelik ses pencereleri üzerinden çalışmaktadır.

YAMNet yangın alarmı sınıfları ile özel sınıflandırma modelinin sonuçları birlikte değerlendirilmektedir.

- YAMNet alarm eşiği: 0.30
- Özel model eşiği: 0.80
- Ardışık doğrulama: 3
- Sessizlik eşiği: 0.90

Sessizlik kontrolü ve ardışık doğrulama mekanizmasıyla yanlış alarm oluşumunun azaltılması hedeflenmiştir.

### Hızlandırıcıya derleme

TIDL hızlandırıcısına yönelik derleme gerçekleştirilmemiştir.

### Hızlandırıcıda / CPU'da çalışan kısım

YAMNet çıkarımı, özel sınıflandırma modeli, ses işleme ve görsel arayüz Gemstone O1 üzerinde CPU kullanılarak çalışmaktadır.

### Hazır model kullanıldıysa

YAMNet hazır ses sınıflandırma modeli kullanılmıştır.

- Kaynak: https://tfhub.dev/google/yamnet/1
- Lisans: Apache 2.0

YAMNet öznitelikleri kullanılarak projeye özel lojistik regresyon modeli eğitilmiştir.

## Sonuçlar

Bilgisayar üzerinde gerçekleştirilen 15 kayıtlık ön testte aşağıdaki sonuçlar elde edilmiştir.

| Ölçüm | Değer |
|---|---|
| Ön test kayıt sayısı | 15 |
| Doğru sınıflandırma | 15 |
| Ön test doğruluğu | %100 |
| Ön test F1 skoru | 1.00 |
| Gemstone O1 çevrim dışı çalışma | Doğrulandı |
| Gemstone O1 gerçek zamanlı alarm algılama | Gözlemlendi |
| İki saniyelik ses kaydı alma süresi | 2.016 saniye |
| Isınmış YAMNet örnek çıkarım süresi | Yaklaşık 185 ms |
| Jüri test seti F1 skoru | Henüz ölçülmedi |
| FPS | Ölçülmedi |
| Uçtan uca ortalama / p95 gecikme | Ölçülmedi |

185 ms değeri, örnek YAMNet çıkarım ölçümüdür; sistemin uçtan uca alarm tepki süresi değildir.

Bilgisayardaki ön test sonucu, Gemstone O1 üzerinde bağımsız jüri test sonucu olarak sunulmamaktadır.

Jüri değerlendirmesi için degerlendir.sh ve src/degerlendir.py dosyaları hazırlanmıştır. Bu betikler test kayıtları üzerinden özel sınıflandırma modelinin F1 skorunu hesaplamak ve sonuc.json dosyasını oluşturmak üzere tasarlanmıştır. Otomatik değerlendirme süreci henüz Gemstone O1 üzerinde uçtan uca doğrulanmamıştır.

Bazı tiz müzik ve kapı zili seslerinde yanlış alarm oluşabildiği, düşük seviyeli alarm seslerinde ise algılama güçlüğü yaşanabildiği gözlemlenmiştir.

Gelecekte daha kapsamlı veri setleri, farklı ortam koşulları ve titreşimli giyilebilir bildirim sistemleriyle prototipin geliştirilmesi hedeflenmektedir.

## Demo videosu

[Gemstone O1 – Sessiz Hayatlar Canlı Çalışma Videosu](https://youtu.be/cIzncwcz9hU)

Videoda Gemstone O1 üzerinde çalışan alarm algılama sistemi ve görsel uyarı mekanizması gösterilmektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

Yarışma sürecinde:

- Ses veri seti oluşturulmuştur.
- Projeye özel sınıflandırma modeli eğitilmiştir.
- Model Gemstone O1 platformuna taşınmıştır.
- Çevrim dışı çıkarım gerçekleştirilmiştir.
- Gerçek zamanlı mikrofon işleme sistemi geliştirilmiştir.
- Görsel tahliye uyarı arayüzü hazırlanmıştır.
- Jüri test seti ve otomatik değerlendirme betikleri oluşturulmuştur.

## Kullanılan yapay zekâ araçları

ChatGPT; yazılım geliştirme, hata ayıklama, model eğitimi, Linux kurulumu, teknik dokümantasyon ve değerlendirme betiklerinin hazırlanması süreçlerinde yardımcı araç olarak kullanılmıştır.

## Takım ve lisans

- **Takım:** Çift Çekirdek
- **Takım Kaptanı:** @sabanerkan
- **Üyeler:** İki yetişkin takım üyesi; ikinci üyenin GitHub kullanıcı adı henüz eklenmemiştir.
- **Danışman:** Yok.
- **Kurum:** Manisa Bilim ve Sanat Merkezi
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.

### Üçüncü taraf model, veri seti ve kütüphaneler

| Bileşen | Lisans |
|---|---|
| YAMNet | Apache 2.0 |
| TensorFlow | Apache 2.0 |
| TensorFlow Hub | Apache 2.0 |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| sc
