[# Sessiz Hayatlar

**Sessiz hayatlar, güvenli yarınlar.**

T3 Gemstone O1 üzerinde çevrim dışı çalışan, tahliye alarmlarını yapay zekâ ile algılayan ve işitme engelli bireylere görsel uyarı sağlayan akıllı güvenlik sistemi.

**Takım:** Çift Çekirdek

**Kurum:** Manisa Bilim ve Sanat Merkezi

## Problem ve kullanım senaryosu

Fabrika, okul ve diğer çalışma ortamlarında kullanılan sesli tahliye alarmları, işitme engelli bireyler tarafından fark edilemeyebilir. Bu durum acil tahliye sırasında önemli bir güvenlik riski oluşturmaktadır.

Projenin çıkış noktası, Manisa'daki bir sanayi kuruluşunun Ar-Ge biriminde çalışan bir tanıdığımızın aktardığı tahliye tatbikatı deneyimidir. Tatbikat sırasında işitme engelli bir çalışanın sesli tahliye alarmını fark edememesi, erişilebilir acil durum bildirim sistemlerine duyulan ihtiyacı ortaya koymuştur.

Bu olaydan hareketle, işitme engelli bireylerin sesli tahliye alarmlarından haberdar olmasını sağlayacak yapay zekâ destekli bir sistem geliştirilmiştir.

Sessiz Hayatlar, ortam seslerini sürekli analiz ederek tahliye alarmını diğer seslerden ayırt etmekte ve alarm algılandığında ekran üzerinden belirgin bir görsel uyarı üretmektedir.

Sistemin uçta çalışması sayesinde:

- İnternet bağlantısına ihtiyaç duyulmaz.
- Ortam seslerinin buluta gönderilmesi gerekmez.
- Bağlantı kesintilerinde sistem çalışmaya devam eder.
- Ses verileri yerel olarak işlenir.
- İşitme engelli bireyler için erişilebilir bir uyarı mekanizması sağlanır.

Prototip, mevcut sertifikalı yangın ve tahliye sistemlerinin yerine geçmek için değil, onları desteklemek amacıyla geliştirilmiştir.

## Donanım düzeneği

- T3 Gemstone O1 geliştirme kartı
- USB kamera üzerindeki mikrofon
- HDMI bağlantılı ekran
- MicroSD kart
- Güç adaptörü

Mikrofon aracılığıyla alınan sesler 16 kHz örnekleme hızında, tek kanallı olarak işlenmektedir.

Normal durumda yeşil ekran, tahliye alarmı algılandığında kırmızı ekran ve yazılı uyarı gösterilmektedir.

### Prototip fotoğrafları

**Gemstone O1 geliştirme kartı**

![Gemstone O1](docs/gemstone_o1.jpg)

**Alarm algılama deney düzeneği**

![Deney düzeneği](docs/duzenek.jpg)

Donanım ve demo belgelerine [docs/README.md](docs/README.md) üzerinden ulaşılabilir.

## Kurulum ve çalıştırma

Referans ortam:

- T3 Gemstone OS Minimal v2026.1
- Ubuntu 22.04
- t3-gem-o1-edgeai 11.0

Prototipin test edildiği ortam:

- T3 Gemstone OS Minimal v2026.3
- Ubuntu 22.04.5
- ARM64
- Linux 6.12.24-ti
- Python 3.10

Gerekli Python kütüphaneleri requirements.txt, sistem paketleri ve sürümleri apt.txt dosyasında belirtilmiştir.

### Depoyu indirme

```bash
git clone https://github.com/sabanerkan/challenge-01.git
cd challenge-01
```

### Takım klasörünü kontrol etme

```bash
python3 olcum/kontrol.py --takim cift-cekirdek
```

### Otomatik kurulum ve değerlendirme

```bash
sudo python3 olcum/calistir.py --takim cift-cekirdek
```

### Görsel uygulamayı çalıştırma

Bağımlılıklar kurulduktan sonra grafik masaüstü ortamında:

```bash
cd takimlar/cift-cekirdek
python3 src/alarm_gemstone.py
```

Model dosyaları yerel olarak kullanılmaktadır. Çıkarım sırasında internet bağlantısı, harici sunucu veya bulut hizmeti gerekmemektedir.

Gemstone O1 üzerindeki prototipin internet bağlantısı kesilerek çevrim dışı çalışması başarıyla doğrulanmıştır.

## Model

- **Mimari:** YAMNet ve lojistik regresyon tabanlı özel ses sınıflandırma modeli.
- **Model biçimi:** TensorFlow SavedModel ve Joblib PKL.
- **Model dosyaları:** model/ klasöründe bulunmaktadır.
- **Görev türü:** İkili ses sınıflandırma ve gerçek zamanlı alarm algılama.
- **Giriş:** 16 kHz, mono ses.
- **Sınıflar:** Alarm (1), Normal (0).
- **Başarım metriği ve gerekçesi:** F1 skoru.

Alarmın kaçırılması ve yanlış alarm üretilmesi birlikte değerlendirilmek istendiğinden F1 skoru tercih edilmiştir.

### Eğitim verisi

Başlangıçta 66 ses kaydı toplanmıştır. SHA-256 kontrolü ile birebir aynı içeriğe sahip 5 tekrar kayıt çıkarılmış ve 61 farklı kayıt elde edilmiştir.

İki ses dosyasının okunamaması nedeniyle 59 kayıt eğitim ve ön değerlendirme sürecinde kullanılmıştır.

| Veri grubu | Kayıt sayısı |
|---|---:|
| Başlangıç veri seti | 66 |
| Tekrar kayıt | 5 |
| Farklı kayıt | 61 |
| Kullanılabilir kayıt | 59 |
| Eğitim | 44 |
| Ön değerlendirme | 15 |
| Ön değerlendirme alarm sınıfı | 8 |
| Ön değerlendirme normal sınıfı | 7 |

Sesler Freesound, Pixabay, YouTube ve özgün mikrofon kayıtlarından elde edilmiştir.

Veri setinde tahliye alarmları, sirenler, konuşmalar, müzik, günlük ortam sesleri ve sessizlik örnekleri bulunmaktadır.

Üçüncü taraf eğitim kayıtlarının lisansları topluca doğrulanmadığından bu kayıtlar depoda yeniden dağıtılmamaktadır.

### Test verisi

Yarışma değerlendirmesi için eğitim verilerinden bağımsız bir test veri seti hazırlanmıştır.

| Ses sınıfı | Kayıt sayısı |
|---|---:|
| Alarm | 2 |
| Normal | 2 |
| Toplam | 4 |

Test veri seti WAV, MP3 ve FLAC biçimindeki ses kayıtlarından oluşmaktadır.

Test kayıtları Freesound üzerinden temin edilmiştir. Kaynak, lisans ve sınıflandırma bilgileri [test-seti/README.md](test-seti/README.md) dosyasında bulunmaktadır.

### Eğitim süreci

YAMNet kullanılarak ses kayıtlarından öznitelikler çıkarılmıştır. Bu öznitelikler lojistik regresyon modeliyle sınıflandırılmıştır.

Eğitim ve ön değerlendirme grupları kayıt bazında ayrılmıştır.

- Test oranı: %25
- Random state: 42
- Maksimum iterasyon: 1000
- Sınıf ağırlıklandırması: Balanced

Eğitim sürecine ilişkin dosyalar training/ klasöründe bulunmaktadır.

### Gerçek zamanlı alarm algılama

Uygulama iki saniyelik ses pencereleri üzerinden çalışmaktadır.

YAMNet yangın alarmı sınıfları ile projeye özel sınıflandırma modelinin sonuçları birlikte değerlendirilmektedir.

| Parametre | Değer |
|---|---:|
| Ses örnekleme hızı | 16000 Hz |
| Ses kanalı | 1 |
| Analiz penceresi | 2 saniye |
| YAMNet alarm eşiği | 0.30 |
| Özel model eşiği | 0.80 |
| Ardışık doğrulama | 3 |
| Sessizlik eşiği | 0.90 |

Sessizlik kontrolü ve ardışık doğrulama mekanizmasıyla yanlış alarm oluşumunun azaltılması hedeflenmiştir.

### Sistem çalışma akışı

1. Mikrofon aracılığıyla ortam sesi alınır.
2. Ses verisi 16 kHz mono biçiminde işlenir.
3. YAMNet ile ses öznitelikleri çıkarılır.
4. Projeye özel lojistik regresyon modeli ile alarm olasılığı hesaplanır.
5. Alarm eşikleri ve doğrulama mekanizmaları değerlendirilir.
6. Alarm algılandığında kırmızı görsel uyarı ekranı etkinleştirilir.
7. Sistem ortam seslerini analiz etmeye devam eder.

### Hızlandırıcıya derleme

TIDL hızlandırıcısına yönelik derleme gerçekleştirilmemiştir. Mevcut prototip CPU tabanlı yerel çıkarım mimarisiyle çalışmaktadır.

### Hızlandırıcıda / CPU'da çalışan kısım

YAMNet çıkarımı, özel sınıflandırma modeli, ses işleme ve görsel arayüz Gemstone O1 üzerinde CPU kullanılarak çalışmaktadır.

Bütün canlı çıkarım işlemleri Gemstone O1 üzerinde gerçekleştirilmektedir.

### Hazır model kullanıldıysa

Google YAMNet hazır ses sınıflandırma modeli kullanılmıştır.

- Model: Google YAMNet
- Mimari: MobileNet
- Sürüm: TensorFlow 2, Version 1
- Lisans: Apache 2.0
- Kaynak: https://www.kaggle.com/models/google/yamnet/tensorFlow2/yamnet/1
- Orijinal kaynak: https://tfhub.dev/google/yamnet/1

YAMNet modeli değiştirilmeden kullanılmıştır.

YAMNet öznitelikleri kullanılarak tahliye alarmlarını normal ortam seslerinden ayırmak üzere projeye özel lojistik regresyon modeli eğitilmiştir.

Model dosyaları ve ilgili lisans metni model/ klasöründe bulunmaktadır.

## Sonuçlar

### Model eğitim ve ön değerlendirme sonuçları

Eğitim verilerinden ayrılan 15 kayıtlık ön değerlendirme grubunda aşağıdaki sonuçlar elde edilmiştir.

| Başarım göstergesi | Sonuç |
|---|---:|
| Değerlendirme kayıt sayısı | 15 |
| Alarm sınıfı | 8 |
| Normal sınıfı | 7 |
| Doğru sınıflandırma | 15/15 |
| Sınıflandırma doğruluğu | %100 |
| F1 skoru | 1.00 |

Elde edilen sonuçlar, modelin ön değerlendirme veri setindeki alarm ve normal ortam seslerini başarıyla ayırt edebildiğini göstermektedir.

### Gemstone O1 donanım ve uygulama testleri

| Test veya ölçüm | Sonuç |
|---|---|
| Modelin Gemstone O1 üzerinde çalışması | Başarılı |
| USB mikrofon üzerinden ses alınması | Başarılı |
| Gerçek zamanlı alarm algılama | Başarılı |
| Görsel tahliye uyarısı | Başarılı |
| Çevrim dışı çalışma | Başarılı |
| Yerel yapay zekâ çıkarımı | Başarılı |
| İki saniyelik ses kaydı alma süresi | 2.016 saniye |
| Isınmış YAMNet örnek çıkarım süresi | Yaklaşık 185 ms |

185 ms değeri YAMNet örnek çıkarım süresidir. Sistemin uçtan uca alarm tepki süresini ifade etmemektedir.

Gemstone O1 üzerinde gerçekleştirilen canlı uygulama testlerinde mikrofon aracılığıyla alınan alarm seslerinin algılanması ve görsel tahliye uyarısının oluşturulması başarıyla gerçekleştirilmiştir.

İnternet bağlantısı kesilerek sistemin tamamen çevrim dışı çalışabildiği doğrulanmıştır.

### Otomatik değerlendirme

Yarışmanın bağımsız değerlendirme sürecinde kullanılmak üzere aşağıdaki dosyalar hazırlanmıştır:

- degerlendir.sh
- src/degerlendir.py
- test-seti/

Değerlendirme betikleri, test kayıtlarını işleyerek özel sınıflandırma modelinin F1 skorunu hesaplamak ve sonucu yarışmanın belirlediği sonuc.json biçiminde üretmek üzere hazırlanmıştır.

Model ön değerlendirme sonuçları ile yarışmanın bağımsız değerlendirme sonuçları ayrı değerlendirme süreçleridir.

### GitHub uygunluk kontrolü

Takım klasörü, yarışmanın resmî GitHub uygunluk kontrolü kullanılarak denetlenmiştir.

| Kontrol | Sonuç |
|---|---|
| Yapısal uygunluk kontrolü | Başarılı |
| Hata sayısı | 0 |
| Uyarı sayısı | 0 |

[GitHub Actions kontrol sonucu](https://github.com/sabanerkan/challenge-01/actions/runs/50628298133)

Bu kontrol, proje dosyalarının yarışma deposunun yapısal gereksinimlerine uygunluğunu göstermektedir.

### Geliştirme alanları

Bazı tiz müzik ve kapı zili seslerinde yanlış alarm oluşabildiği, düşük seviyeli alarm seslerinde ise algılama güçlüğü yaşanabildiği gözlemlenmiştir.

Gelecekte sistemin aşağıdaki özelliklerle geliştirilmesi hedeflenmektedir:

- Daha geniş ve çeşitli ses veri setleri.
- Farklı endüstriyel ortamlarda testler.
- Farklı tahliye alarmı türlerinin sınıflandırılması.
- Titreşimli akıllı bileklik ve saat entegrasyonu.
- Kablosuz yerel uyarı sistemleri.
- TIDL donanım hızlandırıcısı optimizasyonu.
- Uçtan uca tepki süresinin iyileştirilmesi.

Akıllı saat ve bileklik entegrasyonu gelecek geliştirme aşamalarının kapsamındadır.

## Demo videosu

[Gemstone O1 – Sessiz Hayatlar Canlı Çalışma Videosu](https://youtu.be/cIzncwcz9hU)

Videoda Gemstone O1 üzerinde çalışan yapay zekâ destekli alarm algılama sistemi ve görsel tahliye uyarı mekanizması gösterilmektedir.

## Bu yarışmadaki katkı

Sessiz Hayatlar projesi T3 Gemstone Challenge Edge AI yarışması için geliştirilmiştir.

Yarışma kapsamında:

- Tahliye alarmı algılamaya yönelik ses veri seti oluşturulmuştur.
- Veri tekrarları SHA-256 yöntemiyle kontrol edilmiştir.
- Projeye özel ikili ses sınıflandırma modeli eğitilmiştir.
- YAMNet ile özel sınıflandırıcı birlikte çalışan bir yapıya dönüştürülmüştür.
- Model Gemstone O1 platformuna taşınmıştır.
- Çevrim dışı yapay zekâ çıkarımı gerçekleştirilmiştir.
- Gerçek zamanlı mikrofon işleme sistemi geliştirilmiştir.
- Görsel tahliye uyarı arayüzü hazırlanmıştır.
- Sessizlik kontrolü ve ardışık doğrulama mekanizması geliştirilmiştir.
- Bağımsız değerlendirme veri seti hazırlanmıştır.
- Otomatik F1 değerlendirme betikleri oluşturulmuştur.
- Donanım testleri gerçekleştirilmiştir.
- Prototip fotoğrafları ve canlı çalışma videosu hazırlanmıştır.

Projenin temel katkısı, hazır bir ses sınıflandırma modelinin projeye özel bir sınıflandırıcıyla birleştirilerek Gemstone O1 üzerinde çalışan, çevrim dışı ve erişilebilir bir tahliye uyarı sistemine dönüştürülmesidir.

### Etik, güvenlik ve kişisel veriler

Sistem, ortam seslerini yerel olarak analiz etmekte ve çıkarım sırasında harici sunuculara göndermemektedir.

Paylaşılan bağımsız test kayıtlarının kaynak ve lisans bilgileri belgelenmiştir.

Geliştirilen sistem deneysel bir güvenlik prototipidir. Sertifikalı yangın, tahliye ve acil durum sistemlerinin yerine kullanılmak üzere tasarlanmamıştır.

## Kullanılan yapay zekâ araçları

OpenAI ChatGPT; proje planlama, yazılım geliştirme, hata ayıklama, model eğitimi, Linux kurulumu, model entegrasyonu, teknik dokümantasyon ve değerlendirme betiklerinin hazırlanması süreçlerinde yardımcı araç olarak kullanılmıştır.

## Takım ve lisans

- **Takım adı:** Çift Çekirdek
- **Proje adı:** Sessiz Hayatlar
- **Kurum:** Manisa Bilim ve Sanat Merkezi
- **İl:** Manisa
- **İlçe:** Şehzadeler
- **Takım yapısı:** İki yetişkin yarışmacı
- **Danışman:** Yok
- **Yarışma:** T3 Gemstone Challenge Edge AI

### Takım üyeleri

| Görev | GitHub | T3 Gemstone Community |
|---|---|---|
| Takım kaptanı | [@sabanerkan](https://github.com/sabanerkan) | [sabanerkan](https://community.t3gemstone.org/u/sabanerkan/summary) |
| Takım üyesi | [@sule1453](https://github.com/sule1453) | [sule1453](https://community.t3gemstone.org/u/sule1453/summary) |

### Takım üyeleri ve görev dağılımı

**Takım kaptanı – Teknoloji geliştirme (@sabanerkan)**

- Yazılım geliştirme
- Yapay zekâ modeli eğitimi ve entegrasyonu
- Gemstone O1 donanım ve yazılım kurulumu
- Sistem testleri
- Teknik dokümantasyon
- GitHub deposunun yönetimi
- Yarışma teslim işlemleri

**Takım üyesi – Proje tasarımı (@sule1453)**

- Problem ve ihtiyaç analizi
- Proje tasarımı ve araştırma
- Erişilebilirlik ve kullanıcı ihtiyaçlarının değerlendirilmesi
- Maliyet ve sürdürülebilirlik analizi
- Test süreçlerinin planlanması
- Proje dokümantasyonu

### Takım hakkında

Çift Çekirdek Takımı, 2024 yılında farklı mesleki deneyimlere ve ortak hedeflere sahip iki yetişkin tarafından kurulmuştur.

Takımımız; teknoloji, tasarım, eğitim, robotik, yazılım geliştirme, proje yönetimi ve erişilebilirlik alanlarındaki deneyimlerini birleştirerek insan odaklı, yenilikçi ve sürdürülebilir teknolojik çözümler geliştirmeyi amaçlamaktadır.

Deneyap Kart ve T3 Gemstone O1 gibi yerli teknoloji platformlarıyla özgün ürünler geliştirmek, yapay zekâ teknolojilerini toplumsal faydaya dönüştürmek ve yerli teknoloji ekosistemine katkı sağlamak takımımızın temel hedefleri arasındadır.

### Proje deposu ve yarışma teslimi

- Proje deposu: https://github.com/sabanerkan/challenge-01
- Takım klasörü: takimlar/cift-cekirdek
- Pull Request: https://github.com/t3gemstone/challenge-01/pull/47

### Proje lisansı

Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakınız.

### Üçüncü taraf model, veri seti ve kütüphaneler

| Bileşen | Lisans |
|---|---|
| YAMNet | Apache 2.0 |
| TensorFlow | Apache 2.0 |
| TensorFlow Hub | Apache 2.0 |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| scikit-learn | BSD-3-Clause |
| Joblib | BSD-3-Clause |
| librosa | ISC |
| sounddevice | MIT |
| Freesound test kayıtları | CC0, CC BY 3.0, CC BY 4.0 |

Test kayıtlarına ilişkin ayrıntılı kaynak ve lisans bilgileri [test-seti/README.md](test-seti/README.md) dosyasında bulunmaktadır.

---

**ÇİFT ÇEKİRDEK**

**Manisa Bilim ve Sanat Merkezi**

**Sessiz hayatlar, güvenli yarınlar.**
](https://github.com/sabanerkan/challenge-01/edit/main/takimlar/cift-cekirdek/README.md?utm_source=chatgpt.com)
