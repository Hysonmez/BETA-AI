# TERMO-GÖZ | Adaptive Edge Intelligence

T3 Gemstone O1 üzerinde çalışan, gerçek zamanlı sıcaklık ve nem ölçümlerinden çevrim içi öğrenme yoluyla gelecekteki sıcaklığı tahmin eden, termal değişimleri izleyen ve internet bağlantısı gerektirmeyen adaptif uç yapay zekâ sistemi.

## Problem ve kullanım senaryosu

Elektronik sistemlerde sıcaklık değişimlerinin izlenmesi, ekipmanların çalışma koşullarının değerlendirilmesi ve olası termal risklerin erken fark edilmesi açısından önemlidir. Geleneksel eşik tabanlı izleme sistemleri çoğunlukla mevcut ölçümleri değerlendirirken TERMO-GÖZ, gelecekteki sıcaklığı tahmin etmeyi amaçlamaktadır.

Sistem, sıcaklık ve bağıl nem ölçümlerini kullanarak 30 saniye ileriye yönelik tahmin üretmektedir. Değişen çevresel koşullara uyum sağlamak amacıyla çevrim içi öğrenme ve adaptif model birleştirme yöntemleri kullanılmaktadır.

Projenin temel özellikleri:

- Gerçek zamanlı sıcaklık ve nem ölçümü.
- 30 saniye ileri sıcaklık tahmini.
- Çevrim içi NLMS öğrenme algoritması.
- Dinamik model ağırlıklandırma.
- Referans modele otomatik geri dönüş mekanizması.
- Ampirik tahmin belirsizliği hesaplama.
- Tahmin hatası tabanlı anomali ve dağılım değişimi tespiti.
- Çiğ noktası, çiğ noktası farkı ve sıcaklık değişim hızı hesaplama.
- Yerel web tabanlı görsel kontrol paneli.
- Harici bulut hizmeti gerektirmeyen çıkarım mimarisi.

Uygulamanın uç cihaz üzerinde çalışması, ağ bağlantısına olan bağımlılığı azaltmakta ve ölçümlerin harici bir sunucuya gönderilmesini gerektirmemektedir.

Proje deneysel bir termal izleme prototipidir. Endüstriyel güvenlik sistemi veya sertifikalı arıza tespit cihazı olarak doğrulanmamıştır.

### V4.2 sistem güvenilirliği geliştirmeleri

- Öğrenilmiş NLMS ağırlıklarının ve adaptif hata değerlerinin JSON dosyasında saklanması.
- Önceki model parametrelerinin isteğe bağlı geri yüklenmesi.
- Her 30 ölçümde otomatik model kaydı.
- Geçersiz sıcaklık ve nem ölçümlerinin filtrelenmesi.
- Örnekleme zamanlamasının kontrol edilmesi.
- Veri kesintisinde bekleyen tahminlerin ve ölçüm penceresinin temizlenmesi.
- CPU kullanımının, RAM tüketiminin ve tepe bellek kullanımının raporlanması.

Kalıcı öğrenme özelliği isteğe bağlıdır. Otomatik jüri değerlendirmesi başlangıç model parametreleriyle gerçekleştirilir.

## Donanım düzeneği

| Bileşen | Açıklama |
|---|---|
| Geliştirme kartı | T3 Gemstone O1 |
| Sensör | HDC2010 |
| Sensör bağlantısı | Kart üzerindeki sıcaklık ve nem sensörü |
| Veri erişimi | Linux IIO / sysfs |
| Örnekleme aralığı | 2 saniye |
| Girdi | Sıcaklık ve bağıl nem |
| İşlem birimi | CPU |

Sensör verileri Linux IIO arayüzü üzerinden okunmaktadır. Ham sensör değerleri, ilgili ölçek ve ofset parametreleri kullanılarak fiziksel ölçüm birimlerine dönüştürülmektedir.

**Sistem mimarisi**

HDC2010 → Sensör verisi okuma → Özellik çıkarımı → Adaptif tahmin motoru → Termal analiz → CSV kayıtları → Yerel kontrol paneli

V4.2 sürümü, T3 Gemstone O1-09 geliştirme kartı üzerinde gerçek HDC2010 sensör verileriyle test edilmiştir. Yaklaşık 20 dakika süren donanım testinde 600 geçerli sıcaklık ve nem ölçümü kaydedilmiştir. Tahmin ve çevrim içi öğrenme işlemleri kart üzerinde gerçekleştirilmiştir. Donanım testinin sonuçları Sonuçlar bölümünde sunulmuştur.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Uygulama Python standart kütüphanelerini kullanmaktadır. Model parametreleri yerel JSON dosyasından yüklenmektedir. Harici model indirme veya bulut tabanlı çıkarım hizmeti kullanılmamaktadır.

Repo kök dizininden canlı uygulamayı çalıştırmak için:

```bash
python3 takimlar/mervatech/src/canli_tahmin.py \
    --samples 600 \
    --output termogoz_live.csv
```

600 örneklik ölçüm oturumu yaklaşık 20 dakika sürmektedir.

Yerel kontrol panelini ayrı bir terminalde başlatmak için:

```bash
python3 takimlar/mervatech/src/dashboard.py \
    --csv termogoz_live.csv \
    --port 8080
```

Kontrol paneli yerel tarayıcı üzerinden `http://127.0.0.1:8080/` adresinde görüntülenebilir. Uzak erişimde uygun bağlantı yönlendirmesi gerekebilir.

Otomatik değerlendirme:

```bash
sudo python3 olcum/calistir.py --takim mervatech
```

Dosya yapısının kontrol edilmesi:

```bash
python3 olcum/kontrol.py --takim mervatech
```

## Model

**Mimari:** Online NLMS Adaptive Ensemble.

Sistem üç farklı tahmin yaklaşımını birleştirmektedir:

1. Persistence: Mevcut sıcaklığın gelecekte korunacağını varsayan referans model.
2. Trend: Geçmiş sıcaklık değişiminden hareketle ileriye yönelik doğrusal tahmin.
3. Online NLMS: Gerçekleşen ölçümler üzerinden ağırlıklarını güncelleyen çevrim içi öğrenme modeli.

Her modelin geçmiş mutlak tahmin hatası üstel ağırlıklı hareketli ortalama ile takip edilmektedir. Model ağırlıkları hata değerlerinin tersine dayalı olarak dinamik biçimde hesaplanmaktadır.

Adaptif birleşik modelin yakın geçmişteki tahmin hatası referans modelin hata değerinin 1,10 katını aşarsa sistem referans tahmine geçmektedir. Adaptif model arka planda öğrenmeye devam etmektedir.

**Model biçimi:** JSON başlangıç parametreleri ve Python tabanlı çevrim içi öğrenme mimarisi.

**Model dosyaları:** `model/thermal_model.json`

**Görev türü:** Zaman serisi regresyonu, sıcaklık tahmini ve termal değişim izleme.

**Başarım metriği ve gerekçesi:** Ortalama Mutlak Hata (MAE). Tahmin hatasını doğrudan santigrat derece cinsinden ifade ettiği için tercih edilmiştir.

**Eğitim verisi:** Harici eğitim veri seti kullanılmamaktadır. Model sıfır başlangıç ağırlıklarıyla çalışmakta ve gerçekleşen sıcaklık ölçümlerinden çevrim içi olarak öğrenmektedir.

**Test verisi:** Geliştirme aşamasında sentetik zaman serileri kullanılmıştır. Jüri değerlendirmesi için gerçek HDC2010 ölçümlerinden oluşan zaman damgalı CSV test setinin hazırlanması devam etmektedir.

**Eğitim süreci:** Önceden tamamlanmış bir çevrim dışı eğitim süreci bulunmamaktadır. Tahminler, ilgili gelecekteki ölçüm gerçekleştiğinde değerlendirilmekte ve model parametreleri güncellenmektedir. Gelecekteki ölçümler önceden modele verilmemektedir.

| Model parametresi | Değer |
|---|---:|
| Örnekleme aralığı | 2 saniye |
| Girdi penceresi | 30 örnek |
| Özellik sayısı | 10 |
| Tahmin ufku | 15 örnek / 30 saniye |
| NLMS öğrenme hızı | 0,05 |
| Adaptif hata güncelleme katsayısı | 0,15 |
| Performans denetim penceresi | 30 tahmin |
| Referansa dönüş hata oranı | 1,10 |

**Hızlandırıcıya derleme:** Uygulanmamıştır.

**Hızlandırıcıda / CPU'da çalışan kısım:** Özellik çıkarımı, tahmin, çevrim içi öğrenme, termal analiz ve veri kaydı CPU üzerinde gerçekleştirilmektedir.

**Hazır model kullanıldıysa:** Üçüncü taraf hazır model kullanılmamıştır.

## Sonuçlar

### Yerel geliştirme ve sentetik doğrulama

V4.2 algoritması, 600 örnekten oluşan sentetik periyodik sıcaklık serisi üzerinde değerlendirilmiştir.

| Metrik | Değer |
|---|---:|
| TERMO-GÖZ MAE | 0,271712 °C |
| Persistence MAE | 0,316138 °C |
| Adaptif birleşik model MAE | 0,244829 °C |
| Referansa göre iyileşme | %14,05 |
| Ortalama işlem gecikmesi | 0,899 ms |
| p95 işlem gecikmesi | 1,112 ms |
| Değerlendirilen tahmin | 556 |
| Ampirik aralık kapsama oranı | %85,55 |
| Referansa dönüş sayısı | 174 |

Bu sonuçlar yerel geliştirme bilgisayarında sentetik verilerle elde edilmiştir. O1 donanım performansı olarak değerlendirilmemelidir.

Farklı sentetik senaryolarda yapılan deneylerde modelin başarımının sıcaklık değişiminin karakterine bağlı olduğu gözlemlenmiştir. Adaptif yaklaşımın bütün koşullarda referans modelden daha başarılı olması garanti edilmemektedir.

### V4.2 yazılım doğrulama testleri

| Test | Sonuç |
|---|---|
| Kalıcı model parametreleri | 7/7 başarılı |
| Sensör veri doğrulama | 8/8 başarılı |
| Bütünleşik uygulama testi | Başarılı |
| Tahmin regresyon testi | Başarılı |
| Python sözdizimi kontrolü | Başarılı |

Bütünleşik testte 150 yapay ölçüm kullanılmış, kasıtlı olarak oluşturulan bir geçersiz ölçüm reddedilmiş ve 149 geçerli ölçüm kaydedilmiştir.

Bu testler yerel yazılım doğrulamasıdır. Gerçek donanım güvenilirliği veya endüstriyel arıza tespit başarımı anlamına gelmemektedir.

### O1 donanım değerlendirmesi

TERMO-GÖZ V4.2, T3 Gemstone O1-09 geliştirme kartı üzerinde uzaktan erişim yoluyla gerçek HDC2010 sıcaklık ve nem ölçümleri kullanılarak test edilmiştir.

Yaklaşık 20 dakika süren ölçüm oturumunda tahmin, çevrim içi öğrenme, adaptif model ağırlıklandırma ve termal analiz işlemleri kartın CPU biriminde gerçekleştirilmiştir. Harici bulut tabanlı çıkarım hizmeti kullanılmamıştır.

| Metrik | Sonuç |
|---|---:|
| Toplam sensör ölçümü | 600 |
| Değerlendirilen tahmin | 556 |
| Tahmin ufku | 30 saniye |
| TERMO-GÖZ MAE | 0,07982 °C |
| Persistence MAE | 0,08378 °C |
| Adaptif birleşik model MAE | 0,07903 °C |
| RMSE | 0,10873 °C |
| Referansa göre iyileşme | %4,73 |
| Adaptif tahmin sayısı | 321 |
| Referans modele dönüş sayısı | 250 |
| Başlangıç ölçümü | 29 |
| RAM kullanımı | 15,31 MB |
| Tepe RAM kullanımı | 15,31 MB |
| Ortalama süreç CPU kullanımı | %0,489 |
| Geçerli sensör verisi oranı | %100 |
| Reddedilen sensör ölçümü | 0 |
| Zamanlama hatası | 0 |
| Toplam çalışma süresi | 1198,019 saniye |

Ölçüm oturumunda algoritma 15 anomali ve 63 dağılım değişimi işareti üretmiştir. Bu işaretler doğrulanmış fiziksel arıza etiketlerine dayanmadığından arıza tespit doğruluğu olarak değerlendirilmemelidir.

Sonuçlar, sistemin gerçek sensör verileriyle düşük kaynak tüketimi altında çalışabildiğini ve bu ölçüm oturumunda referans modele kıyasla tahmin hatasını azaltabildiğini göstermektedir.

### Kontrollü sentetik termal risk senaryosu

Sistemin yükselen ve düşen sıcaklık koşullarındaki davranışını incelemek amacıyla yerel bilgisayarda 240 ölçümden oluşan sentetik bir sıcaklık senaryosu uygulanmıştır.

| Metrik | Sonuç |
|---|---:|
| Toplam sentetik ölçüm | 240 |
| Değerlendirilen tahmin | 196 |
| TERMO-GÖZ MAE | 1,32182 °C |
| Persistence MAE | 1,75387 °C |
| Referansa göre iyileşme | %24,63 |
| Erken sıcaklık uyarısı | 24 saniye |
| Ortalama işlem gecikmesi | 0,412 ms |
| P95 işlem gecikmesi | 0,529 ms |
| Belirsizlik aralığı kapsaması | %82,24 |
| Referans modele dönüş sayısı | 26 |

Sentetik senaryoda sistem, sıcaklığın 45 °C eşiğine ulaşmasından nominal olarak 24 saniye önce tahmine dayalı sıcaklık uyarısı üretmiştir.

Otomatik değerlendirme kodu aynı veri seti üzerinde çalıştırılmış ve tahmin hatası sonuçları yeniden elde edilmiştir.

### Sınırlılıklar

- Gerçek donanım sonuçları tek bir ölçüm oturumuna dayanmaktadır.
- Sentetik erken uyarı sonuçları gerçek endüstriyel arıza performansı olarak yorumlanmamalıdır.
- Adaptif birleşik model, gerçekleştirilen deneylerde referansa dönüş mekanizması içeren nihai modelden daha düşük hata üretmiştir. Bu mekanizmanın farklı çalışma koşullarında iyileştirilmesi gerekmektedir.
- Belirsizlik aralığının hedeflenen %90 kapsama oranına her senaryoda ulaşılamamıştır.
- FPS, zaman serisi tahmini gerçekleştiren bu uygulamanın temel performans metriği değildir.
- Donanım hızlandırıcısı kullanılmamıştır.

## Demo videosu

TermoGöz V4.2 sisteminin T3 Gemstone O1 üzerinde gerçekleştirilen canlı donanım demosu:

https://youtu.be/uwoTFPE86WY

Video süresi: 74 saniye.

Videoda gerçek zamanlı sensör ölçümleri, adaptif sıcaklık tahmini ve görsel kontrol paneli gösterilmektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

Projenin katkısı, çevrim içi sıcaklık tahmini, dinamik model birleştirme, performansa dayalı referans modele geçiş, ampirik belirsizlik hesaplama ve fizik tabanlı termal göstergelerin düşük kaynak gereksinimli bir uç cihaz uygulamasında bir araya getirilmesidir.

Geliştirme sürecinde algoritma farklı sentetik sıcaklık senaryoları üzerinde test edilmiş, tahmin performansı referans modelle karşılaştırılmış ve yerel görsel kontrol paneli geliştirilmiştir.

## Kullanılan yapay zekâ araçları

OpenAI ChatGPT; proje mimarisinin geliştirilmesi, algoritma tasarımı, Python ve web arayüzü kodlarının oluşturulması, hata ayıklama, performans değerlendirme yöntemlerinin belirlenmesi ve teknik dokümantasyon hazırlanması süreçlerinde kullanılmıştır.

Uygulamanın çalışma aşamasında ChatGPT veya başka bir harici yapay zekâ hizmeti kullanılmamaktadır.

## Takım ve lisans

- **Takım:** mervatech
- **Takım Kaptanı:** mervetemizler
- **Üyeler:** Bireysel katılım.
- **Danışman:** Yok.
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Harici hazır model veya üçüncü taraf veri seti kullanılmamıştır. Uygulama Python standart kütüphaneleri ile geliştirilmiştir. Görsel kontrol paneli harici JavaScript veya CSS kütüphanesi kullanmamaktadır.
