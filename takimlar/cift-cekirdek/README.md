# Sessiz Hayatlar

İşitme engelli bireyler için T3 Gemstone O1 üzerinde geliştirilen, yapay zekâ destekli tahliye alarmı algılama ve görsel uyarı sistemi.

**Takım: Çift Çekirdek**

**Kurum: Manisa Bilim ve Sanat Merkezi**

**Slogan: Sessiz hayatlar, güvenli yarınlar.**

## Problem ve kullanım senaryosu

Projemizin çıkış noktası, Manisa'daki bir sanayi kuruluşunun Ar-Ge biriminde çalışan bir tanıdığımızın bizimle paylaştığı bir olaydır.

Aktardığına göre, iş yerinde gerçekleştirilen bir tahliye tatbikatı sırasında işitme engelli bir çalışan, sesli tahliye alarmını fark edemediği için tatbikattan haberdar olmamış ve çalışmaya devam etmiştir.

Bir tatbikat sırasında yaşanan bu durumun gerçek bir acil durumda ne gibi sonuçlara yol açabileceğini düşündük.

Bu olaydan hareketle, işitme engelli bireylerin sesli tahliye alarmlarından haberdar olmasını sağlayacak yapay zekâ destekli bir sistem geliştirmeye karar verdik.

Sessiz Hayatlar projesi, ortam seslerini sürekli analiz ederek tahliye alarmını diğer seslerden ayırt etmekte ve alarm algılandığında ekranda belirgin bir görsel uyarı oluşturmaktadır.

Sistem T3 Gemstone O1 üzerinde yerel olarak çalışmaktadır. İnternet bağlantısına ihtiyaç duyulmadan ses analizi yapılmakta ve ortam sesleri harici sunuculara gönderilmemektedir.

Özellikle fabrikalarda, üretim tesislerinde ve endüstriyel çalışma ortamlarında işitme engelli bireylerin güvenliğine katkı sağlamak hedeflenmektedir.

Proje, mevcut acil durum sistemlerinin yerine geçmek için değil, bu sistemleri destekleyen erişilebilir bir güvenlik prototipi olarak geliştirilmiştir.

## Donanım düzeneği

- T3 Gemstone O1 geliştirme kartı
- USB kamera üzerinde bulunan mikrofon
- HDMI bağlantılı görsel uyarı ekranı
- MicroSD kart
- USB bağlantı birimleri
- Güç kaynağı

Ortam sesleri USB mikrofon aracılığıyla alınmakta, T3 Gemstone O1 üzerinde analiz edilmekte ve sonuçlar HDMI bağlantılı ekranda gösterilmektedir.

Sistem fiziksel donanım üzerinde kurulmuş ve canlı ortamda test edilmiştir.

## Kurulum ve çalıştırma

### Yarışmanın hedef referans ortamı

- T3 Gemstone OS Minimal v2026.1
- Ubuntu 22.04
- t3-gem-o1-edgeai 11.0

### Prototipin doğrulandığı gerçek çalışma ortamı

- T3 Gemstone O1
- T3 Gemstone OS Minimal v2026.3
- Ubuntu 22.04.5 LTS
- ARM64 / aarch64
- Linux kernel 6.12.24-ti
- MicroSD üzerinden başlatılan işletim sistemi
- Python sanal ortamı
- Xorg ve Tkinter grafik arayüzü

Uygulamanın kaynak kodu src/ klasöründe bulunmaktadır.

Gerekli Python kütüphaneleri requirements.txt, sistem paketleri ise apt.txt dosyasında belirtilmiştir.

Model dosyaları yerel olarak kullanılmaktadır.

### Kullanılan temel Python kütüphaneleri

- TensorFlow 2.15.1
- TensorFlow Hub 0.16.1
- tf-keras 2.15.1
- NumPy 1.26.4
- scikit-learn 1.5.2
- SciPy 1.15.3
- SoundDevice 0.5.6
- Joblib
- Tkinter

### Gemstone üzerinde doğrulanan çalıştırma komutu

    cd /home/gemstone/Gemstone_Hazir
    startx ./ortam/bin/python ./alarm_gemstone.py

Bu komut, prototipin cihaz üzerinde test edildiği yerel kurulum dizinine aittir.

YAMNet modeli ve özel sınıflandırıcı yerel dosyalardan yüklenmektedir.

Kurulum işlemlerinin ardından internet bağlantısı kesilmiş ve uygulamanın çevrim dışı çalışmaya devam ettiği gözlemlenmiştir.

Model çıkarımı sırasında harici sunucu, bulut hizmeti veya başka bir bilgisayardan işlem desteği alınmamaktadır.

### Yarışma takım klasörü uygunluk kontrolü

    python3 olcum/kontrol.py --takim cift-cekirdek

### Yarışma değerlendirme komutu

    sudo python3 olcum/calistir.py --takim cift-cekirdek

Yarışmanın otomatik değerlendirme ortamı ile prototipin canlı çalışma ortamı birbirinden farklıdır. Otomatik değerlendirme sürecinin cihaz üzerinde uçtan uca doğrulaması henüz tamamlanmamıştır.

## Model

- Mimari: YAMNet ve Lojistik Regresyon tabanlı özel ikili sınıflandırıcı.
- Giriş: 16 kHz, mono ses sinyali.
- Model biçimi: TensorFlow SavedModel ve PKL.
- Model dosyaları: model/ klasörü.
- Görev türü: Ses sınıflandırma ve tahliye alarmı algılama.
- Sınıflar: Alarm (1) ve normal ortam sesi (0).
- Başarım metriği: F1 skoru.

F1 skorunun tercih edilmesinin nedeni, alarm tespitinde yanlış pozitif ve yanlış negatif sonuçların birlikte değerlendirilmesidir.

### Hazır model bilgileri

- Model: Google YAMNet
- Sürüm: TensorFlow 2 - Version 1
- Mimari: MobileNet
- Lisans: Apache 2.0
- Kaynak: https://www.kaggle.com/models/google/yamnet/tensorFlow2/yamnet/1
- Orijinal kaynak: https://tfhub.dev/google/yamnet/1

YAMNet modeli değiştirilmeden kullanılmıştır. Modelden elde edilen ses özellikleri özel sınıflandırıcının eğitiminde değerlendirilmiştir.

YAMNet modeli Gemstone üzerinde yerel olarak yüklenmiş ve çalıştırılmıştır.

### Eğitim verisi

Veri setinin hazırlanmasında Freesound, Pixabay, YouTube ve proje kapsamında mikrofonla gerçekleştirilen özgün ses kayıtlarından yararlanılmıştır.

Veri setinde tahliye alarmları, endüstriyel sirenler, yangın alarmları, konuşma, müzik, makine sesleri ve sessiz ortam örnekleri bulunmaktadır.

Başlangıçta 66 ses dosyasından oluşan veri seti SHA-256 dosya özeti yöntemiyle kontrol edilmiştir.

Birebir aynı içeriğe sahip 5 tekrar dosyası veri setinden ayrılmıştır. Böylece aynı dosyaların eğitim ve test gruplarında bulunmasından kaynaklanabilecek veri sızıntısı riski azaltılmıştır.

Güncel veri seti dağılımı:

| Ses sınıfı | Kayıt sayısı |
| --- | ---: |
| Alarm | 33 |
| Normal ortam sesi | 28 |
| Toplam | 61 |

Veri setindeki normal ortam sesleri arasında 6 sessizlik kaydı bulunmaktadır.

Ses kayıtları iki sınıfa ayrılmıştır:

- Alarm: 1
- Normal ortam sesi: 0

Veri kaynaklarının ayrıntılı bağlantıları, lisansları ve kullanım koşullarının doğrulanması gerekmektedir. Kullanım hakkı doğrulanamayan kayıtlar açık kaynak olarak yayımlanmamalıdır.

### Test verisi

Bilgisayar ortamındaki ön değerlendirmede kayıt bazında ayrılmış test verileri kullanılmıştır.

17 Aralık 2026 tarihli ön testte 8 alarm ve 7 normal ortam sesi olmak üzere toplam 15 kayıt değerlendirilmiştir.

Yarışmanın bağımsız test verileri test-seti/ klasöründe sunulacaktır.

Bilgisayar ortamındaki ön test sonuçları, Gemstone üzerinde gerçekleştirilecek bağımsız yarışma değerlendirmesinden ayrı tutulmaktadır.

### Eğitim süreci

Model eğitimi Python, TensorFlow, YAMNet, Librosa ve scikit-learn kullanılarak bilgisayar ortamında gerçekleştirilmiştir.

Ses kayıtları 16 kHz örnekleme hızında ve mono biçiminde işlenmiştir.

YAMNet modelinden elde edilen ses özellikleri kullanılarak alarm ve normal ortam seslerini birbirinden ayıran Lojistik Regresyon tabanlı özel bir sınıflandırıcı eğitilmiştir.

Eğitim ve test ayrımı ses kaydı bazında, yaklaşık %75 eğitim ve %25 test oranıyla gerçekleştirilmiştir.

Eğitim sırasında sınıf dengesi ve farklı uzunluklardaki ses kayıtlarının modele etkisi dikkate alınmıştır.

17 Aralık 2026 tarihinde birebir tekrar eden dosyalar veri setinden ayrıldıktan sonra model yeniden eğitilmiş ve güncel ön test sonuçları elde edilmiştir.

Güncel sınıflandırıcı alarm_model.pkl adıyla kaydedilmiştir.

Eğitim kaynak kodu, gerekli kütüphaneler ve eğitim sürecine ilişkin açıklamalar training/ klasöründe bulunmaktadır.

### Donanımsal hızlandırma

- Çıkarım cihazı: T3 Gemstone O1.
- Çalıştırma yöntemi: CPU tabanlı TensorFlow çıkarımı.
- YAMNet ses özelliklerinin çıkarılması: CPU.
- Özel sınıflandırıcının çalıştırılması: CPU.
- Görsel kullanıcı arayüzü: CPU.
- TIDL donanımsal hızlandırma: Uygulanmadı.

Prototipin mevcut sürümünde tüm model çıkarımı T3 Gemstone O1 üzerinde gerçekleştirilmektedir.

Donanımsal hızlandırıcı kullanımı sonraki optimizasyon çalışmalarının kapsamındadır.

## Uygulamanın çalışma prensibi

1. Mikrofon aracılığıyla ortam sesleri sürekli alınır.
2. Ses sinyali 16 kHz mono biçiminde işlenir.
3. YAMNet modeli ses sinyalini analiz eder.
4. Elde edilen ses özellikleri özel sınıflandırıcı tarafından değerlendirilir.
5. Alarm olasılığı ve ardışık algılama sonuçları kontrol edilir.
6. Tahliye alarmı algılandığında ekran kırmızı renge dönüşür.
7. Ekranda TAHLİYE ALARMI ALGILANDI uyarısı gösterilir.
8. Alarm algılanmadığında yeşil renkli DİNLENİYOR ekranı gösterilir.
9. Sistem ortamı dinlemeye devam eder.

Uygulamada yanlış alarm olasılığını azaltmak amacıyla güven eşikleri, sessizlik kontrolü ve ardışık algılama mekanizması kullanılmaktadır.

Gerçek zamanlı ses işleme sırasında eski ses bloklarının birikmesini önlemek amacıyla ses kuyruğu yönetimi iyileştirilmiştir.

## Gemstone üzerinde gerçekleştirilen çalışmalar

19 Aralık 2026 tarihinde uygulama T3 Gemstone O1 üzerinde çalıştırılmıştır.

Gerçekleştirilen çalışmalar:

- ARM64 uyumlu Python kütüphanelerinin kurulması.
- TensorFlow ve YAMNet modelinin cihaz üzerinde çalıştırılması.
- Özel alarm sınıflandırıcısının yerel olarak yüklenmesi.
- USB mikrofonun tanıtılması.
- Gerçek zamanlı ses verisinin alınması.
- Tkinter tabanlı görsel uyarı ekranının çalıştırılması.
- HDMI üzerinden görüntü alınması.
- Canlı alarm algılama testlerinin gerçekleştirilmesi.
- İnternet bağlantısı kesilerek çevrim dışı çalışma testi yapılması.
- Çalışan uygulama ve model dosyalarının yedeklenmesi.
- Demo videosunun kaydedilmesi.

### Karşılaşılan teknik problem ve çözümü

İlk cihaz testlerinde USB ses aktarımında gecikme gözlemlenmiştir.

İki saniyelik ses kaydının alınması yaklaşık 16 saniye sürmüştür.

Yapılan incelemelerde USB bağlantısının düşük hızda çalıştığı görülmüştür.

USB bağlantı düzeni değiştirilerek bağlantı yeniden yapılandırılmıştır.

Sonraki testte USB bağlantısının 480 Mbit/s hızında çalıştığı ve iki saniyelik ses kaydının yaklaşık 2,016 saniyede tamamlandığı gözlemlenmiştir.

Ayrıca ses kuyruğu yönetimi iyileştirilerek eski ses bloklarının birikmesi azaltılmıştır.

Bu çalışmalar sonucunda canlı ses analizi ve görsel uyarı sistemi cihaz üzerinde çalışır duruma getirilmiştir.

## Sonuçlar

17 Aralık 2026 tarihinde güncellenen model, bilgisayar ortamında kayıt bazında ayrılmış 15 ses örneği üzerinde değerlendirilmiştir.

8 alarm ve 7 normal ortam sesi doğru sınıflandırılmıştır.

| Sınıf | Precision | Recall | F1 skoru | Örnek sayısı |
| --- | ---: | ---: | ---: | ---: |
| Normal | 1,00 | 1,00 | 1,00 | 7 |
| Alarm | 1,00 | 1,00 | 1,00 | 8 |

### Başarım ve cihaz testleri

| Başarım metriği | Değer |
| --- | --- |
| Bilgisayar ön testi doğruluk oranı | %100 (15/15) |
| Bilgisayar ön testi F1 skoru | 1,00 |
| Gemstone üzerinde model çıkarımı | Başarılı |
| Gemstone canlı alarm algılama testi | Başarılı |
| Gemstone görsel uyarı testi | Başarılı |
| İnternetsiz çalışma testi | Başarılı |
| İki saniyelik ses kaydı alma süresi | Yaklaşık 2,016 saniye |
| YAMNet tek çıkarım ön ölçümü | Yaklaşık 185 ms |
| Gemstone bağımsız test F1 skoru | Ölçülmedi |
| Uçtan uca ortalama gecikme | Ölçülmedi |
| p95 gecikme | Ölçülmedi |
| FPS | Ölçülmedi |
| TIDL hızlandırma | Kullanılmadı |

185 ms değeri, cihaz üzerinde model ısındıktan sonra sentetik giriş ile gerçekleştirilen tek bir YAMNet çıkarımının ön ölçümüdür.

Bu değer mikrofonla ses alınmasından görsel uyarının oluşturulmasına kadar geçen toplam sistem gecikmesini temsil etmemektedir.

Canlı ortam denemelerinde bazı tiz müzik ve kapı zili seslerinin yanlış alarm oluşturabildiği gözlemlenmiştir.

Düşük ses seviyesindeki bazı alarm örneklerinin algılanmasında da sınırlılıklar bulunmaktadır.

Bilgisayar ortamında gerçekleştirilen ön testin örnek sayısı sınırlıdır. Elde edilen sonuçlar sistemin bütün gerçek ortam koşullarında aynı başarıyı göstereceği anlamına gelmemektedir.

Birebir tekrar eden dosyalar ayrılmış olmakla birlikte, farklı biçimlerde kaydedilmiş benzer seslerin bulunma ihtimali ayrıca değerlendirilmelidir.

Bilgisayar ön test sonuçları Gemstone üzerinde elde edilmiş bağımsız yarışma sonuçları değildir.

Yarışma değerlendirme betiği tarafından üretilecek sonuc.json dosyası gerçek test sonuçlarına dayanmalıdır.

## Demo videosu

Sessiz Hayatlar uygulaması T3 Gemstone O1 üzerinde çalıştırılmış ve internet bağlantısı olmadan tahliye alarmı algılama işlevi test edilmiştir.

Demo videosunda sistemin gerçek zamanlı çalışması ve alarm algılandığında oluşturulan görsel uyarı gösterilmektedir.

[Çift Çekirdek - Sessiz Hayatlar Demo Videosu](https://youtu.be/cIzncwcz9hU)

Video YouTube üzerinden liste dışı olarak paylaşılmıştır.

## Bu yarışmadaki katkı

Proje, Manisa Bilim ve Sanat Merkezi adına yarışmaya katılan Çift Çekirdek Takımı tarafından T3 Gemstone Challenge Edge AI yarışması için geliştirilmiştir.

Gerçek yaşamda karşılaşılan bir erişilebilirlik ve iş güvenliği problemine uçta çalışan yapay zekâ teknolojisiyle çözüm geliştirilmesi amaçlanmıştır.

Hazır ses sınıflandırma modelinin tahliye alarmı algılama problemine uyarlanması, özel sınıflandırıcının eğitilmesi ve gerçek zamanlı görsel uyarı sisteminin geliştirilmesi projenin temel katkılarıdır.

Projenin özgün katkıları:

- Tahliye alarmı algılamaya yönelik özel sınıflandırıcı.
- Genel ses sınıflandırma modelinin erişilebilirlik problemine uyarlanması.
- Ardışık algılama ve sessizlik kontrolü.
- Gerçek zamanlı görsel uyarı arayüzü.
- T3 Gemstone O1 üzerinde çevrim dışı çalışma.
- USB ses aktarımı ve ses kuyruğu optimizasyonu.

Takımımızın engelsiz yaşam teknolojileri, robotik, yazılım geliştirme ve proje tasarımı alanlarındaki deneyimlerinin T3 Gemstone O1 platformunun sunduğu uçta yapay zekâ olanaklarıyla birleştirilmesi hedeflenmektedir.

Proje ile yerli ve millî teknoloji ekosistemine katkı sağlanması ve yapay zekâ teknolojilerinin toplumsal fayda amacıyla kullanılması hedeflenmektedir.

## Gelecekteki geliştirme hedefleri

Projenin ilk aşamasında tahliye alarmlarının yapay zekâ ile algılanması ve ekran üzerinden görsel uyarı verilmesi gerçekleştirilmiştir.

İlerleyen aşamalarda sistemin akıllı saatler ve titreşim özellikli akıllı bilekliklerle kablosuz haberleşmesi planlanmaktadır.

Tahliye alarmı algılandığında çalışanların akıllı saatlerine veya bilekliklerine titreşimli ve görsel bildirim gönderilmesi amaçlanmaktadır.

Böylece çalışanların ekrana bakmadıkları durumlarda da uyarılabilmeleri hedeflenmektedir.

Bluetooth ve yerel kablosuz haberleşme teknolojileri kullanılarak internet bağlantısından bağımsız bir uyarı ağı oluşturulması planlanmaktadır.

Birden fazla çalışanın aynı anda uyarılabilmesi sayesinde sistemin fabrikalar ve büyük üretim tesislerinde kullanılabilecek bir yapıya kavuşturulması hedeflenmektedir.

Diğer geliştirme hedefleri:

- Daha geniş ve çeşitli ses veri seti oluşturulması.
- Yanlış alarm oranının azaltılması.
- Bağımsız cihaz testlerinin genişletilmesi.
- TIDL donanımsal hızlandırma olanaklarının değerlendirilmesi.
- Farklı acil durum alarm türlerinin tanınması.
- Uçtan uca gecikme ve enerji tüketiminin ölçülmesi.
- Akıllı saat ve bileklik entegrasyonu.

Akıllı saat ve bileklik entegrasyonu mevcut prototipin değil, sonraki geliştirme aşamalarının kapsamındadır.

## Kullanılan yapay zekâ araçları

OpenAI ChatGPT; proje planlama, Python kodu geliştirme, hata giderme, model entegrasyonu, Gemstone kurulum hazırlıkları ve teknik dokümantasyon çalışmalarında kullanılmıştır.

## Etik, güvenlik ve kişisel veriler

Proje, 14 Aralık 2026 tarihli v1.3 yarışma şartnamesindeki etik, güvenlik ve kişisel veri hükümleri esas alınarak geliştirilmiştir.

Eğitim, test ve demo süreçlerinde 18 yaşından küçük kişilere ait veriler kullanılmamalıdır.

Kişisel veri içeren kayıtların kullanım koşulları kontrol edilmeli, gerekli izinler alınmalı ve kamuya açık olarak paylaşılacak içeriklerde kişisel verilerin bulunmamasına dikkat edilmelidir.

Sistem ortam seslerini yerel olarak analiz etmektedir. Ses verileri harici sunuculara aktarılmamaktadır.

Geliştirilen sistem deneysel bir prototiptir. Sertifikalı yangın, tahliye ve acil durum sistemlerinin yerine kullanılmak üzere tasarlanmamıştır.

## Takım ve lisans

- Takım adı: Çift Çekirdek
- Proje adı: Sessiz Hayatlar
- Kurum: Manisa Bilim ve Sanat Merkezi
- İl: Manisa
- İlçe: Şehzadeler
- Takım yapısı: İki yetişkin yarışmacı
- Takım kaptanı: @sabanerkan
- Takım kaptanı GitHub hesabı: https://github.com/sabanerkan
- Proje deposu: https://github.com/sabanerkan/challenge-01
- Takım klasörü: takimlar/cift-cekirdek
- Danışman: Yok
- Yarışma: T3 Gemstone Challenge Edge AI

### Takım üyeleri ve görev dağılımı

**Takım kaptanı - Teknoloji geliştirme (@sabanerkan)**

- Yazılım geliştirme
- Yapay zekâ modeli eğitimi ve entegrasyonu
- T3 Gemstone O1 donanım ve yazılım kurulumu
- Sistem testleri
- Teknik dokümantasyon
- GitHub deposunun yönetimi
- Yarışma başvuru ve teslim işlemleri

**Takım üyesi - Proje tasarımı**

- Problem ve ihtiyaç analizi
- Proje tasarımı ve araştırma
- Erişilebilirlik ve kullanıcı ihtiyaçlarının değerlendirilmesi
- Maliyet ve sürdürülebilirlik analizi
- Test süreçlerinin planlanması
- Proje dokümantasyonu

### Takım hakkında

Çift Çekirdek Takımı, 2024 yılında farklı mesleki deneyimlere ve ortak hedeflere sahip iki yetişkin tarafından kurulmuştur.

Takımımız; teknoloji ve tasarım, eğitim, robotik, yazılım geliştirme, proje yönetimi ve erişilebilirlik alanlarındaki deneyimlerini birleştirerek insan odaklı, yenilikçi ve sürdürülebilir teknolojik çözümler geliştirmeyi amaçlamaktadır.

Takımımızın ulusal ve uluslararası proje yarışmalarında deneyimi ve başarıları bulunmaktadır.

Deneyap Kart ve T3 Gemstone O1 gibi yerli teknoloji platformlarıyla özgün ürünler geliştirmek, yapay zekâ teknolojilerini toplumsal faydaya dönüştürmek ve yerli teknoloji ekosistemine katkı sağlamak takımımızın temel hedefleri arasındadır.

Çift Çekirdek Takımı, T3 Gemstone Challenge Edge AI yarışmasına Manisa Bilim ve Sanat Merkezi adına katılmaktadır.

Takım üyelerinin resmî kimlik ve üyelik bilgileri T3 KYS başvuru sistemi üzerinden sunulacaktır.

Projenin GitHub deposu takım kaptanının hesabı üzerinden yönetilmektedir.

### Yarışma teslim süreci

Proje, T3 Gemstone Challenge Edge AI yarışmasının referans GitHub deposu fork edilerek geliştirilmiştir.

Referans GitHub deposu:

https://github.com/t3gemstone/challenge-01

14 Aralık 2026 tarihli v1.3 şartnamesi esas alınmıştır.

Yarışmanın ana GitHub deposuna takım kaptanı tarafından Pull Request (PR) gönderilecektir.

Yarışma başvurusu ve proje teslimi T3 KYS sistemi üzerinden gerçekleştirilecektir.

### Lisans

Bu repodaki özgün çalışmalar referans repodaki lisans koşullarına tabidir. LICENSE dosyasına bakın.

Google YAMNet modeli Apache 2.0 lisansı kapsamında kullanılmaktadır. İlgili lisans metni model/YAMNet-LICENSE.txt dosyasında bulunmaktadır.

Üçüncü taraf veri ve yazılımlar kendi lisans koşullarına tabidir.

### Üçüncü taraf model, veri seti ve kütüphaneler

| Bileşen | Lisans | Kaynak |
| --- | --- | --- |
| Google YAMNet | Apache 2.0 | https://www.kaggle.com/models/google/yamnet |
| TensorFlow | Apache 2.0 | https://github.com/tensorflow/tensorflow |
| TensorFlow Hub | Apache 2.0 | https://github.com/tensorflow/hub |
| scikit-learn | BSD 3-Clause | https://github.com/scikit-learn/scikit-learn |
| NumPy | BSD 3-Clause | https://github.com/numpy/numpy |
| SciPy | BSD 3-Clause | https://github.com/scipy/scipy |
| SoundDevice | MIT | https://github.com/spatialaudio/python-sounddevice |
| Joblib | BSD 3-Clause | https://github.com/joblib/joblib |
| Librosa | ISC | https://github.com/librosa/librosa |

Model kaynak bilgileri model/README.md dosyasında bulunmaktadır.

Eğitim ve test verilerinin kullanım koşulları ilgili kayıtların özgün lisanslarına tabidir. Kayıt bazındaki lisans doğrulaması ayrıca tamamlanmalıdır.

---

**ÇİFT ÇEKİRDEK TAKIMI**

**SESSİZ HAYATLAR**

**Sessiz hayatlar, güvenli yarınlar.**
