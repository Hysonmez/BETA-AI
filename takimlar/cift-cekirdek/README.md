# Sessiz Hayatlar

İşitme engelli bireyler için T3 Gemstone O1 üzerinde geliştirilen, yapay zekâ destekli tahliye alarmı algılama ve görsel uyarı sistemi.

**Takım: Çift Çekirdek**

**Kurum: Manisa Bilim ve Sanat Merkezi**

## Problem ve kullanım senaryosu

Projemizin çıkış noktası, Manisa'daki bir sanayi kuruluşunun Ar-Ge biriminde çalışan bir tanıdığımızın bizimle paylaştığı bir olaydır.

Aktardığına göre, iş yerinde gerçekleştirilen bir tahliye tatbikatı sırasında işitme engelli bir çalışan, sesli tahliye alarmını fark edemediği için tatbikattan haberdar olmamış ve çalışmaya devam etmiştir. Tanıdığımız, bu durumun ciddi bir güvenlik riski oluşturabileceğini belirtmiştir.

Bir tatbikat sırasında yaşanan bu durumun gerçek bir acil durumda ne gibi sonuçlara yol açabileceğini düşündük.

Bu olaydan hareketle, işitme engelli bireylerin sesli tahliye alarmlarından haberdar olmasını sağlayacak yapay zekâ destekli bir sistem geliştirmeye karar verdik.

Sessiz Hayatlar projesi, ortam seslerini sürekli analiz ederek tahliye alarmını diğer seslerden ayırt etmeyi ve alarm algılandığında ekranda belirgin bir görsel uyarı oluşturmayı amaçlamaktadır.

Sistemin T3 Gemstone O1 üzerinde yerel olarak çalışması hedeflenmektedir. Böylece internet bağlantısına ihtiyaç duyulmadan ses analizi yapılabilecek ve ortam seslerinin harici sunuculara gönderilmesi önlenecektir.

Özellikle fabrikalarda, üretim tesislerinde ve endüstriyel çalışma ortamlarında işitme engelli bireylerin güvenliğine katkı sağlamak hedeflenmektedir.

Proje, mevcut acil durum sistemlerinin yerine geçmek için değil, bu sistemleri destekleyen erişilebilir bir güvenlik prototipi olarak geliştirilmektedir.

## Donanım düzeneği

- T3 Gemstone O1 geliştirme kartı
- USB bağlantılı mikrofon
- Görsel uyarı ekranı
- Güç kaynağı

Mikrofon modeli, bağlantı bilgileri ve donanım düzeneğinin fotoğrafları cihaz testlerinden sonra eklenecektir.

## Kurulum ve çalıştırma

Hedef referans ortam:

- T3 Gemstone OS Minimal v2026.1
- Ubuntu 22.04
- t3-gem-o1-edgeai 11.0

Uygulamanın kaynak kodu src/ klasöründe bulunmaktadır.

Gerekli Python kütüphaneleri requirements.txt, sistem paketleri ise apt.txt dosyasında belirtilmiştir.

Model dosyaları yerel olarak kullanılmak üzere model/ klasörüne eklenmiştir.

Kurulum tamamlandıktan sonra uygulamanın internet bağlantısı olmadan çalışması hedeflenmektedir.

Model çıkarımı sırasında harici sunucu, bulut hizmeti veya başka bir bilgisayardan işlem desteği alınmayacaktır.

Kurulum ve çalıştırma komutları Gemstone üzerindeki doğrulama sonrasında eklenecektir.

Takım klasörü uygunluk kontrolü:

    python3 olcum/kontrol.py --takim cift-cekirdek

Değerlendirme komutu:

    sudo python3 olcum/calistir.py --takim cift-cekirdek

Değerlendirme betiği ve yarışma test seti tamamlandıktan sonra bu komutlar doğrulanacaktır.

## Model

- Mimari: YAMNet (MobileNet tabanlı ses sınıflandırma modeli) ve Lojistik Regresyon tabanlı özel ikili sınıflandırıcı.
- Giriş: 16 kHz, mono ses sinyali.
- Model biçimi: TensorFlow SavedModel ve PKL.
- Model dosyaları: model/ klasöründe bulunmaktadır.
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

YAMNet model dosyaları ve lisans metni model/ klasöründe bulunmaktadır.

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

Veri setindeki normal ortam sesleri arasında 6 sessizlik kaydı da bulunmaktadır.

Ses kayıtları iki sınıfa ayrılmıştır:

- Alarm: 1
- Normal ortam sesi: 0

Veri kaynaklarının ayrıntılı bağlantıları, lisansları ve kullanım koşulları belgelenecektir. Kullanım hakkı doğrulanamayan kayıtlar yarışmaya sunulan çalışmada kullanılmayacaktır.

### Test verisi

Bilgisayar ortamındaki ön değerlendirmede kayıt bazında ayrılmış test verileri kullanılmıştır.

Son ön testte 8 alarm ve 7 normal ortam sesi olmak üzere toplam 15 kayıt değerlendirilmiştir.

Yarışmanın nihai değerlendirmesinde kullanılacak bağımsız test kayıtları test-seti/ klasöründe sunulacaktır.

Test setinin kaynak bilgileri, kullanım izinleri ve değerlendirme biçimi ayrıca belgelenecektir.

### Eğitim süreci

Model eğitimi Python, TensorFlow, YAMNet, Librosa ve scikit-learn kullanılarak bilgisayar ortamında gerçekleştirilmiştir.

Ses kayıtları 16 kHz örnekleme hızında ve mono biçiminde işlenmiştir.

YAMNet modelinden elde edilen ses özellikleri kullanılarak alarm ve normal ortam seslerini birbirinden ayıran Lojistik Regresyon tabanlı özel bir sınıflandırıcı eğitilmiştir.

Eğitim ve test ayrımı ses kaydı bazında, yaklaşık %75 eğitim ve %25 test oranıyla gerçekleştirilmiştir.

Eğitim sırasında sınıf dengesi ve farklı uzunluklardaki ses kayıtlarının modele etkisi dikkate alınmıştır.

17 Aralık 2026 tarihinde birebir tekrar eden dosyalar veri setinden ayrıldıktan sonra model yeniden eğitilmiş ve güncel ön test sonuçları elde edilmiştir.

Güncel sınıflandırıcı alarm_model.pkl adıyla kaydedilmiş ve model/ klasörüne eklenmiştir.

Eğitim kaynak kodu, gerekli kütüphaneler ve eğitim sürecine ilişkin açıklamalar training/ klasöründe bulunmaktadır.

### Donanımsal hızlandırma

- Hızlandırıcıya derleme: Henüz doğrulanmadı.
- Hızlandırıcıda ve CPU'da çalışan kısımlar: Gemstone testlerinden sonra belirlenecektir.
- Hazır model: Google YAMNet.
- Modelin kaynak bağlantısı ve lisans bilgileri model/ klasöründe belirtilmiştir.

## Uygulamanın çalışma prensibi

1. Mikrofon aracılığıyla ortam sesleri sürekli alınır.
2. Ses sinyali YAMNet modeli tarafından analiz edilir.
3. Elde edilen ses özellikleri özel sınıflandırıcı tarafından değerlendirilir.
4. Alarm olasılığı ve ardışık algılama sonuçları kontrol edilir.
5. Tahliye alarmı algılandığında ekran kırmızı renge dönüşür.
6. Ekranda TAHLİYE ALARMI ALGILANDI uyarısı gösterilir.
7. Alarm algılanmadığında sistem ortamı dinlemeye devam eder.

Uygulamada yanlış alarm olasılığını azaltmak amacıyla güven eşikleri, sessizlik kontrolü ve ardışık algılama mekanizması kullanılmaktadır.

## Sonuçlar

17 Aralık 2026 tarihinde güncellenen model, bilgisayar ortamında kayıt bazında ayrılmış 15 ses örneği üzerinde değerlendirilmiştir.

8 alarm ve 7 normal ortam sesi doğru sınıflandırılmıştır.

| Sınıf | Precision | Recall | F1 skoru | Örnek sayısı |
| --- | ---: | ---: | ---: | ---: |
| Normal | 1,00 | 1,00 | 1,00 | 7 |
| Alarm | 1,00 | 1,00 | 1,00 | 8 |

| Başarım metriği | Değer |
| --- | --- |
| Bilgisayar ön testi doğruluk oranı | %100 (15/15) |
| Bilgisayar ön testi F1 skoru | 1,00 |
| Gemstone F1 skoru | Cihaz testi bekleniyor |
| FPS | Ölçülecek |
| Ortalama gecikme (ms) | Ölçülecek |
| p95 gecikme (ms) | Ölçülecek |

Güncellenen model bilgisayar ortamında canlı olarak da denenmiş ve çalıştığı gözlemlenmiştir.

Önceki canlı ortam denemelerinde bazı tiz müzik ve kapı zili seslerinin yanlış alarm oluşturabildiği gözlemlenmiştir. Bu durum sonraki testlerde ayrıca değerlendirilecektir.

Bilgisayar ortamında gerçekleştirilen ön testin örnek sayısı sınırlıdır. Elde edilen sonuçlar sistemin bütün gerçek ortam koşullarında aynı başarıyı göstereceği anlamına gelmemektedir.

Birebir tekrar eden dosyalar ayrılmış olmakla birlikte, farklı biçimlerde kaydedilmiş benzer seslerin bulunma ihtimali ayrıca değerlendirilecektir.

Bu sonuçlar ön test niteliğindedir ve Gemstone üzerinde elde edilmiş yarışma sonuçları değildir.

Yarışma değerlendirme betiği ile elde edilen sonuc.json dosyasındaki sonuçlar cihaz testlerinden sonra eklenecektir.

CPU ve donanımsal hızlandırıcı karşılaştırması uygunluk ve performans testlerinden sonra değerlendirilecektir.

## Demo videosu

Gemstone O1 üzerinde gerçekleştirilecek 30-90 saniyelik kesintisiz ve kurgusuz canlı uygulamanın YouTube video bağlantısı eklenecektir.

Demo videosunda T3 Gemstone O1 kartı, mikrofon, görsel uyarı ekranı ve sistemin gerçek zamanlı çalışması gösterilecektir.

## Bu yarışmadaki katkı

Proje, Manisa Bilim ve Sanat Merkezi adına yarışmaya katılan Çift Çekirdek Takımı tarafından T3 Gemstone Challenge Edge AI yarışması için geliştirilmiştir.

Gerçek yaşamda karşılaşılan bir erişilebilirlik ve iş güvenliği problemine uçta çalışan yapay zekâ teknolojisiyle çözüm geliştirilmesi amaçlanmıştır.

Hazır ses sınıflandırma modelinin tahliye alarmı algılama problemine uyarlanması, özel sınıflandırıcının eğitilmesi ve gerçek zamanlı görsel uyarı sisteminin geliştirilmesi projenin temel katkılarıdır.

Takımımızın engelsiz yaşam teknolojileri, robotik, yazılım geliştirme ve proje tasarımı alanlarındaki deneyimlerinin T3 Gemstone O1 platformunun sunduğu uçta yapay zekâ olanaklarıyla birleştirilmesi hedeflenmektedir.

Proje ile yerli ve millî teknoloji ekosistemine katkı sağlanması ve yapay zekâ teknolojilerinin toplumsal fayda amacıyla kullanılması hedeflenmektedir.

## Gelecekteki geliştirme hedefleri

Projenin ilk aşamasında tahliye alarmlarının yapay zekâ ile algılanması ve ekran üzerinden görsel uyarı verilmesi hedeflenmektedir.

İlerleyen aşamalarda sistemin akıllı saatler ve titreşim özellikli akıllı bilekliklerle kablosuz haberleşmesi planlanmaktadır.

Tahliye alarmı algılandığında çalışanların akıllı saatlerine veya bilekliklerine titreşimli ve görsel bildirim gönderilmesi amaçlanmaktadır. Böylece çalışanların ekrana bakmadıkları durumlarda da uyarılabilmeleri hedeflenmektedir.

Bluetooth ve yerel kablosuz haberleşme teknolojileri kullanılarak internet bağlantısından bağımsız bir uyarı ağı oluşturulması planlanmaktadır.

Birden fazla çalışanın aynı anda uyarılabilmesi sayesinde sistemin fabrikalar ve büyük üretim tesislerinde kullanılabilecek bir yapıya kavuşturulması hedeflenmektedir.

Ayrıca sistemin gelecekte farklı acil durum alarmlarını tanıyabilmesi ve alarm türüne göre farklı uyarılar oluşturabilmesi planlanmaktadır.

Akıllı saat ve bileklik entegrasyonu mevcut prototipin değil, sonraki geliştirme aşamalarının kapsamındadır.

## Kullanılan yapay zekâ araçları

OpenAI ChatGPT; proje planlama, Python kodu geliştirme, hata giderme, model entegrasyonu, Gemstone kurulum hazırlıkları ve teknik dokümantasyon çalışmalarında kullanılmıştır.

## Etik, güvenlik ve kişisel veriler

Proje, 14 Aralık 2026 tarihli v1.3 yarışma şartnamesindeki etik, güvenlik ve kişisel veri hükümleri esas alınarak geliştirilmektedir.

Eğitim, test ve demo süreçlerinde 18 yaşından küçük kişilere ait veriler kullanılmayacaktır.

Kişisel veri içeren kayıtların kullanım koşulları kontrol edilecek, gerekli izinler alınacak ve kamuya açık olarak paylaşılacak içeriklerde kişisel verilerin bulunmamasına dikkat edilecektir.

Sistem, ortam seslerinin yerel olarak analiz edilmesi ve harici sunuculara aktarılmaması hedefiyle tasarlanmaktadır.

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

**Takım kaptanı – Teknoloji geliştirme (@sabanerkan)**

- Yazılım geliştirme
- Yapay zekâ modeli eğitimi ve entegrasyonu
- T3 Gemstone O1 donanım ve yazılım kurulumu
- Sistem testleri
- Teknik dokümantasyon
- GitHub deposunun yönetimi
- Yarışma başvuru ve teslim işlemleri

**Takım üyesi – Proje tasarımı**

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

Proje, T3 Gemstone Challenge Edge AI yarışmasının referans GitHub deposu fork edilerek geliştirilmektedir.

Referans GitHub deposu:

https://github.com/t3gemstone/challenge-01

14 Aralık 2026 tarihli v1.3 şartnamesine uygun olarak geliştirme ve doğrulama işlemleri tamamlandıktan sonra yarışmanın ana GitHub deposuna takım kaptanı tarafından Pull Request (PR) gönderilecektir.

Yarışma başvurusu ve proje teslimi T3 KYS sistemi üzerinden gerçekleştirilecektir.

### Lisans

Bu repodaki özgün çalışmalar referans repodaki lisans koşullarına tabidir. LICENSE dosyasına bakın.

Google YAMNet modeli Apache 2.0 lisansı kapsamında kullanılmaktadır. İlgili lisans metni model/YAMNet-LICENSE.txt dosyasında bulunmaktadır.

Üçüncü taraf veri ve yazılımlar kendi lisans koşullarına tabidir.

### Üçüncü taraf model, veri seti ve kütüphaneler

- Google YAMNet
- TensorFlow
- TensorFlow Hub
- scikit-learn
- NumPy
- SoundDevice
- Joblib
- Librosa

Model kaynak bilgileri model/README.md dosyasında bulunmaktadır. Veri kaynaklarının ve diğer bağımlılıkların ayrıntılı lisans bilgileri tamamlanacaktır.
