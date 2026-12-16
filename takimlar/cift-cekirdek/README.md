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

Kurulum tamamlandıktan sonra uygulamanın internet bağlantısı olmadan çalışması hedeflenmektedir.

Model çıkarımı sırasında harici sunucu, bulut hizmeti veya başka bir bilgisayardan işlem desteği alınmayacaktır.

Kurulum ve çalıştırma komutları Gemstone üzerindeki doğrulama sonrasında eklenecektir.

Takım klasörü uygunluk kontrolü:

    python3 olcum/kontrol.py --takim cift-cekirdek

Değerlendirme komutu:

    sudo python3 olcum/calistir.py --takim cift-cekirdek

## Model

- Mimari: YAMNet (MobileNet tabanlı ses sınıflandırma modeli) ve özel eğitilmiş ikili sınıflandırıcı.
- Giriş: 16 kHz, mono ses sinyali.
- Model biçimi: TensorFlow SavedModel ve PKL.
- Model dosyaları: model/ klasöründe sunulacaktır.
- Görev türü: Ses sınıflandırma ve tahliye alarmı algılama.
- Sınıflar: Alarm ve normal ortam sesi.
- Başarım metriği: F1 skoru.

F1 skorunun tercih edilmesinin nedeni, alarm tespitinde yanlış pozitif ve yanlış negatif sonuçların birlikte değerlendirilmesidir.

### Eğitim verisi

Eğitim verilerinin hazırlanmasında YouTube, internet üzerindeki çeşitli ses kaynakları ve proje kapsamında mikrofonla gerçekleştirilen özgün ses kayıtlarından yararlanılmıştır.

Veri setinde tahliye alarmı, konuşma, müzik, makine sesleri ve sessiz ortam örnekleri bulunmaktadır.

Ses kayıtları alarm ve normal ortam sesi olmak üzere iki sınıfa ayrılmıştır.

Eğitim verilerinin kaynak bağlantıları, kesin örnek sayıları, lisans ve kullanım izinleri tamamlanacaktır. Kullanım hakkı doğrulanamayan kayıtlar yarışmaya sunulan çalışmada kullanılmayacaktır.

### Test verisi

Eğitim sürecinden ayrı tutulan ses kayıtları kullanılacaktır. Yarışmaya sunulacak test setinin veri biçimi, kaynak bilgileri ve kullanım izinleri hazırlanacaktır.

Test verileri test-seti/ klasöründe sunulacaktır.

### Eğitim süreci

Model eğitimi Python, TensorFlow, YAMNet ve scikit-learn kullanılarak bilgisayar ortamında gerçekleştirilmiştir.

YAMNet modelinden elde edilen ses özellikleri kullanılarak alarm ve normal ortam seslerini birbirinden ayıran özel bir sınıflandırıcı eğitilmiştir.

Eğitim sürecinin ayrıntıları ve eğitim betikleri training/ klasörüne eklenecektir.

### Donanımsal hızlandırma

- Hızlandırıcıya derleme: Henüz doğrulanmadı.
- Hızlandırıcıda ve CPU'da çalışan kısımlar: Gemstone testlerinden sonra belirlenecektir.
- Hazır model: Google YAMNet.
- Modelin kaynak bağlantısı ve lisans bilgileri tamamlanacaktır.

## Sonuçlar

Bilgisayar ortamında gerçekleştirilen ön testte 8 alarm ve 8 normal ses kaydı olmak üzere toplam 16 örnek doğru sınıflandırılmıştır.

Canlı ortam denemelerinde bazı tiz müzik ve kapı zili seslerinin yanlış alarm oluşturabildiği gözlemlenmiştir.

Bu sonuçlar ön test niteliğindedir ve Gemstone üzerinde elde edilmiş yarışma sonuçları değildir.

| Başarım metriği | Değer |
| --- | --- |
| Bilgisayar ön testi doğruluk oranı | %100 (16/16) |
| Bilgisayar ön testi F1 skoru | 1,00 |
| Gemstone F1 skoru | Cihaz testi bekleniyor |
| FPS | Ölçülecek |
| Ortalama gecikme (ms) | Ölçülecek |
| p95 gecikme (ms) | Ölçülecek |

Bilgisayar ortamında gerçekleştirilen ön testin örnek sayısı sınırlıdır. Elde edilen sonuçlar sistemin bütün gerçek ortam koşullarında aynı başarıyı göstereceği anlamına gelmemektedir.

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

Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir. LICENSE dosyasına bakın.

### Üçüncü taraf model, veri seti ve kütüphaneler

- Google YAMNet
- TensorFlow
- TensorFlow Hub
- scikit-learn
- NumPy
- SoundDevice
- Joblib

Kaynak bağlantıları ve lisans bilgileri tamamlanacaktır.
