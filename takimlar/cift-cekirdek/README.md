# Sessiz Hayatlar

İşitme engelli bireyler için T3 Gemstone O1 üzerinde geliştirilen, yapay zekâ destekli tahliye alarmı algılama ve görsel uyarı sistemi.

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

Kurulum ve çalıştırma komutları Gemstone üzerindeki doğrulama sonrasında eklenecektir.

Değerlendirme komutu:

    sudo python3 olcum/calistir.py --takim o1-in-sultanlari

## Model

- Mimari: YAMNet (MobileNet tabanlı ses sınıflandırma modeli) ve özel eğitilmiş ikili sınıflandırıcı.
- Giriş: 16 kHz, mono ses sinyali.
- Model biçimi: TensorFlow SavedModel ve PKL.
- Model dosyaları: model/ klasöründe sunulacaktır.
- Görev türü: Ses sınıflandırma ve tahliye alarmı algılama.
- Sınıflar: Alarm ve normal ortam sesi.
- Başarım metriği ve gerekçesi: F1 skoru. Alarm tespitinde yanlış pozitif ve yanlış negatif sonuçların birlikte değerlendirilmesi amaçlanmaktadır.

### Eğitim verisi

Eğitim verilerinin hazırlanmasında YouTube, internet üzerindeki çeşitli ses kaynakları ve proje kapsamında mikrofonla gerçekleştirilen özgün ses kayıtlarından yararlanılmıştır.

Veri setinde tahliye alarmı, konuşma, müzik, makine sesleri ve sessiz ortam örnekleri bulunmaktadır.

Ses kayıtları alarm ve normal ortam sesi olmak üzere iki sınıfa ayrılmıştır.

Eğitim verilerinin kaynak bağlantıları, kesin örnek sayıları, lisans ve kullanım izinleri tamamlanacaktır. Paylaşım izni bulunmayan kayıtlar kamuya açık depoya yüklenmeyecektir.

### Test verisi

Eğitim verisinden ayrılan ses kayıtları kullanılacaktır. Yarışmaya sunulacak test setinin veri biçimi, kaynak bilgileri ve kullanım izinleri hazırlanacaktır.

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
| F1 skoru | Gemstone testi bekleniyor |
| FPS | Ölçülecek |
| Ortalama gecikme (ms) | Ölçülecek |
| p95 gecikme (ms) | Ölçülecek |

Yarışma değerlendirme betiği ile elde edilen sonuc.json dosyasındaki sonuçlar cihaz testlerinden sonra eklenecektir.

CPU ve donanımsal hızlandırıcı karşılaştırması uygunluk ve performans testlerinden sonra değerlendirilecektir.

## Demo videosu

Gemstone O1 üzerinde gerçekleştirilecek 30-90 saniyelik kesintisiz canlı uygulamanın YouTube video bağlantısı eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

Gerçek yaşamda karşılaşılan bir erişilebilirlik ve iş güvenliği problemine uçta çalışan yapay zekâ teknolojisiyle çözüm geliştirilmesi amaçlanmıştır.

Hazır ses sınıflandırma modelinin tahliye alarmı algılama problemine uyarlanması, özel sınıflandırıcının eğitilmesi ve gerçek zamanlı görsel uyarı sisteminin geliştirilmesi projenin temel katkılarıdır.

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

## Takım ve lisans

- Takım adı: O1'in Sultanları
- Proje adı: Sessiz Hayatlar
- Kurum: Manisa Bilim ve Sanat Merkezi
- İl: Manisa
- Takım yapısı: 4 öğrenci ve 1 danışman öğretmen

### Takım üyeleri

Öğrenci isimleri ve GitHub kullanıcı adları gerekli paylaşım izinleri kontrol edildikten sonra eklenecektir.

### Danışman öğretmen

- Şaban Erkan
- GitHub: sabanerkan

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
