# STABIL V2.1 · Önceden belirlenen karşılaştırma

Esas aday V2.1 temkinli. Sabit temkinli, normal V2.1, sabit normal ve V2.0 eşlenik karşılaştırmadır. Ağlar, karar eşikleri, geri bildirim ve bellek kuralları yedekteki V2.1 ile aynıdır. Hiçbir dış sonuçla ayar yapılmayacak. Bu yerel kayıt bağımsız bir zaman damgası hizmeti sunmaz.

## Kayıt ve zaman

- Önceki dört altı eksenli grubu geliştirme verisi olarak ayrı raporlarız. Yeni teknede daha önce kullanılmamış, süre ve sensör koşullarını sağlayan ilk erişilebilir seyrin ilk 60 dakikalık kesintisiz kısmına kadar bakarız. En az 30 dakika hedeflenir. Birden çok kesitte öncelik ilk uygun kesintisiz bölümdedir. Kısa kayıtlar ayrıca raporlanır. Daha önceki bir teknenin ek kesiti, yeni tekne sayılmaz.
- Altı eksen, nominal 100 Hz, derece/s ve m/s². Belgeli kat hızlardan bitmiş paketler birlikte ortalanabilir. Yeni veride 5–15 ms açık aralığı dışındaki geçişte geçmiş atılır. Eksik örnekler doldurulmaz. Süre kaynak saatine dayanır. Paket zamanı yoksa bunu belirtir ve kesintisizliği doğrulanmış saymayız. İlk iki saniye geçmiş, 100 ms hazırlık, 100 ms hedef. Yeni istekler 500 örnekte bir. Ardı ardına gelen dokuz aday. İlk hedefe göre en fazla 900 ms ve hedef açısal hız büyüklüğünün RMS değeri en fazla 1,50 °/s. Her isteğe en çok bir erken öneri. Daha sonra hiç öneri vermemek mümkündür.
- Tüm yöntemlere aynı pencereler ve ilk fırsat verilir. Sonuçlar istek kapanınca öğrenilir. İlk karar anındaki son 20 blok RMS değerinin ortancası 3 °/s ve üzeriyse hareket sert kabul edilir. Bu istatistik meteorolojik deniz durumu ölçümü değildir.

## Karşılaştırmalar

- Son 100 ms RMS, son beş blok RMS ortalaması ve sabit hızlı Kalman tahmini, her biri ilk uygun adayı seçer. Kalman her adayda son 20 blokla yeniden başlatılır. Seviye ve blok başına değişim için başlangıç değeri ilk blok ve sıfır, kovaryans birim matris, süreç varyansları 0,04 ve 0,0025, ölçüm varyansı 0,16. İki blok sonrası öngörülür. Alt sınır sıfırdır.
- V2.1 içinde kullanılan tekil geçiş ağının ham hız tahminini aynı adaylarda karşılaştırırız. Dört nokta tahmincisinde ortak izin sınırı 1,50 °/s. İkinci karşılaştırmada hepsi için aynı 0,20 °/s ek payla izin sınırı 1,30 °/s. Gerçek başarı sınırı sabit. Ham ağ ek bir eğitim almaz. Tüm tahmincilerde aynı dokuz adayda mutlak hatayı da raporlarız.
- V2.1’in temkinli ve normal profillerini aynı arama içindeki kendi sabit sürümleriyle karşılaştırırız. Tekil tahminci ve tam karar sisteminin karşılaştırılması, öğrenme katkısını tek başına ölçmez.
- Her yöntemde doğru ve hatalı öneri sayısı, çekimserlik, erişilebilir fırsat, kaçan fırsat, öneri içindeki doğruluk ve ilk fırsata göre önerilerin ortalama ve 95. yüzdelik bekleme süresi raporlanır. Payda sıfırsa oran tanımsızdır. Paired farklarda aynı kesintisiz bölüm içinde 12 ardışık istekten oluşan blokları 2.000 kez geri koyarak örnekleriz. Yüzde 2,5 ve 97,5 sınırları aynı kayıt içindeki duyarlılığı özetler. Teknenin geneline ilişkin güvence vermez.
- Eş zamanlı algılayıcılarda doğrudan gözlenen ölçüm kalitesi, hareket göstergesinden ve geçmiş sonuçlardan ayrı ele alınır. Yeterli zaman eşleşmesi yoksa o çapraz doğrulama yapılamadı olarak işaretlenir. Yerel işlemci ve kart ölçümleri ayrı tutulur.
