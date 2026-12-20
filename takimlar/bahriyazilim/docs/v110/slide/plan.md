# Kaydırmalı ölçüm deneyi

Bu deneyde 173 bilinen isteği yerinden oynatmadan yeniden işliyoruz. Her isteğin bitmiş 200. örneğinden başlayarak en çok 80 ek örnek beklenebilir. İlk karardan son karara kadar 81 aday vardır. Hedef, karar örneğinden sonraki ilk 10 okumayı hazırlığa ayırır ve izleyen 10 okumayı değerlendirir. İlk hedef 0 tabanlı 210–219 aralığıdır. Her aday için bekleme süresini hedefin son okuması ile 219. okuma arasındaki gerçek saat farkı belirler. Ortak sınırlar 1,50 °/s ve 900 ms. Karar hedef saatleri ve hareket gerçekleşmeden kesinleşir. Sonradan saptanan aşımda yeni seçim hakkı yoktur.

- Birincil araştırma kuralı, mevcut V1.9'un ortak koşulunu her yeni örnekte çalıştırır. Son 80 örneği gören FastHF ağının uygunluk tahmini en az %90, üst hareket tahmini en çok 1,50 °/s olmalı. Aynı anda son 200 örnekten oluşturulan 20 blokla V1.7 nokta tahmini de en çok 1,50 °/s olmalı. Üç koşulun ilk kez sağlandığı anda seçim biter. Model eğitimi, eşik araması ve seyir kimliği kullanılmayacak.
- Karşılaştırmalar aynı kuralla yalnız 0, 10, …, 80 adımlarını incelemek, önceki %90 ve üst değer denetimini tek başına kullanmak, daha sıkı %98 onayına da gerek duymak ve ortak koşulun iki ardışık adayda sağlanmasını istemektir. İki aday koşulu ikinci anı seçer. Hiçbiri deneyden sonra birincil kuralın yerini almayacak.
- Başlangıç hassasiyeti için aralarında 10 okuma olan 10 ayrı alt ızgara incelenir. İlk hedef, istek kimliği, son kabul edilebilir adım ve süre bütçesi sabit kalır. Ayrıca 1–9 örnek gecikmeli etkinleştirmede aynı kaydırmalı yöntemi inceleyeceğiz. Aynı hedefi tekrar bulan denemeler ayrı başarı sayılmayacak.
- Örnekler nominal 100 Hz. Karttaki ölçümle karıştırılmaması için gerçek ham saatlerle hazırlık payı, hedef süresi, örnek boşlukları ve mümkünse ayrıca tam 100 ms boyunca zaman ağırlıklı RMS hesaplanacak. Teknik hata ve geç koşulların hesabı karar kapandıktan sonra yapılacak. Adaylar arası örtüşme ve aynı fiziksel olaya denk gelen yanlış öneriler ayrıca belirtilecek.

Bu beş seyir geliştirmede görüldü. Bu çalışma bağımsız doğrulama, V1.9'un ana dokuz adımlı sonucu veya canlı donanım deneyi sayılmaz.

## Ek tanı

İlk 173 istekteki aday dağılımına bakıldıktan sonra iki ayrı tanı ekledik. Kuralı veya birincil ölçümü değiştirmiyoruz. Gerçek 10 ms sorgusunda zamanlayıcı ilk karar saatinden başlar ve 800 ms dahil son gelen okumayı kullanır. Aynı paket ikinci kez değerlendirilmez. Ayrı duyarlılık analizinde tüm kayıtta mevcut her tam 300 örneklik pencereyi olası bir istek başlangıcı olarak ele alacağız. Birbirine binen isteklerin aynı doğru veya yanlış hedefi kaç kez saydığını ayrıca göstereceğiz. Bu analiz yeni seyir veya veri sayısını artırmaz.

## Geçmiş zaman aralığına ilişkin ek tanı

İlk sonuçları gördükten sonra, kayıt saatlerindeki düzensizliğin etkisini anlamak için yalnızca 100 Hz ağının girişini yeniden örnekleyen bir kontrol ekledik. Son kapanan paketten geriye 790 ms içindeki 80 düzenli noktayı o ana kadar gelen 200 gözlemle doğrusal ara değerleme yaparak elde ediyoruz. Dışa doğru tahmine izin yok. Blok modeli, karar zamanı, on okunmamış hazırlık örneği, hedefler, saatler ve onay kuralları aynı kalıyor. Bu seçenek birincil denemenin yerini alamaz.
