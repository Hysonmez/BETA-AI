# Demo akışı

Video çekilmedi. Bu metin çekim sırasıdır. Süre, FPS, F1, gecikme ve milimetre yazılmaz. Çekim 30–90 saniye, kesintisiz ve kurgusuz olur. Anlatım veya altyazı eklenebilir. YouTube kaydı liste dışı ya da herkese açık olur. Aynı bağlantı başvuru formuna ve README demo başlığına yazılır.

Çekim ancak O1 oturumu, tek kamera, V1.3 modeli ve karar motoru aynı kayıtta çalışınca yapılır. Bugünkü depo bu koşulları taşımaz.

## Akış

1. Kare, O1 kartını, tek sabit kamerayı ve enerjisiz redüktör alt montajını birlikte gösterir. Ekran `127.0.0.1` üzerindeki operatör sayfasıdır. Ağ çekimi sırasında kapalıdır.
2. Operatör bir parçayı yerleştirir. Ekranda o parçanın sınıfı ve kutusu, gözlem kaydından gelir. Beş sınıf sırası mil, rulman, pul, segman ve kapaktır. Montaj durumu model sınıfı olarak görünmez.
3. Kasitlı bir montaj hatası bırakılır. Ekran E01, E02, E03 veya E04 kodundan görüleni ve gerekçesini gösterir. Görülmeyen parça eksik diye yazılmaz. Kalibrasyon doğrulanmadan boşluk sayısı görünmez.
4. Ekran MCRA adımlarını işlem sırasıyla gösterir. `PLAN_FOUND` uygulanmış düzeltme cümlesi değildir.
5. Operatör önerilen sırayı uygular. Kapak kutusu kapatma kanıtı sayılmaz.
6. Yeni kare alınır. Verify bu kareyi ve yeni kararı, önceki plandan sonraki zaman damgasıyla değerlendirir. Kanıt yoksa doğrulanamadı kalır. Açık hata varken başarı yazılmaz.
7. Son kare ekrandaki kodu, gerekçeyi ve doğrulama durumunu okunur biçimde tutar. Test görüntüsü, modelin lehine kullanılmaz.

## Çekimde olmayacaklar

- Geliştirme makinesindeki sentetik kare, kart sonucu gibi gösterilmez.
- Ölçülmemiş FPS, P95, RAM ve Micro F1 altyazıya konmaz.
- `expected.json` ekranda açılmaz.
- Eski kare/daire denemesi bu videonun konusu değildir.
