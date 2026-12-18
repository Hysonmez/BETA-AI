# Yeni çekimler için önceden belirlenen sınama planı

Bu belge sonuç içermez. İlk karşılaştırmada bu belgeyi ekleyen Git sürümünü ve onun dosyalar.sha256 listesindeki ağırlıkları kullanacağız. Değişiklik gerekirse ilk sonucu da koruyup sonraki denemeyi geliştirme olarak işaretleyeceğiz.

| Çekim | Koşul | Başlangıç | Ne ölçülecek? |
|---|---|---|---|
| 1 | Benekli fon, kuru kap, yandan gölge | bos | Sahte seviye, ön uyarı ve eşik |
| 2 | Beyaz fon, oda ışığı, sürekli dolum | bos | Okuma oranı, hata ve 12 cm geçişi |
| 3 | Benekli fon, loş ışık, 10–11 cm’de duruş | bos | Okuma kaybı, geri çekilen ön uyarı ve yanlış eşik |
| 4 | Benekli fon, 4–5 cm başlangıç, 8 cm’de duraklama, yeniden dolum | kismi | Duraklamada uyarı ve gerçek 12 cm geçişi |

## Ortak işlem

- İlk üç çekimde ilk 5 saniye kap boş kalacak. Dördüncü çekimde ilk 5 saniye su sabit kalacak. Hızlı başlatma kullanılmayacak.
- Her dosyanın özeti (SHA-256), cetvelden belirlenen 0–15 cm alanı ve örnekleme zamanları çıkarım öncesinde kaydedilecek. Cetvel ölçüm alanının dışında kalacak. Aynı 5 Hz akış, ilk 10 kalibrasyon karesi, 12 cm eşik ve kapalı döngü tahminiyle ağ kapalı takibi, V5.9 ve çift görüntü modeli CPU’da çalışacak. Kart sonuçları ayrıca verilecek.
- Kalibrasyon hatası, başarısız çekim ve okunamayan kareler raporda kalacak. Kayıt başına yöntem seçimi, parametre ayarı veya eksik tahmini ara değerle doldurma yapılmayacak.

## Değerlendirme

İki kişi, birbirinin ve sistemin sonuçlarını görmeden, başlangıçtan 6. saniye ve sonrasında iki saniyede bir aynı kareleri 0,1 cm hassasiyetle okuyacak. Suyu göremedikleri kareleri işaretleyecekler. İki okuma varsa ortalaması hedef olacak. Okuyucuların ortalama mutlak farkı ve eksik etiket sayısı da yayımlanacak. Her geçiş için son eşik altı ve ilk eşik üstü veya eşit kare arasında 5 Hz ile ayrıca kontrol yapılacak. İki okuyucunun aralıklarını kapsayan zaman aralığı kullanılacak.

Her kayıtta kalibrasyon sonrası okuma oranını ve etiketli karelerin tamamında ±0,3 ve ±0,5 cm isabeti göstereceğiz. Eksik tahmin isabet sayılmayacak. Ortalama mutlak hatayı hem her yöntemin okuyabildiği etiketlerde hem de üçünün birlikte okuyabildiklerinde vereceğiz. Kuru kapta herhangi bir seviye üretimi ayrıca sayılacak.

İlk ön uyarı ve ilk eşik bildirimi ayrı verilecek. Geçiş aralığının öncesi erken, sonrası geç olarak saniye cinsinden raporlanacak. Gelmeyen eşik bildirimi kaçırma sayılacak. Geçiş yoksa uyarıların süresi ve sayısı raporlanacak. Aynı kabın dört kaydı, farklı ortamlarda genelleme kanıtı sağlamaz.
