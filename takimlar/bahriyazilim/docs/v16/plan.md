# STABIL V1.6 | Deney protokolü

20 Aralık 2026. Yerel deneme. GitHub’daki 6a5c1d0 teslimi ve V1.5 arşivleri korunur. V1.6'nın adayları test sonuçlarına göre ayarlanmaz. Önceden görülmüş kayıtlar geriye dönük tanı sağlar.

## Veriler

- V1.4 ile aynı 20 bitmiş blok, üç jiroskop ekseni. 100 ms nominal bir blok hazırlık. Karar ilerledikçe sadece yeni biten blok eklenir. İlk hedef t+2, son hedef t+11. Her istekte tek bir geri alınamaz seçim. Öneri gelmeyen anlar dahil tüm seçimler puanlanır.
- Eğitim Pohang 00–02 ve DMIAN 06–09 ile sınırlı. İki aile kayıpta eşit toplam ağırlık alır. 3 sabit tohum 1601, 1602, 1603. Pohang 03 ve DMIAN 10–11 ilk yarısı geliştirme, ikinci yarısı hata kalibrasyonu. Aynı isteğin gelecek bloğu karar girdisi olamaz. Yerel güncelleme yalnız geçmiş, tamamlanmış ve o anda ölçülmüş sonuçlarla yapılır. Seyirler arası durum taşınmaz.
- Dondurulmuş eski kıyas. 3.286 ana istek, 859 sonraki CANOE, H2OmniX 01–05 ve 12–13, MITO 31. Eski sonuçlara önceden bakıldı. Tüm farklar ayrı ayrı gösterilir. MITO yönelim farkıyla elde edilen yardımcı veridir.
- Yeni genel sınama. Karar kodu, çalışma noktası, model ve eşikler sabitlendikten sonra CANOE 20-16-07 ve 21-11-31 için 81.000.000–86.999.999, 20-18-07 ve 21-14-08 için 110.000.000–139.999.999 bayt aralıkları. Önceki son kesitle en az 2 s boşluk ve kaynak boyutları doğrulansın. Aynı dört seyrin daha önce kullanılmamış kısımları. Eğitim ya da seçim amacıyla kullanılmaz. Her denemede 310 örnek, 500 örnekte bir yeni istek. Geçersiz aralıklar ve ulaşılamayan kaynaklar raporlanır.
- Salt geçmişle belirlenen ortak istekler ve geliştirmede eşitlenen uyarı sayıları V1.4 incelemesindeki haliyle korunur. Ek yöntemler araştırma içindir.

## Hipotez ve karar

1. Liste sıralaması ve bir adım daha beklemenin beklenen faydasını öğrenmek, her adımda yalnız en düşük hız tahminini seçmeye kıyasla bekleme ve isabet dengesini iyileştirebilir. Tahmin, sıralama ve bekleme katmanlarını aynı ağırlıklarda karşılaştır. Aday için 8 ek adım sınırı 9. adımdaki örnekleme sapmasına karşı bir blok ayırır. Aynı sınırla önceki GRU da ölçülür.
2. Sonuçlar geldiğinde tekneye ait ölçeklenmiş tahmin artıklarına göre uyarlanan bir üst sınır, ilk öneri kalitesini koruyarak kapsama sağlayabilir. Kilitli ve uyarlamalı yollar ayrı raporlanır. Geliştirmede seçilip dondurulan birincil aday ile diğer keşif satırlarını ayır.
3. Hata sınırı 1,50 °/s, ek bekleme en çok 900 ms. Fiziksel limit ve geç tanımı değişmez. Hareket azalması 100 × (1 − seçilen hareketlerin toplamı / ilk hareketlerin toplamı). Doğru ve zamanında öneri iki koşula birlikte uymalı. Klasik son değer, frekans, doğrusal karşılaştırmaları aynı isteklerde raporla. Aynı seyrin devamını ayırmadan eşli seyir örneklemesi, 5.000 tekrar.
4. Aday V1.4’ü ancak ana ve sonraki CANOE gruplarında kazanç en fazla 0,50 yüzde puan gerilerse, hiçbir eski grupta hatalı veya geç öneri sayısı artmazsa, doğru ve zamanında öneri toplamı düşmezse ve H2OmniX 01–05’te en az bir doğru erken onay verirse geçebilir. Yeni CANOE parçalarında aynı hareket ve hata kontrolleri de aranır. Başarısızlık durumunda yarışma komutu değişmez. Hızlandırıcı için ham çıktı, gerçek karar eşdeğerliği ve aynı iş yükünde hızlanma ayrıca gereklidir.
5. Sabit O1 üzerindeki canlı IMU, donanım erişimi ve gecikme sınamasıdır. Kayıtlı tekne verisi ayrı gösterilir. Yapay uyarımlar gerçek hareket verisi gibi kullanılamaz. Eğitim, çözümün çalışma anı ve görselleştirme ayrılır. Fiziksel hareketli teknede veya sensörün ölçüm doğruluğunda başarı iddiası kurulmaz.
