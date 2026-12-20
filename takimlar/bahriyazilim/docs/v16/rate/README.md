# Geçmişten belirlenen filtre sonraki kesitte ne sağlıyor?

**İki model aynı oranda öneri vermedi.** %50 hedefinde 20 ms modeli iki seyir toplamında 100 ms modelinden 57 fazla zamanında doğru öneri verdi ve 9 daha az hata yaptı. Bu kazanımın tamamı ikinci seyirden geldi. İlk seyirde zamanında doğru sayısı 17 azaldı. %25 hedefinde ise toplam doğru sayısı 8 azaldı. İki seyirden genel bir üstünlük sonucu çıkaramayız.

Bu, kilitli V1.6 ana karar sistemini değiştirmeyen bir tanı çalışmasıdır. [Önceki çevrimdışı karşılaştırmada](../fast/quota.csv) bütün kesitin tahminleri sıralanarak iki modelin öneri sayısı eşitlenebiliyordu. Burada sonraki isteklerin tahminleri mevcut karara girmiyor. Canlı kart deneyi veya bağımsız yeni bir sınama yapılmadı. İki kesitin toplu sonuçları çalışma tasarlanırken biliniyordu.

## İki sonraki kesit birlikte

516 isteğin 454'ünde zamanında sakin bir ölçüm fırsatı vardı. **Hata**, seçilen hedefteki gerçek RMS açısal hızın 1,50 °/s'yi aşmasıdır. **Duyarlılık**, 900 ms içinde sakin bir hedef önerilen isteklerin fırsat bulunan isteklere oranıdır. **Kapsam**, öneri alan isteklerin bütün isteklere oranıdır. Bütün satırlarda geç öneri sayısı sıfır.

| Kapsam hedefi | Girdi | Öneri | Kapsam | Hata | Öneri başına hata | Zamanında doğru | Duyarlılık |
|---|---|---:|---:|---:|---:|---:|---:|
| Ek filtre yok | 100 ms | 228 | %44,19 | 71 | %31,14 | 157 | %34,58 |
| Ek filtre yok | 20 ms | 423 | %81,98 | 102 | %24,11 | 321 | %70,70 |
| %25 | 100 ms | 133 | %25,78 | 32 | %24,06 | 101 | %22,25 |
| %25 | 20 ms | 111 | %21,51 | 18 | %16,22 | 93 | %20,48 |
| %50 | 100 ms | 228 | %44,19 | 71 | %31,14 | 157 | %34,58 |
| %50 | 20 ms | 276 | %53,49 | 62 | %22,46 | 214 | %47,14 |

Öneriler farklı isteklere de dağılıyor. %25 hedefinde yalnız 32 istekte her iki model de öneri verdi. Bunların 21'inde seçilen zaman aynıydı. %50 hedefinde 123 ortak önerinin 39'unda zaman aynıydı. [Çakışma tablosu](overlap.csv) hangi grupların farklı olduğunu gösterir.

## Seyirler ayrı ayrı

Her sonraki kesitte 258 istek var. 20-18-07'de 208, 21-14-08'de 246 istekte fırsat vardı. Her hücrede ilk sayı 100 ms, ikinci sayı 20 ms modeline ait.

| Seyir | Hedef | Öneri | Hata | Zamanında doğru | Duyarlılık |
|---|---|---:|---:|---:|---:|
| 20-18-07 | %25 | 77 / 28 | 24 / 8 | 53 / 20 | %25,48 / %9,62 |
| 20-18-07 | %50 | 144 / 103 | 56 / 32 | 88 / 71 | %42,31 / %34,13 |
| 21-14-08 | %25 | 56 / 83 | 8 / 10 | 48 / 73 | %19,51 / %29,67 |
| 21-14-08 | %50 | 84 / 173 | 15 / 30 | 69 / 143 | %28,05 / %58,13 |

Toplam hata farkı özellikle temkinli yorumlanmalı. %50 hedefinde 20 ms modeli ilk seyirde 24 daha az hata yaptı, ikinci seyirde ise 15 daha fazla hata yaptı. İkinci seyirdeki fazladan 74 doğru öneri bu maliyetle geldi.

## Karar anında hangi bilgi var?

1. [Eşleşen iki CANOE kaydında](../fast/cuts.json) aynı seyrin ayrık parçalarını kullandık. Önceki 429 ve 431 istek ile ilgili sonraki kesitler arasında sırasıyla 143,67 ve 143,49 saniye boşluk var. Gerçek hedefler geçmişteki filtre hesabına girmiyor.
2. Her model, iki saniyelik geçmişten karar veriyor. İlk dokuz aday arasından tahmini üst sınırı en çok 1,50 °/s ve sakin kalma olasılığı en az %90 olan ilk anı buluyor. Bu olasılık gerçek başarı garantisi vermiyor. Hedefler için [asıl zaman tanımı](../fast/plan.md) korunuyor.
3. [Filtre eşikleri](thresholds.csv) önceki kesitteki tüm isteklerin dörtte birine veya yarısına karşılık gelen sıradan hesaplanıyor. 100 ms modelinde geçmişte yalnız 178/429 ve 191/431 uygun aday bulundu. Bu yüzden %50 hedefinde bu modelin 1,50 °/s sınırı değişmedi. Gevşetme yapılmadı.
4. Sonraki kesitte ilk uygun aday bu ek eşiği aşıyorsa o istek için öneri yok. Daha geç bir aday aranmıyor. Eşik ve kararlar gerçek hız ve zaman etiketleri açılmadan sabitleniyor. Gerçek fırsat hesabı on hedefin tamamını kapsıyor. [Plan](plan.md) ve [tüm sayımlar](results.csv) ayrıntıları içeriyor.

## Yerelde tekrarlama

Takım dizininde aşağıdaki komutlar önceden kaydedilmiş dört ONNX ağı ve dört kesiti kullanır. Varsayılan çalıştırma paket içindeki üç CSV'yi kontrol eder ve yazmaz. Ağ erişimi veya kart gerekmez.

```sh
python -B -m training.forward_rate16
python -B -m unittest discover -s tests -p 'test_forward_rate16.py'
```

[Bağımsız karar kontrolü](../../../tests/test_forward_rate16.py), mevcut toplu tahmin yordamıyla dokuz anın tamamını yeniden puanlar. Basit bir döngüyle ilk adayı ve geçmiş sıralamasını ayrı hesaplayarak 2.064 filtre kararını [sırayla karar veren kodla](../../../training/forward_rate16.py) karşılaştırır. Diğer kontroller geçmiş etiketlerine erişimi, erken etiket okumayı, sonraki örneklerden bilgi almayı, sıra eşitliklerini, geç hedefleri ve kesit çakışmasını sınar.
