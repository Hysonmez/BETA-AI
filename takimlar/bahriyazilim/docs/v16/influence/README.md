# Bir seyri çıkarınca V1.6’nın avantajı kalıyor mu?

**Ana testte hareket azalması ve zamanında doğru öneri artışı, on seyrin her birini sırayla çıkardığımızda da korunuyor. Hatalı öneri sayısındaki düşüş ise tek bir seyre duyarlı.** CANOE 20-18-07 çıkarıldığında beş eksik hata, bir fazla hataya dönüşüyor. Yeni CANOE kesitlerinde bu kez 21-11-31, net altı ek hatanın ana kaynağı.

Bu geriye dönük inceleme yalnız [O1 karar izini](../board/trace.npz) ve [kesit sonuçlarını](../voyages.csv) kullanır. Model tekrar eğitilmedi, kalibrasyon yeniden yapılmadı ve yeni eşik seçilmedi. Aynı kayıtlardaki sonuçları farklı bileşimlerle tekrar saydık. Bu çalışma bağımsız çapraz doğrulama sağlamaz.

## Ana test

Farklar **V1.6 eksi V1.4 GRU** yönünde. Hareket kazancında artış, yanlış önerilerde düşüş tercih edilir. Her iki sürümde de bir istek için seçilen an, uygulama ölçümü önermese bile hareket hesabına girer. Yanlış öneri, önerilen anda ölçülen RMS açısal hızın 1,50 °/s’yi aşmasıdır. Zamanında doğru öneri hem bu sınıra hem de 900 ms ek bekleme sınırına uyar.

| Kaynak | İstek | Hareket kazancı V1.4 → V1.6 | Fark (yüzde puan) | Yanlış | Zamanında doğru |
|---|---:|---:|---:|---:|---:|
| CANOE, 8 seyir | 3.094 | %9,035 → %10,527 | +1,492 | 48 → 43 | 1.424 → 1.511 |
| Pohang, 2 seyir | 192 | %26,720 → %24,365 | −2,355 | 2 → 2 | 126 → 148 |
| Tümü | 3.286 | %9,718 → %11,062 | **+1,343** | **50 → 45** | **1.550 → 1.659** |

Kalan dokuz seyrin toplamında hareket kazancı farkı **+0,846 ile +2,025 puan**, zamanında doğru farkı **+74 ile +113**, yanlış farkı **−9 ile +1** arasında. On denemenin dokuzunda V1.6 daha az yanlış öneri verdi. Hareket açısından ilk sıradaki katkı 20-16-07’den, en büyük doğru öneri katkısı 21-11-31’den geliyor. Tek tek seyirlere bakıldığında hareket kazancı yalnız 6/10 seyirde, zamanında doğru sayısı 8/10 seyirde artıyor.

![Üstte ana testin on seyri, altta yeni dört kesit sırayla çıkarıldığında kalan hareket kazancı, yanlış ve zamanında doğru öneri farkları](influence.svg)

### En büyük kayıplar

- Pohang 04’te hareket kazancı %27,908’den %25,059’a indi. Pohang 05’te fark −1,550 puan. İki seyirde de zamanında doğru sayısı arttı. Kaynaklar aynı yönde hareket etmiyor.
- CANOE 28-14-50’de 227 istekte hatalar 6’dan 10’a çıktı, zamanında doğrular 48’den 44’e düştü. CANOE 20-18-07’nin 801 isteğinde ise hatalar 13’ten 7’ye indi. Bu ikinci seyri çıkarınca kalan 2.485 istekte 37 yerine 38 hata kalıyor.
- Ana testte en büyük tekil hareket artışı `suffix-21-14-08`, `ix=14419` isteğinde görüldü. Seçilen andaki RMS 8,974’ten 16,266 °/s’ye çıktı. İki yöntem de o anda ölçüm önermedi. Bu kayıp hareket hesabına giriyor, yanlış öneri sayısına eklenmiyor.

Ana testte **109 ek zamanında doğru** elde edilirken 352 istek bu sınıfa geçti, 243 istek bu sınıftan çıktı. Yeni doğruların 69’u daha önce geç, 7’si hatalı, 276’sı önerisizdi. İki yöntemin bekleme sınırları ve onay kuralları farklı olduğundan bu farkın tümünü sinir ağına bağlayamayız. [Tüm geçişler](transitions.csv) · [En yüksek tekil hareket kayıpları](worst.csv)

## Yeni CANOE kesitlerindeki altı ek hata

Daha önce kullanılan dört seyrin sonraki 1.032 isteğinde öneri sayısı 368’den 428’e, zamanında doğru sayısı 333’ten 404’e çıktı. Yanlış öneriler 18’den 24’e yükseldi. Verilen öneriler içinde hatalı olanların oranı %4,89’dan %5,61’e çıktı. Hareket kazancı farkı −0,033 puan.

| Seyir | İstek | Yanlış V1.4 → V1.6 | Yalnız V1.6 hatalı | Yalnız V1.4 hatalı | Net fark | Seyir çıkınca kalan hata farkı |
|---|---:|---:|---:|---:|---:|---:|
| 20-16-07 | 86 | 5 → 4 | 1 | 2 | −1 | +7 |
| 20-18-07 | 429 | 5 → 4 | 1 | 2 | −1 | +7 |
| 21-11-31 | 86 | 3 → 10 | 8 | 1 | **+7** | **−1** |
| 21-14-08 | 431 | 5 → 6 | 6 | 5 | +1 | +5 |
| Toplam | 1.032 | 18 → 24 | **16** | **10** | **+6** | |

Sekiz istekte iki yöntem de yanlış öneri verdi. Kalan **16 yeni hatanın tamamında** V1.4 öneri vermemişti. Sekizinde iki yöntem aynı anı seçti ve yalnız onay değişti. Diğer sekizinde seçilen an da farklıydı. On istekte zamanında uygun başka bir an vardı, altısında yoktu. V1.4’ün ortadan kalkan on hatasının dokuzunda V1.6 öneri vermedi, birinde zamanında doğru öneri verdi.

**21-11-31’de** toplam 86 isteğin 15’inde V1.4, 25’inde V1.6 öneri verdi. Sekiz yeni hatadan dördünde zaman seçimi aynıydı. Bu sekiz hatanın ölçülen aşım ortancası 0,168 °/s idi. Bu seyir çıkarılınca kalan 946 istekte V1.4’te 15, V1.6’da 14 hata var. Tam grup sonucu aynen korunur.

### Ölçülen değer ve karar sınırı arasındaki uzaklık

Ölçülen aşım, seçilen andaki gerçek RMS eksi 1,50 °/s. Onay payı ise 1,50 °/s eksi modelin o an için hesapladığı üst değer. Büyük onay payı, modelin üst tahmininin sınırın daha altında kaldığını gösterir.

| V1.6 hataları | Adet | Ölçülen aşım, en az / ortanca / en çok (°/s) | Onay payı, en az / ortanca / en çok (°/s) |
|---|---:|---:|---:|
| Tümü | 24 | 0,009 / 0,147 / 0,792 | 0,005 / 0,077 / 0,488 |
| Yalnız V1.6’da hatalı | 16 | 0,058 / 0,166 / 0,534 | 0,005 / 0,059 / 0,409 |
| İkisinde de hatalı | 8 | 0,009 / 0,091 / 0,792 | 0,036 / 0,108 / 0,488 |

21-11-31’de `ix=519` için iki yöntem de ilk anı seçti. GRU’nun üst tahmini 1,644 °/s olduğundan öneri çıkmadı. V1.6’nın üst tahmini 1,372 °/s idi ve ölçüm önerildi. Gerçekte 2,034 °/s ölçüldü. Bir diğer yeni hatada, 21-14-08’de `ix=14519` için V1.6 üst tahmini 1,091 °/s iken 1,591 °/s ölçüldü. Dolayısıyla bütün yeni hatalar sınırın hemen yakınındaki kararlarla açıklanamıyor. [34 eşli hata kaydı](holdout_errors.csv) · [Seyir bazında uzaklıklar](distances.csv)

## Sayım ve doğrulama

Ana gruptaki 14 kesiti 10 seyir olarak ele aldık. `suffix-` ile işaretli dört devam kesiti ana parçalarıyla birlikte dışarıda bırakıldı. Bir isteğin anahtarı grup, kesit ve `ix` üçlüsüdür. Yerel indeks başka kesitte yeniden başlayabilir. Dört yeni kesit ana testten ayrı tutuldu. On seyir on ayrı tekne anlamına gelmez.

Her alt kümede hareket kazancı, 100 × (1 − seçilen RMS toplamı / ilk fırsattaki RMS toplamı) ile baştan hesaplanır. Zamanlama, [mevcut değerlendirmedeki](../../../training/replay16.py) tanımı izler. Ana grupta karar bloklarının, yeni kesitlerde hedef bloklarının zaman farkı kullanılır. Üstteki aralıklar gözlenen en küçük ve en büyük farklardır. Örneklerin büyük bölümü tekrar kullanıldığı için bunlar güven aralığı değildir.

[Kaynaklara göre sonuçlar](families.csv) · [Her seyir](voyages.csv) · [Bir seyir çıkarıldığında kalan sonuçlar](omitted.csv) · [Özet ve dosya doğrulama değerleri](summary.json) · [Hesaplama](../../../training/influence16.py) · [Testler](../../../tests/test_influence16.py)

Takım klasöründe aşağıdaki iki komut arşiv kimliklerini, iki yöntemin eşleşmesini, sonuç tablolarını ve grafiği doğrular. Kart veya ağ bağlantısı gerekmez.

```sh
python -B -m training.influence16
python -B -m unittest -v tests.test_influence16
```
