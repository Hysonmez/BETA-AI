# 20 ms ayrıntı neden tek başına çözüm olmuyor?

Üç eksenin yönünü değiştirdiğimizde etkilenmeyen özellikleri iki saniyelik geçmişten çıkardık. Bir ağ grubuna her 20 ms'deki hareketi, diğerine aynı kaydın 100 ms ortalamalarını tekrar ederek verdik. Girdi boyutu aynı kaldı. Her iki durumda da karar adımı 100 ms. Bu deney [ana ağın](../README.md) dışındadır. Üçüncü bir cihaz veya kamera gerektirmez.

Her koşul iki başlangıçla eğitildi. Tahmin edilen üst kantil en çok 1,50 °/s ve bu hareket sınırı içinde kalma olasılığı en az %90 olduğunda ilk uygun aday seçilir. Bu, gerçekleşen hatanın %10 ile sınırlandığını göstermez. Aşağıdaki yanlışlar bu farkı görünür kılar. Hiç öneri verilmeyen isteklere de bakılmalıdır.

| Kesit | Girdi | İstek | Öneri | Sınır üstü | Zamanında doğru |
|---|---|---:|---:|---:|---:|
| H2OmniX 01–05 | 100 ms | 173 | 0 | 0 | 0 |
| H2OmniX 01–05 | 20 ms | 173 | 0 | 0 | 0 |
| H2OmniX 12–13 | 100 ms | 182 | 87 | 3 | 84 |
| H2OmniX 12–13 | 20 ms | 182 | 95 | 3 | 92 |
| CANOE yeni | 100 ms | 1.032 | 472 | 121 | 351 |
| CANOE yeni | 20 ms | 1.032 | 684 | 132 | 552 |
| CANOE sonraki | 100 ms | 516 | 228 | 71 | 157 |
| CANOE sonraki | 20 ms | 516 | 423 | 102 | 321 |

Son iki 258 görevlik kesit dört model sabitlendikten sonra alındı. Aynı teknedeki önceki kayıtlardan 143 saniyeden fazla ayrılmış durumdalar. O1-14 ve yerel makinede her satırın sayımları eşleşti. Ayrıntılı zaman bilgisi H2OmniX 01–05’te tüm adaylardaki ortalama mutlak hatayı 2,714’ten 2,099 °/s’ye indirdi. Hareket seviyesi hâlâ ilk öneriyi desteklemiyor.

**Aynı öneri sayısında ne olur?** İlk uygun seçimden sonra verilmiş önerileri, üst tahmini en küçük olandan başlayarak sıraladık. Her iki yöntemden de eşit sayıda öneri aldık. 1.032 görev içinde en düşük 472 üst tahminde 121 ve 81 hata, 516 görev içinde en düşük 228 üst tahminde 71 ve 55 hata gördük. Bu kontrol, bütün kayıtlar bittikten sonra sıralama gerektirir. Operasyonel bir karar kuralı olamaz.

**Yalnız daha önceki seyir parçasıyla ne olur?** [İleri yöndeki kontrol](../rate/README.md) öneri oranını geçmişten ayarlıyor. %50 hedefine göre doğru öneri 157’den 214’e çıkıyor ve hata 71’den 62’ye iniyor. Ancak iki yöntemin gerçek öneri sayıları farklı ve bir seyirde doğru öneriler düşüyor. Birincil aday bu sonuçlara göre değiştirilmedi.

[Plan](plan.md) · [Kayıt aralıkları](cuts.json) · [Ham sonuçlar](results.json) · [Eşit sayıda öneri](quota.csv) · [Girdi işlemleri](../../../src/fast16.py)

```sh
python3 -B -m training.fast16
python3 -B -m training.quota16 --out run/fast-quota.csv
```
