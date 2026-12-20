# V1.7 · İki ayrı sınama

[Seçim planı](plan.md) hiçbir tahmin üretmeden, veri kaynağı ve zamanlama bilgisiyle hazırlandı. Modeli ve karar ayarlarını belirlerken bu pencereleri kullanmayın. İki grubun sayımlarını ayrı tutun.

| Grup | Kaynak | Ham satır | Örnek / blok | Ayrılan | Geçerli istek |
|---|---|---:|---:|---:|---:|
| seafar | Ayrı teknenin tek kaydı | 143.318 | 1 | 14 | 2.852 |
| canoe17 | 20-18-07 sonu | 256.232 | 10 | 0 | 512 |
| canoe17 | 21-14-08 sonu | 24.674 | 10 | 0 | 49 |

**Sınırları.** Seafar, farklı tekne ve farklı kayıt yöntemini birlikte değiştiriyor. Bu büyük oranda sakin seyirde güçlü sonuç, sert dalgalarda genelleme göstergesi olamaz. CANOE deneyinde 561 isteğin 512'si tek bir seyrin devamı. Bu deney zaman içinde taşınabilirliği sınar. Bağımsız tekne sayısını artırmaz. Her iki kaynak geçmiş kayıtların tekrarına dayanır.

## Seafar

Aleksander Chernyavskiy (Seafar), 2022. [Realistic GPS and IMU data, Zenodo](https://doi.org/10.5281/zenodo.6557994), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kaynakta IMU'ya atfedilen üç açı hızı sütunu `roll_rate_rad_min`, `pitch_rate_rad_min`, `yaw_rate_rad_min`. Her ekseni 180/(π × 60) ile çarparak rad/dakika değerlerini derece/saniyeye çevirdik. Kayıt cihazının ham jiroskop çıktısı olup olmadığı ve eksenlerin gövde eksenlerine tam dönüşümü belgelenmemiş. Bir örneğin üç eksenli normu, o blokta elde edilebilen tek hareket ölçümü. Frekansı 10 Hz. Blok içi ani hareketlerde 100 Hz CANOE ölçümüne göre önemli bilgi kaybı olabilir. Veri 100 Hz'e yükseltilmedi.

Göreli 100 ms ızgarasında 14 yinelenen zaman damgası ve 17 kesinti var. Beş saniyede bir başlayan 2.866 olası pencere için 31 ayrı, ardışık ve birer kez kaydedilmiş zaman damgası aradık. 14 pencere bu nedenle elendi. Bazı anomaliler aynı pencereye veya pencereler arasına düştü. Ölçümler arasında düzeltme veya enterpolasyon yapılmadı.

## CANOE

University of Toronto Institute for Aerospace Studies, Autonomous Space Robotics Lab. [CANOE, AWS Open Data](https://registry.opendata.aws/canoe/), 20 Aralık 2026 erişimi, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Daha önce kullanılan son iki [V1.6 parçası](../../v16/fast/cuts.json) ile yeni parçalar arasında iki milyon bayt bırakıldı. Önceki parçanın son tam satırı ile yeni parçanın başındaki ilk tam satır arasında sırasıyla 143,70 ve 143,84 saniye var. İki kaydın ortanca örnek aralığı 10 ms.

[Önceki seçim yordamını](../../../training/cuts14.py) koruduk. Satır 0 ve son satır, ikisi de uç parça olabileceğinden çıkarıldı. Her 500 örnekte bir 310 okumalık kesit alındı. Tekil örnekler arasında en çok 40 ms, blok sonları arasında 100 ± 60 ms kuralı uygulandı. Jiroskopta önceki sürümlerle aynı rad/s varsayımı yapıldı. Derece/saniyeye çevirdikten sonra değerlerin 1/131,072 °/s ızgarasıyla tutarlılığı denetlendi. Bu denetim üretici onayı sağlamaz. Model girdisi 10 örneğin vektörel ortalaması, hedef hareketi ise 10 örneğin üç eksenli normlarının kareli ortalamasının kareköküdür.

## Ayrım ve tekrar üretim

[Kaynak ve dosya özetleri](../../../data/blind17/sources.json) iki grubun bayt sınırlarını, lisanslarını ve SHA-256 değerlerini içerir. Yerel pakette konum, mutlak zaman, hız rotası veya ham kaynak dosyası yok. Konum içeren Zenodo kaydının tamamı yalnız yerel hazırlık için kullanıldı. Değişiklikler STABIL ekibine ait. Kaynak yazarlarının projeye destek verdiği ima edilmez.

[Ek kontrol](nooverlap.py) eğitim ve geliştirme kaynaklarının 167.623 olası iki saniyelik geçmişi ile testte her isteğin on olası başlangıcını karşılaştırır. Vektörler aynı sırada, işaretli sıfırlar eşitlenerek float32 olarak karşılaştırıldı. [Sonuç](nooverlap.json) birebir eşleşme göstermedi. Bu tarama kaydırılmış veya çok benzer hareketleri dışlayamaz. Ana ayrım kaynağın kimliğine ve iki zaman aralığının kesişmemesine dayanır.

Takım klasöründe çevrimdışı kontrol için aşağıdaki komutlar yeterli.

```sh
python3 -B -m training.blind17
python3 -B -m unittest discover -s tests -p 'test_blind17.py'
python3 -B docs/v17/blind/nooverlap.py
```

[Veri dönüştürücü](../../../training/blind17.py) modeli yüklemez. Baştan üretmek için [Zenodo üstverisini](https://zenodo.org/api/records/6557994) `zen.json`, [veri dosyasını](https://zenodo.org/api/records/6557994/files/cleaned_imu_gps_data.json/content) `seafar.json` adıyla ayrı bir hazırlık dizinine kaydedin. Her iki CANOE dosyasında da [kaynak listesindeki](../../../data/blind17/sources.json) URL'lerden 162000000 numaralı bayttan sona kadar HTTP Range kullanın. Yanıt üstbilgilerini `20-18-07.hdr` ve `21-14-08.hdr`, ham yanıtları aynı adların `.raw` uzantılı sürümleri olarak hazırlık dizinine kaydedin. Zaman aralığını denetlemek için aynı URL'lerden 142000000–159999999 aralığını ayrıca `fast-20-18-07.raw` ve `fast-21-14-08.raw` olarak önceki kesitler dizinine koyun. Çıktı dizini yeni olmalı.

```sh
python3 -B -m training.blind17 --build hazirlik --previous onceki --out yeni
```

`streams("seafar")` ve `streams("canoe17")` çıktılarında istek anında yalnız ilk 20 tamamlanmış blok kullanılabilir. Her bekleme adımı başka bir blok açar. Geri bildirim ancak seçilen hedef gözlendikten sonra kullanılabilir.
