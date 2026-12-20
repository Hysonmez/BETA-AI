# STABIL V1.6 · TIDL hareket ağı incelemesi

**Birinci sorun çözüldü.** Eski hareket ağı O1 üzerinde farklı girişlere aynı çıktıyı veriyordu. Sabit genişlikli düzenlemede kart ve TI x86 emülatörü, 345 geçmişe karşılık üretilen 10.350 ham değerin tamamında eşleşti. Bu sonuç TIDL8 ve TIDL16 için ayrı ayrı alındı.

**İkinci sorun sayısal doğruluk.** Kartla emülatörün aynı sonuçları vermesi, kayan noktalı CPU modelinin doğrulandığı anlamına gelmiyor. Kalibrasyon ve karar karşılaştırmasını [arşiv incelemesinde](arsiv/README.md) ayrı raporluyoruz. Bu çalışma V1.4'teki beş evrişimli hareket ağıyla yapıldı. Canlı karar veren GRU, Doppler seçicisi ve yeni sıralama modelleri ayrı bileşenlerdir.

[Tam ardışık karar denetimi](seri/README.md) O1-14 üzerinde iki kez çalıştı. Seçim öncesi CPU denetimiyle dört veri grubunda zaman ve öneri durumu özgün uyarlamalı CNN ile tamamen eşleşti. Her isteğin en az bir adımında CPU tekrarına gerek duyuldu. Ana grupta hesap süresi %31,6–33,3 arttı. Bu yüzden tek istek için CPU kullanmayı sürdürüyoruz.

**Hazır geçmişlerin toplu hesabında hız kazandık.** Aynı O1 kartında 3.286 başlangıç vektörünü puanlamak en hızlı özgün CPU seçeneğinde 922,76 ms sürdü. TIDL16 96'lı demet ve 35 eşitlikte CPU tekrarıyla süre 161,31 ms oldu. [Altı ölçümlük ortancaların oranı 5,72×](arsiv/README.md). Bu girdilerde bütün minimum konumları eşleşti. İlk vektörleri puanlamak, canlı karar sürecinin yalnızca bir bölümüdür.

## Sabit çıkışı nasıl teşhis ettik?

Her grafik için bir sıfır girdisi, 640 tek konumlu dürtü, 10 gerçek geçmişin 7 ölçeği ve eğitim dışı geliştirme verisinden 32 geçmiş kullanıldı. 743 sayısının yalnız **32 satırı** farklı gerçek hareket kaydıdır. Dürtü ve ölçekler tanı girdileridir. İlk evrişimin tek numaralı kanallarındaki son katsayılar, komşu zamanların kanallara katlanması nedeniyle sıfırdır. Bu yüzden CPU'nun 640 dürtüden 608'ine tepki vermesi beklenir. [Dürtü konumları](first.json) ve [katman değerleri](layers.csv) bu kontrolü içerir.

| Derlenen kesit | CPU yanıtı | TI x86 16 bit | O1 16 bit | O1 8 bit | O1 16 bit farklı gerçek çıktı |
|---|---:|---:|---:|---:|---:|
| 1. evrişim ve ReLU | 608 | 608 | 464 | 464 | 32 / 32 |
| 2. evrişim ve ReLU | 608 | 608 | 336 | 336 | 32 / 32 |
| 3. evrişim ve ReLU | 608 | 608 | 272 | 552 | 32 / 32 |
| 4. evrişim ve ReLU | 608 | 608 | 0 | 0 | 1 / 32 |
| Beş evrişimli özgün grafik | 608 | 608 | 0 | 0 | 1 / 32 |
| Sabit genişlikli 4×16 | 608 | 608 | 608 | 608 | 32 / 32 |
| Sabit genişlikli 16×32 | 608 | 608 | 608 | 608 | 32 / 32 |

Kesitler ayrı derlendi. İlk dört kesitin sonundaki ReLU çıktısını korumak için ek birim matrisli 1×1 evrişim kullandık. ONNX CPU'da bu ek işlemin işlevi değiştirmediğini doğruladık. Ayrı derleme nicemlemeyi ve bellek planını değiştirebilir. Tablo yazılım içindeki belirli bir sürücü hatasını ispatlamaz.

İlk kesitte kart ve emülatör arasındaki ayrışma 1×3 geçerli evrişimden itibaren görüldü. 24 kanalın tamamında ve 32 geliştirme girdisinde eşleşen konumlar şu deseni oluşturdu. Aşağıda ● eşleşmeyi, · en az bir farkı gösteriyor. İki bit derinliğinde desen aynıydı.

```text
● ● ● ● ● ● · ·
● ● ● ● · · ● ●
● ● · · ● ● ● ●
· · · · · · · ·
```

Yalnızca 4×4 evrişimin adımını değiştirmek işe yaramadı. 4×4 işlemini iki 2×2 adımlı evrişime ayırınca 32 farklı gerçek çıktı elde ettik. Buna rağmen CPU'da yanıt vermemesi gereken **32 konum da** yanıt üretti ve ters sırada sonuçlar değişti. Bu düzenlemeyi reddettik. [İki ara denemenin ölçümleri](repack.csv) karşılaştırmaya dahildir.

## Uygulanan düzeltme

1. İlk üç 1×3 evrişimde yatay genişliği koruduk. 4×10 geçmiş, 4×16 sabit alanın 1–10 numaralı sütunlarına yerleştirildi. Üç evrişimden sonra yalnızca 4–7 numaralı dört geçerli sütun kullanılır. İndisler sıfırdan başlar.
2. 2×2, adım 2, sabit seçim katsayılarıyla komşu hücreleri kanallara aldık. Ardından 4×4 filtresinin özgün ağırlıklarını aynı sıradaki 2×2 evrişime taşıdık. Bu iki işlem arasına aktivasyon konmadı. Öğrenilen bağımsız katsayı sayısı korunur. Ek sabitler ve hesap maliyeti vardır.
3. Son katmanda yalnızca girişin gerçek geçmişine karşılık gelen hücreyi aldık. Daha büyük boş alanı olan 16×32 düzenini de kontrol olarak kullandık.
4. Aynı 935 girdide yerel ONNX CPU eşdeğerliğinde azami mutlak fark 0,00001526 oldu. Bu 935 satırın 192'si kalibrasyon, 743'ü tanı içindir. 345 ayrı mühendislik geçmişinde aynı ONNX, girdi ve ikili dosyaların SHA-256 eşleşmesi kontrol edildi. O1 TIDL16 ve TIDL8 günlüklerinde on düğümün tamamının devredildiği görüldü.

İlk 345 karşılaştırması aynı kalibrasyon ve aynı girişle genişliğin etkisini gösterir. Her satırda 10 hedeften en küçük ilk tahmin puanının konumu ile ilk hedefi şimdi seçme veya bekleme durumu ayrı sayıldı. Bunlar karar sürecinin ilk adımıdır.

| O1 düzeni | CPU ile en düşük puan konumu | CPU ile şimdi seç / bekle | Ham ortalama mutlak fark | Kart ve emülatör en büyük fark |
|---|---:|---:|---:|---:|
| 4×10, iki adımlı son bölüm, TIDL16 | 37 / 345 | 255 / 345 | 2,43038 | 11,49285 |
| 4×16, sabit genişlik, TIDL16 | 332 / 345 | 342 / 345 | 0,06271 | 0 |
| 4×16, sabit genişlik, TIDL8 | 224 / 345 | 301 / 345 | 0,17193 | 0 |

Kaynaklar [4×10](verify.json), [4×16](wide.json), [16×32](tile.json) ve [dürtü deneyi](width.csv).

### Hız ve kullanım sınırı

Sabit genişlikli tek geçmişte O1'in ortanca süreleri aynı grafik üzerinde 1,378 ms CPU ve 1,526 ms TIDL16 oldu. 16×32 kontrolünde 5,380 ms CPU ve 1,588 ms TIDL16 ölçüldü. Son düzen daha fazla boş hücre hesapladığı için bu oranı uygulama hızlanması olarak kullanmıyoruz. Karar mekanizmasından bağımsız gerçek arşiv işinde özgün ONNX ve doğrudan CPU demeti esas alınır.

### Tekrar üretim

Takım klasöründe eğitim bağımlılıklarıyla `PYTHONPATH=. python3 -B docs/v16/ti/build_ti16.py run/ti16` komutu yeni bir çalışma dizini açar. Bu işlem eğitim örneklerini yeniden seçer, ağı eğitmez. Yeniden hazırlanan yerel grafikleri, tensörleri ve betikleri saklanan 59 dosya ile bayt düzeyinde eşleştirdik. `tests/test_ti16.py` içindeki dört test ağ bağlantısı ve kart gerektirmez.

- Derleyici ortamı, TI x86 11_00_06_00, AM67A, C7x 11_00_00_00, TI ONNX Runtime 1.15.0, NumPy 1.26.4. Yerel kayan nokta ölçümünde ONNX Runtime 1.21.0 kullanıldı. Görselleştirme aracı x86 ortamında bulunmadığından derleyici şema üretemedi. Offload ve çıktı kontrolleri çalıştı.
- Yalnızca bu araçları içeren ve uygun şekilde yapılandırılmış yerel bir imajda `run/ti16/host_ti16.sh` çalıştırılabilir. İlk ölçüm sırasında beşinci kesitte V1.4'te derlenen ikilileri aynen kullandık. Yeniden derleme ikili dosya özdeşliğini garanti etmez. Karşılaştırma, aynı derleme çıktısını kartta ve emülatörde kullanmayı zorunlu kılar.
- Standart katman paketi `training/bundle_ti16.py`, sabit genişlik paketi `docs/v16/ti/width_bundle_ti16.py` ile hazırlanır. Paketlerde yalnızca tanı girişi, model, TI ikilileri ve denetim betikleri bulunur. Her paket ayrı bir boş klasörde açılıp kartın izinli ortamında `sh probe16/probe16.sh` ile sınanır. Çıktı klasörünün yolu karşılaştırma betiğine `--board` ile verilir.
- [Genişletilmiş kalibrasyon](range.csv), [farklı dizilimler](order.csv), [çıkış ölçekleri](heads.csv) ve [doğrudan 4×4 kontrolü](conv.csv) yalnızca emülatör karşılaştırmalarıdır. [TI hata ayıklama yönergesi](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/debugging.md) ve [derleyici seçenekleri](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/model_compilation.md) tanı için başvuru kaynağı oldu. Buradaki sayılar bizim ölçümlerimizden gelir.
