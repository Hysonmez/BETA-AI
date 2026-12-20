# Altı eksenli IMU ile geç teyit

**H2OmniX 01–05’te asıl erken öneri sorunu sürüyor.** Bir blok hazırlık bırakan altı eksenli ağ 173 istekte hiç öneri vermedi. İlk değerlendirmeyi geçici aday olarak tutup sekiz yeni okuma daha beklediğimizde tek bir hedefi doğrulayabildik. Bu, 20 zamanında fırsatın yalnız birini yakaladı. Yöntem, hazırlık için tam bir blok isteyen bir cihazla kullanılamaz. Deneme bağımsız araştırma olarak tutuluyor.

[O1-11 dökümü](o1/summary.json) · [Kart kararları](o1/decisions.csv) · [Yerel döküm](local/summary.json) · [Yerel kararlar](local/decisions.csv) · [Ön plan](plan.md) · [Tekrar kontrolü](audit.py)

## Kayıtlar kartta nasıl işlendi?

DMIAN ve CANOE’nin daha önce incelenmiş IMU kayıtlarını O1-11 üzerinde tek istek ve tek CPU iş parçacığıyla oynattık. Bu deneye fiziksel tekne, canlı kart sensörü veya eyleyici dahil olmadı. Aynı 1.387 isteğin iki ayrı kipteki toplam 2.774 seçiminde yerel bilgisayarla kartın aday ve öneri kararları eşleşti. Üst tahminin en büyük mutlak farkı 0,00000382 °/s'den küçüktü. Zaman denetiminden geçen kayıtlar da aynıydı. Bazı ret gerekçeleri cihaz hızına göre değişti.

- **Erken karar, early10.** Her istek en fazla dokuz adım ilerler. Her adımda 80 geçmiş örneği kullanırız. Karar girdisinin sonundan sonra on ham örnek boşluk kalır. Hedef bundan sonraki on örneğin RMS açısal hızıdır. İlk aday için son geçmiş örneği 199, hedef 210–219. Olasılık en az 0,90 ve üst tahmin en çok 1,50 °/s ise ilk uygun anda öneri çıkar.
- **Geç teyit, confirm2.** İlk aşamada olasılığı en az 0,50 olan ilk hedefi kilitleriz. Bu bir öneri sayılmaz. Ardından aynı hedef için sekiz yeni örnek daha gözleriz. İlk adım örneğinde son girdi 207, 208 ve 209 boşta, hedef yine 210–219. İkinci aşamada aynı katı 0,90 ve 1,50 koşullarını uygularız. Başarısız teyit başka bir hedefle yeniden denenmez.

Ölçülen hareket 1,50 °/s'yi geçmiyorsa ve ek gecikme en erken hedefe göre 900 ms’yi aşmıyorsa öneri doğru kabul edildi. Her iki kipte aynı hareket sınırı ve gecikme geçerli. Fırsat sayımı V1.6 ile karşılaştırılabilmesi için ilk on olası hedefi kapsıyor. İki kip de dokuzuncudan sonra aramıyor.

| Grup | Kip | İstek | Fırsat | Geçici aday | Öneri | Süre reddi | Kalan doğru | Kalan yanlış |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| H2OmniX 01–05 | Erken | 173 | 20 | — | 0 | 0 | 0 | 0 |
| H2OmniX 01–05 | Geç teyit | 173 | 20 | 9 | 1 | 0 | 1 | 0 |
| H2OmniX 12–13 | Erken | 182 | 146 | — | 104 | 0 | 102 | 2 |
| H2OmniX 12–13 | Geç teyit | 182 | 146 | 134 | 86 | 19 | 66 | 1 |
| CANOE dört kesit | Erken | 1.032 | 930 | — | 211 | 0 | 209 | 2 |
| CANOE dört kesit | Geç teyit | 1.032 | 930 | 867 | 124 | 0 | 124 | 0 |

**CANOE’de sıfır hata sınırlı kapsamayla geldi.** Geç teyitte dört kesitin yalnız ikisinde öneri çıktı. 123 doğru öneri 20-18-07, bir doğru öneri 20-16-07 kesitinde. 21-11-31 ve 21-14-08 kesitlerindeki toplam 517 istekte sıfır öneri var. Geç teyit 930 fırsatın 124’ünü, yaklaşık %13,3'ünü buldu. V1.6'daki 404 zamanında doğru öneri düzeyine ulaşmadı.

### Hangi anlarda yanıldı?

| Seyir | Başlangıç bloğu | Kip | Üst tahmin (°/s) | Ölçüm (°/s) |
|---|---:|---|---:|---:|
| DMIAN-13 | 4.219 | Erken | 1,288 | 2,119 |
| DMIAN-13 | 5.969 | Erken | 0,870 | 1,785 |
| DMIAN-13 | 5.969 | Geç teyit | 1,294 | 1,785 |
| CANOE 20-18-07 | 14.219 | Erken | 1,452 | 1,537 |
| CANOE 20-18-07 | 14.519 | Erken | 1,349 | 1,539 |

DMIAN-13’te aynı hatalı hedef iki kipte de önerildi. Ağın ürettiği olasılıklar ve üst tahminler garantili sınırlar olarak kullanılamaz.

## Tek isabeti yakından inceleme

DMIAN-03’te istek 169. blokta geldi. Bir adım bekledik. 170. blokta olasılık 0,785 ve hedef 172 oldu. Teyit aşamasında 171. bloğun ilk sekiz örneğini de gördük. Olasılık 0,931, üst tahmin 1,286 °/s, ölçüm 0,816 °/s. İlk hedefe göre ek bekleme 109,87 ms. [İki yardımcı IMU'nun kayıtlarında](../../v16/predictability/blocks.npz) 0,787 ve 0,780 °/s görüldü. Merkez zamanları arasındaki fark 5,99 ve 1,17 ms idi. Bu IMU'lar model girdisi olarak kullanılmadı. Aynı bitiş anındaki 100 ms’lik kaydın RMS değeri de 0,816 °/s.

Zaman damgalarına göre son teyit girdisinden hedefin **ilk** örneğine 39,455 ms var. Kartta bu adım 4,985 ms sürdü. Yalnız bu süreyi çıkarınca yaklaşık 34,470 ms kalıyor. Kayıt zamanları kümelendiği için fiziksel örnekleme, cihaz hazırlığı ve haberleşme süreleri bu hesaptan çıkarılamaz. Deniz üstünde gerçek bir tetikleme yapılmadı.

## Süre aşımı koruması

Ölçülen CPU süresi, tek pencereyi hazırlama ve iki ağı çalıştırıp ortak tahmini üretme süresini kapsar. Disk, sensör, işletim sistemi sırası, aktüatör ve haberleşme sürelerini kapsamaz. Kartta Python 3.10.12, NumPy 1.26.4 ve ONNX Runtime 1.16.3 kullanıldı.

| Adım | Adet | Ortanca | p95 | En uzun |
|---|---:|---:|---:|---:|
| İlk ağ çağrısı, iki kip toplamı | 16.061 | 4,829 ms | 5,206 ms | 11,909 ms |
| Geç teyit | 1.010 | 4,808 ms | 5,179 ms | 6,252 ms |

Kararlar sabitlendikten sonra hedefin ilk örneğine kalan kayıt aralığını denetledik. Her hesap 20 ms’den kısa sürmeli ve bir sonraki gerekli adımı kaçırmamalı. Son gözlemden ilk hedef örneğine kadar en az 20 ms kayıt payı olmalı. 12–13’te 19 teyit bu denetimden geçmedi. Kartta 12’sinde hesap sürerken hedefin ilk örneği gelmiş olurdu. Yedisinde hesap bitse de 20 ms kayıt payı yoktu. Ham 85 doğru ve 1 hatalı öneriden geriye 66 doğru ve 1 hatalı öneri kaldı.

Sonradan bakılan zaman damgaları seçim ya da ağ girdisine verilmez. [Yazılım koruması](../../../src/confirm17.py) bağımsız bir programlanmış hedef başlangıcı verilmeden teslimi reddeder. Kayıtlı bir sensörün gelecek zamanını canlı cihazın önceden bildiğini varsaymıyoruz. Harici saat ve yeni veri alan canlı bir sistemde ayrıca kabul testi gerekir.

## Model ve sınamalar

06–09 DMIAN IMU1 eğitim için, 10–11’in ilk yarıları en iyi turu seçmek için kullanıldı. 49.728 eğitim ve 1.499 doğrulama penceresi örtüşüyor. Ayrı deniz olayı olarak sayılamazlar. Her biri 37.796 parametreli iki evrişimli ağı 1704 ve 1705 başlangıçlarıyla 22’şer tur eğittik. Çıkışta dört farklı hazırlık aralığı için hareket büyüklüğü, üst kantil, sınır altında kalma olasılığı ve iki yarım hedefin üç eksenli hız vektörlerini öğrettik. Tahminleri birimlerine geri çevirdikten sonra iki modelin ortalamasını aldık. Yerçekimi yönü pozitif Z, nominal hız 100 Hz. Eğitimde yatay düzlem rastgele döndürüldü.

- **İvmeölçer katkısı.** Altı eksenli ve yalnız jiroskoplu modeller aynı veri ve mimariyle eğitildi. [Jiroskop kontrolünde](gyro-summary.csv) 01–05’te erken ve teyitli sonuç sıfır öneri. 12–13’te erken sonuç yine 102 doğru, 2 yanlış. CANOE’de jiroskop 469 doğru ve 59 yanlış, altı eksen 209 doğru ve 2 yanlış üretti. Öneri sayısı değiştiğinden yalnız yanlış sayılarından üstünlük çıkarmıyoruz. İki ek CANOE kesitinde 516 istekten altı eksenli ağ erken bir isabet ve sıfır teyit üretti.
- **Başlangıcı kaydırma.** 01–05 kayıtları 50 farklı başlangıçla yeniden kullanıldı. [Altı eksenli geç teyit](six-summary.csv) 30 kez aynı veya komşu anları buldu. [Tekrarsız sekiz hedefin](unique-targets.csv) sekizi de hareket ve zaman sınırları içindeydi. İki ek IMU ve alternatif 100 ms zaman hesabıyla birlikte kontrol edince sekiz hedefin yedisi sınır içinde kaldı. DMIAN-05/1664 hedefinde üçüncü IMU 1,502 °/s ölçtü. Sekiz hedeften yalnızca biri ilk 173 istekte yer alıyor. Kaydırmalar bağımsız test değildir. Erken yöntem kaydırmalarda yalnız bir farklı sakin hedef buldu.
- **Çevrimiçi uyarlama.** [Ayrı deneme](adaptive-plan.md) her tamamlanmış bloktan tahmin hatası toplayarak üst sınırı güncelledi. [Benzer geçmişleri kullanan sürüm](roll-six-summary.csv) 01–05 grubunda yine öneri üretemedi. CANOE’de 494 doğru ve 37 yanlış geldi. [Jiroskop kontrolü](roll-gyro-summary.csv) 398 doğru ve 49 yanlış verdi. Hatalar hedefi aştığı için bu yöntem önerilmedi. Bu deneme ilk iki kipte kullanılmıyor.

[Kaynaklar ve lisanslar](../../../NOTICE.md) · [DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d) · [CANOE](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md)

Matko Batoš ve Đula Nađ’ın DMIAN verileri Apache 2.0, UTIAS ASRL CANOE verileri CC BY 4.0 kapsamındadır. [Kesitlerde](../../../data/confirm17/manifest.json) konum ve mutlak zaman bulunmuyor. Girdileri her istek için 168 okumayla sınırladık. Jiroskop °/s’ye çevrildi, ivmeden ilk okuma çıkarıldı, zamanlar bağıl tutuldu. CANOE birim kabulleri V1.6 ile aynı. Bu veriler önceki deneylerden biliniyordu.

## Tekrar çalıştırma

Takım klasöründe, yeni bir çıktı yolu ile çalıştırın. Kartta yalnız NumPy ve ONNX Runtime yeterli.

```sh
export PYTHONPATH=.
python3 -B -m unittest discover -s tests -p 'test_confirm17.py'
python3 -B -m training.confirm17 --out run/confirm17
python3 -B docs/v17/confirm/audit.py --compare run/confirm17
python3 -B docs/v17/confirm/audit.py --compare docs/v17/confirm/o1
```

Son iki komut seçim ve öneriyle birlikte zaman kontrolünden geçme farklarını verir. Yeniden ölçülen CPU süreleri değişebilir. Kaynaktan üretim isteğe bağlıdır. DMIAN dizini doğrulanmış 1-imu1.npy ile 13-imu1.npy dosyalarını, CANOE dizini [altı kaynak kesitini](../../v16/fast/cuts.json) içermeli. Eğitim ayrıca PyTorch ve ONNX gerektirir.

```sh
python3 -B -m training.fit_confirm17 DMIAN_DIZINI --out run/fit-confirm17
python3 -B -m training.confirm17 --rebuild DMIAN_DIZINI CANOE_DIZINI --out run/anon-confirm17
python3 -B docs/v17/confirm/sensitivity.py DMIAN_DIZINI CANOE_DIZINI
python3 -B docs/v17/confirm/rolling.py DMIAN_DIZINI CANOE_DIZINI
```
