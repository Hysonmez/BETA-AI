# O1-11 deney günlüğü · AQUA V7.2

19 Aralık 2026 · T3 Gemstone O1 · aarch64 · TI ONNX Runtime 1.15 · Python 3.10.12

**Karar.** Su takibinde boş kap referansıyla çalışan çift görüntü ağı kullanışlı. Sıcaklık ve nem değişimi ayrı bir sensörden izleniyor. Nem tahmini yeni kayıtlarda tutarlı bir kazanç sağlamadı. Bu nedenle su alarmını, sanal fanı veya pompayı bu tahminle tetiklemiyoruz.

## Dört soruda deneyi tekrarlayın

1. **Kaynaklar değişti mi?** Takım dizininde `shasum -a 256 -c dosyalar.sha256` çalıştırın. [Deney listesi](girdi.sha256) kartın ölçüm öncesi doğruladığı dosyalar arasından kaynak, model ve A3K girdilerini seçer.
2. **Aynı tahminleri alıyor muyum?** NumPy ve ONNX Runtime kurulu ortamda `python3 -B training/kanit72.py` çalıştırın. Gerçek kesitte önce tahminler üretilir, ardından etiketler okunur. Tam hassasiyetli HDC2010 dizisi sıfır geçmişle tekrar oynatılır. Kod O1 çıktısını ve yerel sonucu karşılaştırır. Kayıtlı hızlar yalnız ölçüldükleri cihaz için geçerlidir.
3. **Kartta gerçek sensör çalışıyor mu?** [Ortam kurulumundan](../../KART.md) sonra takım dizininde `python3 -B training/sensor72.py --kaydet yeni.jsonl` komutu 180 saniye boyunca HDC2010 verisi alır. Mevcut bir dosyanın üzerine yazılmaz. Başka bir cihazda `python3 -B training/sensor72.py --tekrar yeni.jsonl` ile kontrol edilebilir.
4. **Hızlandırıcı kullanılıyor mu?** Aşağıdaki iki komut için kartta TI ortamı ve izinli TIDL erişimi gerekir. Her çıktı için yeni ad kullanın. Eşzamanlı testte iki motor da aynı kayıtlı kareleri işler. Ortam, ilgili anda kart üzerindeki sensördendir.

```bash
python3 -B training/o1_eszamanli.py --su cpu --ortam hdc --tur 2 --out yeni-cpu.json
sudo bash -c 'source /opt/t3-edgeai-env && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B training/o1_eszamanli.py --su tidl8 --ortam hdc --tur 1 --akis --out yeni-tidl.json'
```

## Hız ve görüntü kalitesi

T3'ün [değerlendirme betiği](../../../../olcum/calistir.py) standart AQUA-Net yolunu çalıştırır. O1 üzerinde [başarılı](durum.json) çalışmada ortalama **34,92 FPS**, [430/430 isabet](sonuc.json) ve **0,0812 cm** ortalama mutlak hata ölçüldü. 60 susuz ve 10 örtülü karede okuma üretilmedi. 500 çağrının tamamı TIDL sayacıyla doğrulandı. Standart ölçüm çekirdeğinin [ortam dosyasındaki](ortam.json) V5.9 etiketi korunmuştur. Bu sürüm numarası yalnız su ölçüm çekirdeğine aittir. Geçici kart kopyasında son teslim manifesti bulunmadığından dosya listesi özeti boş. [Girdi listesi](girdi.sha256) ve ortam dosyası model ile test verisinin özetlerini içerir.

**A3K ayrıca değerlendirilir.** İlk 10 kuru kare referans oluşturur. Diğer 349 kareye ağ uygulanır. 19 karede sistem ölçüm vermez. 42 etiketin hepsi ölçülebilen zamanlara denk geldiğinden hem kapsama hem hata verilir. Kayıttaki yaklaşık 12 cm geçişi 49–51. saniyelerdedir. İlk ön uyarı 41,6. saniyede geldi. Bu tek dolum için 7,4–9,4 saniyelik uyarı payıdır.

| Su yolu ve tur | Ortanca ms | p95 ms | Okuma | MAE cm | İlk eşik sn |
|---|---:|---:|---:|---:|---:|
| [CPU 1](cpu.json) | 44,82 | 67,21 | 330/349 | 0,1137 | 50,2 |
| [CPU 2](cpu.json) | 44,49 | 47,06 | 330/349 | 0,1137 | 50,2 |
| [TIDL8 1](tidl.json) | 33,46 | 54,97 | 330/349 | 0,1135 | 50,4 |
| [TIDL8 2](tidl2.json) | 33,08 | 54,00 | 330/349 | 0,1135 | 50,4 |

İki tur ortancasının ortalaması 44,655 ms’den 33,270 ms’ye indi. Azalma %25,5. Süreler ölçüm ve takip içindir. Sensör ayrı iş parçacığında 1 Hz ile çalıştı. Görüntü hazırlama, ağ aktarımı, bekleme ve ekran çizimi bu süreye dahil değil. Her turda ±0,5 cm isabet 42/42 oldu. TIDL8'de [TI alt grafik zaman sayacı](../../src/algila.py) geçerli bir işlem göstermeden çağrı sayılmaz. Bu dört tur **aynı fiziksel kaydın** tekrarıdır.

## Yeni sensör verisinde sonuçlar

1 Hz örneklenen sıcaklık ve nemden 30 saniye ilerisi tahmin edilir. Nem için 20 saniyelik değişim en az 0,15 yüzde puansa ve iki ardışık 10 saniyelik bölüm aynı yöndeyse en fazla 1 puanlık değişim eklenir. Diğer durumlarda V7.1 tahmini korunur. Bu kural önce eski O1 kaydında denendi. Yeni koşular boyunca model ve kural sabit tutuldu.

MAE sütunları sırasıyla °C ve bağıl nem yüzde puanıdır. CPU ve TIDL8 burada **su modelinin** çalıştığı motoru gösterir. Ortam modeli daima CPU üzerinde çalışır. Farklı zaman dilimlerindeki nem hatalarını hızlandırıcıyla ilişkilendirmeyin.

| HDC2010 kaydı | Hedef | Son değer | V7 | V7.1 | V7.2 |
|---|---:|---:|---:|---:|---:|
| [İlk iki tur](cpu.jsonl) | 103 | 0,0650 / 0,1977 | 0,0505 / 0,2658 | 0,0599 / 0,2178 | 0,0599 / 0,1879 |
| [Üçüncü tur](tidl.jsonl) | 32 | 0,0562 / 0,3040 | 0,0679 / 0,3544 | 0,0520 / 0,3474 | 0,0520 / 0,3042 |
| [Dördüncü tur](tidl2.jsonl) | 32 | 0,1514 / 0,1700 | 0,1557 / 0,1722 | 0,1520 / 0,1716 | 0,1520 / 0,3302 |
| Hedef sayısıyla ağırlıklandırılmış | 167 | 0,0798 / 0,2128 | 0,0740 / 0,2649 | 0,0760 / 0,2338 | 0,0760 / 0,2374 |

284 geçerli sensör örneğinden 167 hedef elde edildi. Her yeni dizide ilk dokuz örnekte geçmiş birikir, son 30 tahminin karşılığı henüz yoktur. Dört ısınma olayında uyarı payları 1, 2, 8 ve 2 saniyedir. Bunlar [medyan artışıyla tanımlanmış olaylardır](../v71/README.md). Aynı karttaki ardışık örnekler bağımsız değildir. Üç diziyi birleştirince V7.2 son değere göre sıcaklıkta %4,8 daha düşük, nemde %11,6 daha yüksek hata verdi. Dolayısıyla 30 saniyelik nem öngörüsü deneyseldir.

## Tek başına sensör koşusu

[Ayrı kayıtta](sensor.jsonl) su modeli kapalıyken aynı O1 üzerindeki HDC2010'dan 180 geçerli örnek alındı. Tam hassasiyetli girdiler Mac CPU üzerinde tekrar oynatıldı. [Kart ölçümünde](sensor.json) 141 hedef vardı. Dört ondalıkla kaydedilen V7.2 tahminlerinin kart ve Mac arasındaki en yüksek mutlak farkı 0 oldu. 69. ve 123. saniyedeki artışlar ikişer saniye erken bildirildi. Bu iki olayda deneyin kendi tanımı kullanıldı. İnsan tarafından etiketlenmiş arıza örnekleri yoktur.

| Yöntem | Sıcaklık MAE (°C) | Nem MAE (yüzde puan) |
|---|---:|---:|
| Son değer | 0,06446 | 0,05884 |
| V7 | 0,05959 | 0,10823 |
| V7.1 | 0,06203 | 0,05901 |
| V7.2 | 0,06203 | 0,06353 |

Bu kayıtta sıcaklıkta V7, nemde son değer daha iyi. V7.2 sıcaklık uyarılarını fiziksel artışa göre üretir. Tahmin hatası ve uyarı zamanlaması ayrı ölçütlerdir. Tüm yeni ölçümler aynı kart ve aynı randevudan geldi. Başka cihazlara veya tekne ortamına genelleme yapılmadı.

## Kapsam ve veri ayrımı

- [A3K ve ağ katkısı](../v71/README.md) tek gerçek doluma dayanır. Eğitim görüntüleri yapaydır. A3K tasarım kararlarını etkiledi. Sabit ağ çıktısı karşılaştırması modelin ek katkısını ölçer.
- HDC2010 kart çevresini ölçer. Kayıtlı dolumla aynı fiziksel ortama ait değildir. Nem artışından su girişi sonucu çıkarılmaz.
- Yarışma betiği yapay su dizilerini puanlar. HDC2010 deneyinin ve A3K testinin ayrı sonuçları bu puana eklenmez. Isınma eğilimi ve 42 °C deney eşiği bir yangın tespiti iddiası taşımaz.
