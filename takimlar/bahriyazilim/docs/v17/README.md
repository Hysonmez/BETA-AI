# Bahrirota STABIL V1.7 · Farklı teknede ölçüm zamanı seçimi

**Ana kıyas ve dört bilinen CANOE kesiti için belirlediğimiz koşulları geçtik. H2OmniX 01–05 için geçemedik.** Bu nedenle V1.7’yi ayrı bir araştırma sürümü olarak tutuyoruz. Takımın yarışma betiği V1.4’te kaldı. Bu deneyde fiziksel bir araca veya ölçüm cihazına komut gönderilmedi.

[Çevrimdışı panel](../../STABIL-V17.html) · [Deney planı](plan.md) · [Ayar değişikliği](revision.md) · [Dondurulan dosyalar](locked.sha256) · [O1-11 ölçümü](board/v17-durum.json) · [Kararlar](board/trace.npz) · [Seyir tablosu](board/voyages.csv) · [Eşli analiz](paired/README.md)

## Neyi ölçüyoruz?

Her istekte iki karar var. İlkinde hangi anın daha sakin olacağını seçiyoruz. İkincisinde o anı ölçüm için önerip önermeyeceğimizi belirliyoruz. Hedefin üç eksenli açısal hızının kareli ortalamasının karekökü (RMS) en çok 1,50 °/s ve ilk hedefe göre ek bekleme en çok 900 ms ise olumlu öneriyi zamanında doğru sayıyoruz. Yanlış sütunu, öneri verildiği halde hareket sınırının aşılmasını gösterir.

Hareket azalması, bütün seçimlerde 100 × (1 − seçili RMS toplamı / ilk RMS toplamı) olarak hesaplanır. Çekimser kalınan seçimler de bu hesaba girer. Bir grupta yüksek hareket azalması ve sıfır öneri birlikte görülebilir. Bu ölçüt doğrudan sonar, kamera veya Doppler doğruluğunu ölçmez. Hareket sınırı deneysel bir çalışma değeridir.

## Kartta aynı isteklerle karşılaştırma

| Kayıt grubu | İstek | Hareket azalması V1.6 → V1.7 | Zamanında doğru | Yanlış | V1.7 çekimser |
|---|---:|---:|---:|---:|---:|
| Ana kıyas | 3.286 | %11,06 → %14,64 | 1.659 → 2.210 | 45 → 27 | 1.049 |
| CANOE sonraki kesitler | 859 | %12,87 → %14,72 | 517 → 606 | 11 → 11 | 242 |
| H2OmniX 01–05 | 173 | %9,08 → %14,27 | 0 → 0 | 0 → 0 | 173 |
| H2OmniX 12–13 | 182 | %6,43 → %6,85 | 84 → 88 | 2 → 1 | 93 |
| MITO 31, yönelimden türetilmiş | 535 | %19,92 → %18,24 | 7 → 5 | 0 → 0 | 530 |
| CANOE bilinen dört kesit | 1.032 | %8,51 → %13,68 | 404 → 486 | 24 → 13 | 533 |
| 85 km, ayrı yüzey teknesi | 1.910 | %7,96 → %6,31 | 19 → 17 | 0 → 1 | 1.892 |
| Seafar, ayrılmış farklı tekne | 2.852 | %1,93 → %1,53 | 2.849 → 2.849 | 0 → 0 | 3 |
| CANOE, ayrılmış iki son kesit | 561 | %6,93 → %11,21 | 67 → 44 | 23 → 5 | 512 |

V1.6 ve V1.7’de geç öneri sayısı her grupta sıfır. Bekleme maliyeti arttı. Ana kıyasta ortalama ek bekleme 255 ms’den 377 ms’ye çıktı. [Kart özetinde](board/metrics.json) V1.4 de var. Üç sürümün 11.390 isteğe ait 34.170 seçiminde Mac ve O1-11 aynı hedefi ve öneriyi verdi. İstekler aynı tekne ve seyirlerden gelebildiği için 11.390 bağımsız deney sayılamaz.

### Hatalı CANOE önerileri

Dört bilinen kesitteki hedef en az 404 doğru, en çok 18 yanlış, sıfır geçti. 486 doğru ve 13 yanlışla bu hedef karşılandı. Dört seyrin tamamında yanlış azaldı ve isabet arttı. Bu grubun sonuçlarını daha önce gördüğümüz için ikinci ayarı seçmemizde etkisi oldu.

Ayarlar dondurulduktan sonra **561 yeni istekte 23 yanlış 5’e indi**. 90 yerine 49 kez ölçüm önerdik. Öneriler içinde hata %25,56’dan %10,20’ye indi. 484 zamanında fırsattan yalnız 44’ünü yakaladık. 512 istekli kesitte 32 isabet kaybedildi, diğer 49 istekte dokuz isabet kazanıldı. Toplamda 21 eski hata ortadan kalktı, üç yeni hata çıktı. İki kesit aynı kaynağın devamı olduğundan bu verilerle tekne genellemesini kanıtlayamayız. [Ayrım ve örnekleme](blind/README.md)

#### Son iki kesitte kalan beş hata

| Kesit ve istek | Üst tahmin °/s | Gerçek °/s | V1.6 kararı | Diğer uygun anlar |
|---|---:|---:|---|---|
| 20-18-07 · 3119 | 1,391 | 1,553 | Hatalı | Sonrasında 1 |
| 20-18-07 · 5419 | 1,450 | 1,660 | Çekimser | Öncesinde 5 |
| 20-18-07 · 16119 | 1,236 | 1,702 | Hatalı | Yok |
| 20-18-07 · 21119 | 1,474 | 1,627 | Çekimser | Sonrasında 2 |
| 21-14-08 · 1119 | 1,461 | 1,591 | Çekimser | Sonrasında 3 |

[Hata dökümü](board/errors.csv) dokuz grubun tamamını kapsıyor. Üç istekte sakin an daha sonra geldi. Birinde önceki uygun anlar kaçtı. Birinde sekiz ek adımla erişilebilen hiçbir uygun hedef yoktu. Uygun hedefi olmayan 16119 numaralı istekte en iyimser üst tahmini gördük. Yalnız sınırın hemen altındaki önerileri elemek bu hatayı ortadan kaldırmaz. Alternatifler gerçekleşmiş ölçümlerden sonradan çıkarıldı. Bu bilgiler karar anında mevcut değildi.

### H2OmniX’te neden 173 istekte hâlâ sıfır öneri var?

On olası hedef içinde süre ve hareket koşullarını sağlayan en az bir hedef 20 istekte vardı. V1.7 bir adımı zaman payı olarak ayırdığı için yalnız ilk dokuz hedefi değerlendirebiliyor. Bu sınırla [19 istekte fırsat kaldı](board/opportunities.json). Yöntem onunda sakin anı seçemedi. Diğer dokuz istekte seçilen an uygundu. Altısında nokta tahmini zaten sınır üstündeydi. Üçünde belirsizlik payı öneriyi durdurdu. İki sorun birlikte görülüyor. Salt güven payı değişikliği 20 fırsatın tamamını kurtaramaz.

- [Tam hazırlıkla altı eksen](high/README.md) iki ek model kullandı. Doğrulamada seçilen kural sıfır öneri verdi. Olasılık sınırını 0,50’ye indiren deney bir isabet buldu ama CANOE’de 90 hata üretti. Kabul edilmedi.
- [Kısa hazırlıklı teyit](confirm/README.md) sekiz ek IMU okumasından sonra bir isabet ve sıfır hata verdi. Aynı anı iki yardımcı sensör doğruladı. Son gözlem ile hedefin ilk örneği arasında kayıtta 39,46 ms vardı. Hesap yaklaşık 4,98 ms sürdü. Fiziksel hazırlık ve haberleşme payı henüz ölçülmedi. Bu sonuç erken öneri hanesine eklenmedi.
- [Yerel yöntem seçimi](shadow/README.md) son 40 tamamlanmış istekten hangi modelin daha iyi çalıştığını öğreniyor. 85 km kaydında hareket azalması %11,02’ye çıktı ancak ana kıyasta üç ek hata yaptı. Bu çalışma sonradan yapılan bir Mac deneyi.

Seafar farklı bir tekneden geliyor. Her 100 ms için tek örnek var. 2.852 isteğin tamamında uygun fırsat vardı. 2.849 isabet, sakin kayıtta çalışmayı destekliyor. Dalgalı seyirde ne olacağını göstermiyor. MITO ve 85 km gruplarındaki gerilemeleri de bu yüzden ayrıca izliyoruz.

## Algoritma ve geliştirme verisi

[Ön işleme](../../src/input17.py) son 20 tamamlanmış üç eksenli jiroskop bloğunu alıyor. Her blok yaklaşık 100 ms. Arada bir hazırlık bloğu bırakılıyor. İlk hedef t+2. En fazla sekiz defa beklenebiliyor. Her bekleme adımında yalnız yeni tamamlanan blok görülüyor. Seçim kesinleştikten sonra hedef değişmiyor. Tekne kimliği, seyir numarası, koordinat ve ilerideki ölçümler ağa verilmiyor.

[Ağ](../../training/fit17.py) 64 gizli birimli üç GRU’nun ortalamasını kullanıyor. Her biri 29.898 parametre, toplam 89.694. V1.6’da 12.623 parametre vardı. Üç farklı başlangıçla 119.565 eğitim ve 23.481 geliştirme penceresi kullanıldı. Pencereler örtüşüyor. [İlk eğitimin özeti](fit-1711.json) ile [seçilen ayarlar](../../model/v17/choice.json) pakette.

[Karar ve kalibrasyon](../../src/wave17.py) ilk hedefin hareketini, üst sınırı ve beklemenin beklenen faydasını hesaplıyor. Son 40 seçimin hatasını izliyor. En az 10 gerçekleşmiş gözlemden sonra yerel hata dağılımını kullanıyor. Verilen hatalı öneriler sonraki belirsizlik payını artırıyor. Yeni kayıt ve kopmada durum sıfırlanıyor. [Teslim denetimi](../../src/service17.py) öneriyi teslim almayan uygulama için hata hesabını ayırıyor. Tahmin ile ölçüm aynı anda kullanılmıyor.

Pohang 00–02 ve DMIAN 06–09 eğitimde. Artık test sayılmayan 969 eski CANOE isteğinin beş takip kesitinden 20 ve 28 Ağustos eğitim, 21 Ağustos geliştirme için kullanıldı. Aynı seyirden zaman olarak ayrılmış parçalar bulunuyor. Bazı eski değerlendirme pencereleri ek eğitim parçasından daha erken. Bu karşılaştırma geriye dönük. [Kesit aralıkları](sources.json) ve [tekrarlanan pencere kontrolü](blind/nooverlap.json) arşivde.

İlk çalışma noktası 1.032 istekte 569 doğru ve 33 yanlış üretti. [İkinci çalışma noktasında](revision.md) geçmiş kalibrasyon grubunda tüm isteklere göre hata sınırı da uygulandı. Çarpan 0,70’ten 1,05’e çıktı. Yeni iki grupta sonuç görüldükten sonra ana model, eşik veya ağırlıklar değiştirilmedi.

### Kalibrasyonun katkısı

| Koşul | Ana kıyas doğru / yanlış | Bilinen CANOE | Ayrılmış CANOE |
|---|---:|---:|---:|
| Üç model ve yerel kalibrasyon | 2.210 / 27 | 486 / 13 | 44 / 5 |
| Aynı ağlar, yerel kalibrasyon kapalı | 2.129 / 27 | 525 / 38 | 59 / 7 |
| CANOE eğitimi almamış tek kontrol ağı | 1.392 / 35 | 297 / 16 | 17 / 9 |

[Dokuz gruptaki karşılaştırma](ablation.json) yerelde yeniden üretilebilir. İlk iki satırda hedef seçimi aynıdır. Kalibrasyon öneri kararını değiştirir. Son satırda hem eğitim verisi hem ağ sayısı değişti. Bu farkı tek başına CANOE verisine veya parametre sayısına bağlayamayız.

## O1-11 üzerinde ne çalıştı?

20 Aralık 2026. O1-11, Python 3.10.12, ayrı çalışma dizininde NumPy 1.26.4 ve ONNX Runtime 1.16.3 CPU. Denenen 1.21 kurulumu bu imajda çalışmadı. Sistem paketi kurulmadı. TIDL ölçümü yapılmadı. Yarışmanın ölçüm betiği, V1.7 girişinin kullanıldığı ayrı bir kopyada başarıyla tamamlandı. [Ham raporda](board/v17-durum.json) işlem süresi ortalama 38,34 ms, p95 72,09 ms. Aynı sırada başka tekrarlar da sürdüğü için hız kıyası yapmıyoruz. Bunlar hesap süresidir. İstenen fiziksel bekleme ayrıca ölçülür. Paket içinde commit veya yarışma sunucusu onayı iddiası yoktur.

**Canlı IMU doğrulanamadı.** İki başlatmada ICM-20948 kimliği beklenen 0xEA yerine 0x00 döndü. [18 salt okuma](board/identity.txt) aynı sonucu verdi. Doğrulama atlanmadı. Kartın arızalı olduğu bu sonuçla kesinleşmez.

[Akış dayanıklılığı](board/duration.json) için önceki O1-14’ün yaklaşık 90 dakikalık sabit kayıt verisi O1-11 CPU’da 50,12 saniyede hızlandırılmış olarak işlendi. 53.979 blok ve 1.080 istek vardı. Altı kayıp blok nedeniyle beş istek tamamlanamadı. 1.075 teslimin tamamının hedefi gözlendi, sıfır sınır aşımı vardı. Etkin adım p95 süresi 9,50 ms. Bu deney yeni bir 90 dakikalık canlı çalışma veya dalgalı deniz testi sayılmaz.

## Yeniden çalıştırma

Takım klasöründe Python 3.12, NumPy 1.26.4 ve ONNX Runtime 1.21.0 ile yerel tekrar yapıldı. Hazır ağırlıklarla bu işlemler ağ bağlantısı, PyTorch ya da fiziksel kart istemez. Yazılan sonuç dizinleri yeni olmalı.

```sh
shasum -a 256 -c docs/v17/locked.sha256
python3 -B -m unittest discover -s tests
python3 -B -m training.check17 --full
bash degerlendir-v17.sh
python3 -B -m training.paired17
python3 -B -m training.misses17
python3 -B -m training.ablation17
python3 -B -m training.shadow17
python3 -B -m training.durability17 run/duration17
python3 -B -m training.high17 --out run/high17
PYTHONPATH=. python3 -B docs/v17/confirm/audit.py --compare docs/v17/confirm/o1
python3 -B -m training.panel17 --out run/panel17.html
```

Yeni döküm almak için aşağıdaki komut kullanılabilir. `check17 --full` aynı hesaplamayı geçici dizinde yaparak kartla karşılaştırır.

```sh
python3 -B -m training.replay17 run/ayrinti17 --methods v14 v16 v17 --groups legacy fresh prior seen mito holdout external canoe17 seafar
```

Yeniden eğitim ağırlıkları değiştirir. Ayrı bir çalışma kopyasında PyTorch ve ONNX de kuruluyken `python3 -B -m training.fit17 --device mps` ve ardından `python3 -B -m training.choose17` kullanılabilir. İşlemci için `--device cpu` seçilebilir. Farklı donanımların yeniden eğitilmiş ağırlıkları eski dosya kilidini karşılamayabilir. Eski kilidi koruyarak sonuçları ayrı bir deney olarak değerlendirin.
