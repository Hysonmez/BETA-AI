# AQUA V7.3 doğrulaması · 19 Aralık 2026

**Soru** Su eşik altında kalırsa sanal pompa yanlışlıkla çalışıyor mu? Yansıma altında çift görüntü ağını devreden çıkardığımızda ne değişiyor? Yeni sensör verisinde 30 saniye sonraki ortam tahmini son ölçümü korumaktan daha iyi mi?

[Ölçüm planı](plan.md) · [Veri ayrımı](ayrim.md) · [Kart girdileri](girdi.sha256) · [Makinece okunabilir sonuçlar](ozet.json)

Ölçümler [V7.3 kaynakları](https://github.com/batuhanmuyltlu-prog/challenge-01/commit/c61f1567116cf04af87df88ab531f83cd77a944e) üzerinde yapıldı. Bu çalışma doğrulama ekidir. Model ağırlıkları, optik işlem, takip ve eşikler değişmedi. Standart yarışma betiği ile bu deneydeki kuru başlangıçlı çift görüntü yolu ayrıdır. TIDL8 görüntü ağını çalıştırır. Optik takip, sanal pompa ve ortam tahmini CPU'dadır. Su takibinde periyodik dolum tahmini kapalıdır (`forecast_cycles=False`). Bu sonuçlar periyodik tahmin açıkken oluşabilecek ön uyarıları kapsamaz.

## 1 · Eşiği geçmeyen 30 dakikalık akış

**O1-11 · 1800,00 sn gerçek süre, 9.000 TIDL8 çağrısı.** Eşik altında 0 kesin alarm, 0 sanal pompa başlangıcı ve 1 ön uyarı gözlendi. Islak bölümde 7.498/7.500 okuma, 7.498/7.500 isabet (±0,5 cm) ve 0,0783 cm ortalama mutlak hata (MAE) ölçüldü. Görüntüler sentetik, eşzamanlı sıcaklık ve nem ölçümleri canlıdır.

| Dakika ve koşul | Okuma / 1.500 | MAE (cm) | Ön uyarıda geçen kare | Kesin alarmda geçen kare |
| --- | ---: | ---: | ---: | ---: |
| 0–5 · Gölge, kuru kap | 0 | — | 0 | 0 |
| 5–10 · Düşük seviye | 1.498 | 0,0474 | 0 | 0 |
| 10–15 · Dalga | 1.500 | 0,1472 | 0 | 0 |
| 15–20 · Yansıma | 1.500 | 0,0591 | 0 | 0 |
| 20–25 · Eşiğe yaklaşma | 1.500 | 0,0514 | 71 | 0 |
| 25–30 · Düşüş, düşük ışık | 1.500 | 0,0863 | 0 | 0 |

Ön uyarı 1216,0 sn anında başladı ve 1230,2 sn anında sona erdi. Süresi 14,2 sn.

Görüntü işleme süreleri (ortanca / %95 / en yüksek) **29,18 / 35,74 / 46,03 ms**. Planlanan kare anından işlem bitimine kadar geçen süreler 44,52 / 80,41 / 92,38 ms. 200 ms sınırını aşan 0 kare var. Tek yarım saatlik koşu, saatlik ya da günlük saha yanlış alarm oranını belirlemeye yetmez.

Her **kesin alarm**, izleyicinin `limit` durumuna girişidir. Bir saniye boyunca aynı alarmın beş kez görünmesi tek olay sayılır. Benzer şekilde `near` durumuna giriş, yükselişin sürmesine bağlı ön uyarıdır. Sanal pompa komutu ayrıca izlenir. Deneyin tümünde sınır 12 cm, simülatördeki en yüksek seviye 11,55 cm. İlk 10 referans karesi 9.000 ölçüm adımına dahil edilmedi. Aynı referans ve izleyici 30 dakika korunur.

[Zamanlı kart raporu](watch/watch.json) · [Kare kaydı](watch/water.jsonl) · [Hızlandırılmış yerel kontrol](cpu/replay.jsonl) · [Üretici ve çalıştırıcı](../../training/deney74.py)

![Yapay su seviyesi ve HDC2010 ölçümleri](akis.svg)

Turuncu kesikli çizgi üstte 12 cm eşiğini, alttaki iki grafikte 30 saniye önce üretilen tahminleri gösterir. Çizimler [akış betiği](../../training/akis74.py) ve [yansıma betiği](../../training/grafik74.py) ile kayıtların kendisinden üretilir.

**Yerel CPU karşılaştırması** Aynı senaryonun dört kolunda da 1.500 kuru karede seviye çıkmadı. 7.500 ıslak kareden 7.498'i okundu. Her kolda 1.216,0 sn anında tek bir ön uyarı başladı. Güncel ağda 1.230,2 sn anında uyarı sonlandı. Dört kolda da kesin alarm ve pompa komutu yoktu. Okunan karelerin ortalama mutlak hatası güncel ağda 0,0776 cm, ağ katkısı kapalıyken 0,0851 cm, nötr çıktıda 0,0963 cm ve geçmiş haritayla 0,0809 cm oldu. Bu ikinci hesap yerelde beklemesiz tekrarlandı. Ayrı bir 30 dakika olarak sayılmadı.

## 2 · Aynı başlangıçtan gelen 60 çift

Sanal görüntüler eğitim kodundan ayrı bir üreticiyle hazırlanır. Dört koşulda 15'er çift, her dizide 10 kuru kalibrasyon ve 90 ölçüm karesi var. 0,0 ile 13,8 sn arasında her çiftin görüntüleri birebir aynı. Sonraki karelerde su birinde durur, diğerinde 12 cm'yi geçer. Modele yalnızca görüntü gider. Referans seviye ve durum etiketlerini sonuçları hesaplarken kullanırız.

**O1-11 · TIDL8** 60/60 yapay eşik geçişi saptandı. Duruşlarda 0/60 yanlış kesin alarm oluştu. Eşiği geçecek dizilerin 0 tanesinde geçiş öncesi kesin alarm görüldü. Geçişten sonraki gecikme (ortanca / %95 / en yüksek) 0,60 / 0,80 / 1,00 sn. Duruşların 60/60'ında ön uyarı vardı. Bunların 60 tanesi ortak geçmişte başladı. Dizi sonunda devam eden ön uyarı sayısı 0. Son ortak kareden son ön uyarının bitimine kadar geçen süre 2,00 / 2,41 / 3,20 sn.

Kartta 10.560/10.800 okuma, 10.134/10.800 isabet (±0,5 cm) ve 0,2982 cm MAE elde edildi. Bu diziler 5 Hz zaman damgasıyla beklemeden işlendi. 30 dakikalık kesintisiz deneye ek süre sayılmadı. Kart ile yerel üretimde referans seviyeleri aynı. Görüntülerin SHA-256 özetleri 120 dizinin 119 tanesinde aynı çıktı. Uzun deneyin görüntü özeti iki sistemde aynı. Özet farkı olan 50 numaralı duruş dizisini kartta tekrar ürettik ve ilk kart özetiyle aynı olduğunu kontrol ettik. Fark tek pikseldeydi. Sıfırdan sayıldığında 96. karede, 33. satır ve 43. sütunda Mac RGB (162, 158, 153), O1 RGB (163, 159, 154) üretti. Bu yüzden cihazlar arasındaki farkları yalnızca sayısallaştırmaya bağlamıyoruz. Ağın katkısını aynı cihazın kendi kontrol kolları üzerinden değerlendiriyoruz.

**Doğru alarm** eşiğin ilk kez geçildiği karede veya sonrasında en az bir `limit` bildirimi gerektirir. Eşik öncesi `limit` ayrıca sayılır. Eşik altında kalan bir dizide en az bir `limit` varsa o dizi yanlış alarmlıdır. Gecikme, ilk gerçek geçiş karesinden ilk doğrulanmış alarma kadar geçen örneklenmiş süredir. Ön uyarıdan itibaren geçen süreyle karıştırılmamalıdır.

### Görüntü ağı hangi kararı değiştiriyor?

Bütün kollarda aynı optik işlem ve aynı izleyici kullanıldı. Her kontrol karesinin ağa giden girdisini güncel ağ koluyla bayt düzeyinde doğruladık. Ağ katkısı kapalı kolda tüm ham ağ çıkışlarını −24, nötr kolda 0 olarak sabitledik. Nötr oy 0,5 olduğu için optik birleştirmeyi hâlâ etkileyebilir. Geçmiş kontrolü ilk kareden sonra o ana kadarki **önceki** ağ haritalarından rastgele birini kullanır. Kontroller kayıtlı ağ haritalarıyla çalışır. Bunlar hız ölçümü için kullanılmaz.

| Yerel CPU · 120 dizi | ±0,5 cm isabet / 10.800 | Okuma | MAE (cm) | Geçiş yakalama | Yanlış alarm | Ortanca gecikme |
|---|---:|---:|---:|---:|---:|---:|
| Güncel ağ | 10.134 | 10.560 | 0,2982 | 60/60 | 0/60 | 0,6 sn |
| Ağ katkısı kapalı | 9.917 | 10.552 | 0,3053 | 60/60 | 1/60 | 0,8 sn |
| Nötr çıktı | 10.126 | 10.552 | 0,2872 | 60/60 | 1/60 | 0,6 sn |
| Geçmiş harita | 9.286 | 10.555 | 0,3291 | 60/60 | 1/60 | 0,8 sn |

Okunamayan kareler isabetin paydasında kalır. MAE yalnızca okunan karelerden hesaplanır. Güncel ağ, kapalı kola göre **217 ek isabet** elde etti. İki kolun da okuduğu 10.552 karede hata farkı −0,00718 cm. Çiftleri birlikte tutan 5.000 yeniden örneklemede yaklaşık %95 aralık −0,01035 ile −0,00437 cm. Nötr kontrole karşı fark +0,01092 cm, yani nötr kontrolün ortalama hatası daha düşük. Rastgele geçmişe karşı fark −0,03089 cm. Tek yanlış alarm farkı, genel bir üstünlük iddiası için yeterli değildir.

**İsabet farkı koşula göre değişiyor.** Her satır 15 çift ve 2.700 su karesi içerir. Her çiftte iki dizinin ilk 60 su karesi aynıdır. Bu nedenle 10.800 ölçüm adımı bağımsız gözlem sayısı değildir.

| Yerel CPU | Güncel ağ | Ağ katkısı kapalı | Nötr çıktı | Geçmiş harita |
|---|---:|---:|---:|---:|
| Düz | 2.577 | 2.536 | 2.589 | 2.404 |
| Dalga | 2.561 | 2.494 | 2.545 | 2.331 |
| Yansıma | 2.523 | 2.446 | 2.506 | 2.341 |
| Düşük ışık | 2.473 | 2.441 | 2.486 | 2.210 |

Sonuçları gördükten sonra isabet farkının belirsizliğini de çift bazında inceledik. Güncel ağ kapalı kola göre 27 çiftte daha fazla, 1 çiftte daha az isabet verdi. 32 çiftte eşitti. Fark +2,01 yüzde puan, yaklaşık %95 aralık +1,17 ile +2,98 puan. Nötr kola göre fark yalnız +0,07 puan ve aralık −0,45 ile +0,68 puan. Bu aralıklar yalnız test üreticisi içindeki değişkenliği gösterir.

**Ön uyarının bedeli** CPU'da 60 duruşun tümünde ön uyarı, henüz çiftlerin görüntüleri aynıyken geldi. 60 yükselişin tümünde de geçişten önce uyarı vardı. Duruşlarda son uyarının sona ermesi, son ortak kareden itibaren ortanca 2,0 sn, en çok 3,2 sn sürdü. Duruş dizilerinin sonunda açık uyarı kalmadı. Bu 60 karşılıksız ön uyarıyı kesin alarm sayısından ayrı raporluyoruz.

![26 numaralı çiftte yansıma sırasında iki yöntem](deney26.svg)

Grafik, sonuçlara bakıldıktan sonra inceleme için seçilen 26 numaralı çifttir. Solda su 11,544 cm'de duruyor. Ağ katkısı kapalıyken çıktı 12 cm'yi geçip sanal pompayı başlatıyor. Sağdaki gerçek geçişte iki kol da 15,2 sn anında alarm veriyor. Bu özel örneği yeni bir test olarak saymadık.

[CPU dizileri](cpu/pairs.jsonl) · [O1 dizileri](tidl8/pairs.jsonl) · [Karşılaştırma kodu](../../training/cift74.py) · [Puanlama](../../training/puan74.py)

## 3 · Gerçek su kaydında katkı

A3K tek bir gerçek dolumun geliştirme kesitidir. Toplam 359 görüntüden 10'u kuru referanstır. Kalan 349 ölçüm için sayısal okuma sayısını, 42 cetvel etiketi için hatayı hesaplıyoruz. Bunlar 42 bağımsız dolum değildir.

| Kol | Okuma / 349 | İsabet / 42 | MAE (cm) | İlk ön uyarı (sn) | İlk kesin alarm (sn) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU · Güncel ağ | 330 | 42 | 0,1137 | 41,6 | 50,2 |
| CPU · Ağ katkısı kapalı | 323 | 42 | 0,1289 | 40,0 | 53,6 |
| CPU · Nötr çıktı | 323 | 42 | 0,1292 | 40,0 | 49,2 |
| CPU · Geçmiş harita | 326 | 42 | 0,1253 | 40,0 | 53,6 |
| TIDL8 · Güncel ağ | 330 | 42 | 0,1135 | 41,6 | 50,4 |
| TIDL8 · Ağ katkısı kapalı | 323 | 42 | 0,1289 | 40,0 | 53,6 |
| TIDL8 · Nötr çıktı | 323 | 42 | 0,1292 | 40,0 | 49,2 |
| TIDL8 · Geçmiş harita | 326 | 42 | 0,1250 | 40,0 | 53,6 |

Bu kesitte ağın katkısı okunabilen kare sayısı ve ölçüm hatasında görülüyor. ±0,5 cm isabet sayısı tek başına katkıyı ayırt etmiyor. İlk alarm zamanındaki değişim, bağımsız bir geçiş etiketi olmadan tek başına üstünlük göstermez.

[CPU kaydı](cpu/a3k.json) · [TIDL8 kaydı](tidl8/a3k.json) · [Cetvel etiketleri](../../test-seti/gercek/cetvel.json)

**Diğer geliştirme dosyaları** [Sekiz özel dosyanın yerel özetleri](ek.json) yalnızca kapsama ve alarm karşılaştırmasıdır. A1 ve V1 kuru kaplarında dört kolda da okuma, ön uyarı ve alarm yoktu. A2, A3 ve V2 dosyalarında güncel ağ, katkısı kapalı kola göre sırasıyla 3, 8 ve 8 ek okuma verdi. B1, B2 ve V3 dosyalarında okuma sayısı aynı kaldı. Bu sayılar doğruluk artışını kanıtlamaz. V2 ile V3'ün ilk 52 saniyesi büyük ölçüde ortak. B2, B1 ile aynı dolumun kesilmiş sürümü. A3K da A3'ten türetilmiş bir kesit. Bu yüzden ortak başarı yüzdesi vermedik. A ve V kayıtlarında kuru başlangıç, B kayıtlarında kısmi başlangıç kullanıldı. Özel görüntüler yayımlanmadı. [İsteğe bağlı betik](../../training/ek74.py) aynı biçimdeki yerel klipler içindir.

## 4 · İleriye dönük sıcaklık ve nem sınaması

**HDC2010 · 1.800 zaman adımı, 0 eksik ölçüm, 1.761 geçerli hedef.** Sıcaklık 34,92–36,04 °C, bağıl nem %17,30–20,04 aralığındaydı. 1.800 örnek eğitim aralığı dışında kaldı. Her hedef tahmin yapıldıktan 30 örnek sonra değerlendirildi. Örnekler arası ortanca süre 1,000 sn. Deney aynı O1-11'de farklı bir zaman diliminde yapıldı. Yeni bir cihazı veya gerçek deniz ortamını temsil etmiyor.

| Yöntem | Sıcaklık MAE (°C) | Nem MAE (yüzde puan) | Sıcaklık farkı %95 aralığı | Nem farkı %95 aralığı |
| --- | ---: | ---: | ---: | ---: |
| Panel | 0,13237 | 0,14738 | — | — |
| Son ölçüm | 0,12694 | 0,18322 | -0,00397 ile 0,01326 | -0,06556 ile -0,00324 |
| Son beşin medyanı | 0,13238 | 0,19262 | -0,00922 ile 0,00768 | -0,07745 ile -0,01004 |
| Ufuk modelleri yerine medyan | 0,13314 | 0,14688 | -0,00223 ile 0,00076 | -0,00056 ile 0,00142 |
| V7 ham tahmini | 0,12903 | 0,20634 | -0,00153 ile 0,00854 | -0,09062 ile -0,02187 |

Isınma takibinde 14 eşleşen ön uyarı, 7 karşılıksız ön uyarı, 1 kaçan yükseliş ve 0 tamamlanamayan pencere vardı. Isınma olayını yazılımdaki sıcaklık artışı kuralı tanımlar. Bağımsız tehlike etiketi yoktur.

**Son ölçümü korumaya kıyasla** panelin nem hatası %19,6 azaldı, sıcaklık hatası %4,3 arttı. Sıcaklık farkının aralığı sıfırı içeriyor. Nemdeki kazanımı tek başına sinir ağına bağlayamayız. Ufuk modellerini medyanla değiştiren kontrolün nem hatası da benzer ve bu karşılaştırmada iki aralık da sıfırı içeriyor. Yeni verilerle yeniden eğitim veya eşik seçimi yapılmadı. Çalışma sırasında model seçimi geçmişe göre uyarlanmaya devam etti.

Tüm karşılaştırmalarda aynı hedefleri kullandık. Son ölçüm ve son beş ölçümün medyanı basit karşılaştırma yöntemleridir. Üçüncü kontrol, 30 ve 60 saniyelik ufuk modellerinin çıktılarını son beş örneğin medyanıyla değiştirir. Model seçimi, çevrim ve nem eğilimi kuralları korunur. Bu kontrol bütün yordamların kapatıldığı anlamına gelmez. Ortalama mutlak hata farkının işareti panel eksi kontrol olarak hesaplanır. Aralıklar 60 örneklik hareketli bloklarla 2.000 tekrardan elde edilir. Aynı oturum içindeki zaman bağımlılığı nedeniyle bunlar betimseldir.

[Canlı ölçüm ve o anda üretilen tahminler](watch/air.jsonl) · [Ortam kontrolü](../../training/ortam74.py)

## 5 · Nasıl tekrar edilir?

Takım klasöründe [bağımlılıkları](../../requirements-mac.txt) kurduktan sonra çalıştırın.

```bash
shasum -a 256 -c dosyalar.sha256
python3 -B training/kanit74.py
python3 -B training/kanit74.py --cpu
python3 -B -m unittest discover -s tests
```

İlk Python komutu ham kart kayıtlarını yeniden puanlar, giriş özetlerini denetler ve canlı sensör dizisindeki tahminleri başlangıçtan hesaplar. `--cpu` seçeneği yerel görüntü deneylerini de yeniden yürütür. Süreler yalnız ölçülen donanıma aittir. Yayımlanan kart verilerini kontrol etmek hızlandırıcıyı yeniden çalıştırmaz.

[O1 ortamı](../../KART.md) hazır ve sensör erişilebilirken boş çıktı klasör adlarıyla çalıştırın. İlk komut 30 dakika sürer. İkincisi görüntü dizilerini beklemeden işler.

```bash
sudo bash -c 'source /opt/t3-edgeai-env && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B training/deney74.py --engine tidl8 --live --folder yeni-izleme'
sudo bash -c 'source /opt/t3-edgeai-env && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B training/cift74.py --engine tidl8 --out yeni-cift'
python3 -B training/puan74.py yeni-cift
python3 -B training/ortam74.py yeni-izleme/air.jsonl
```

`water.jsonl` sütunları sırasıyla sıra numarası, geçen süre (sn), simülatör seviyesi, ölçüm (cm), durum, pompa, görüntü işleme (ms) ve hedeflenen kare anından bitişe kadar süre (ms). `pairs.jsonl` içindeki her ölçüm üçlüsü seviye, durum ve pompa bilgisini taşır. `null` eksik okumadır. `ozet.json` içindeki üçlü süreler ortanca, yüzde 95 ve en yüksek değerdir.
