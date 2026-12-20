# Aynı 493 görüntüde FPS optimizasyonu

## Sonuç ve korunan sürüm

Optimizasyon adayı resmî yürütücüde iki koşuda **46,13 ve 46,03 işlem FPS** verdi. Temel sürüm aynı oturumdaki iki koşuda 25,90 ve 25,82 FPS verdi. Her koşuda çukur AP50 **0,40174025766834526**, kasis AP50 **0,8628541835378459**, ortalamaları **0,6322972206030956** ve ölçülen TIDL çağrı sayısı **597** olarak aynı kaldı.

Yayımlanmış `c305e76deaf70e04cabbe5bed5bd3f984f8773bb` sürümü korunur; bu hazırlık ayrı `codex/medimotion-fps-opt` dalındadır. Karttaki temel kopya `ea6996561edbcec34139654a2acee8747f6ab7a5` sürümüdür; bu iki commit arasında çıkarım kodu/model/veri değişmemiştir. Optimizasyon sırasında GitHub'a push, PR veya yayın yapılmadı.

## Ne değişti

- Tam kare son işlemde sabit boyutlu ağ çıktısının geçersiz/düşük skorlu satırları NumPy ile toplu süzülür. Koordinatlar toplu dönüştürülür; satır sırası, sınıf dönüşümü, eşikler, sınıf bazlı NMS ve skor sıralaması korunur. NumPy 1.26'daki önceki skaler karşılaştırma ve koordinat hassasiyeti korunur.
- NCHW float32 tensörü oluşturulurken üç renk kanalı üç CPU çalışanıyla ayrı bellek düzlemlerine kopyalanır. Bütün kopyalar bitmeden ağ çağrısı yapılmaz. Giriş piksel değerleri ve modelin görüş sayısı değişmez. Model çağrıları paralelleştirilmez.
- ONNX, INT8/TIDL artefaktları, kalibrasyon, 493 görüntü/etiket, resmî yürütücü, metrik ve zamanlama sınırları değişmedi. Sistem saatleri, güç ayarları ve sürücüler değiştirilmedi; yazılım kurulmadı. Resmî kurulum günlüklerinde bağımlılıkların mevcut paketlerden karşılandığı görüldü.

## Doğrulama ve koşullar

Ubuntu 24.04 LTS, Python 3.12.3, EdgeAI 11.0, NumPy 1.26.4 ve OpenCV 4.6.0 kullanan aynı fiziksel kartta, aynı veri dosyalarıyla çalışıldı. Mevcut demo ölçüm grupları sırasında SIGSTOP ile duraklatıldı ve kabuk EXIT tuzağıyla SIGCONT kullanılarak geri açıldı. Başka testler eşzamanlı çalıştırılmadı.

Her 493 görüntü için eski gerçek model çağrısının giriş ve çıktısı yakalandı. Yeni ön/son işlem aynı ham çıktıyla tekrar yürütüldü: giriş tensörleri birebir aynı, üç sınıfın toplam **4.272** tespiti için kutular/skorlar/sınıflar birebir aynı, farklı çıktı sayısı **0** bulundu. Bu doğrulama yaklaşık AP eşitliğinden daha güçlü bir işlevsel eşitlik kontrolüdür; farklı saha verilerinde yeni bir doğruluk ölçümü değildir. [Tam eşitlik kaydı](teslim-kanitlari/fps-opt-493/parallel_exact_parity.json).

Son seçilen kaynak dosyalarının SHA256 özetleri karttaki adayla eşleştirildi. [Kaynak özetleri](teslim-kanitlari/fps-opt-493/source-sha256.json). Aday resmî koşuları, kopyalanan temel commit üzerindeki yerel değişiklikleri doğru biçimde `commit_disi_degisiklik: true` olarak kaydeder; temiz temel commit ölçülmüş gibi sunulmaz.

| Resmî koşu | İşlem FPS | Ortalama ms | p95 ms | Yol mAP50 |
|---|---:|---:|---:|---:|
| Temel 1 | 25,90 | 38,61 | 67,77 | 0,6323 |
| Temel 2 | 25,82 | 38,74 | 67,48 | 0,6323 |
| Son aday 1 | 46,13 | 21,68 | 40,36 | 0,6323 |
| Son aday 2 | 46,03 | 21,72 | 40,22 | 0,6323 |

Ham resmî kayıtlar: [temel 1](teslim-kanitlari/fps-opt-493/baseline-1/ozet.json), [temel 2](teslim-kanitlari/fps-opt-493/baseline-2/ozet.json), [son aday 1](teslim-kanitlari/fps-opt-493/final-1/ozet.json), [son aday 2](teslim-kanitlari/fps-opt-493/final-2/ozet.json).

İlk ölçüm sırası temel–yalnız son işlem adayı–aynı aday–temel idi; yalnız son işlem adayı 42,32–42,57 FPS verdi. Ardından denenen birleşik tek iş parçacığı ayarı 33,06 FPS, OpenCV blob kopyası 38,74 FPS verdiği için seçilmedi. Son paralel kopya adayı bu araştırmadan sonra önce 46,29 ve 46,11 FPS verdi. Yalnız Türkçe açıklama/hata metinlerinin kodlaması düzeltildikten sonra, commit edilecek dosyalarla iki son kabul koşusu 46,13 ve 46,03 FPS verdi; son aday için rastgele sıralı ABBA veya istatistiksel anlamlılık iddiası yoktur. Bütün ölçümler [karşılaştırma kaydında](teslim-kanitlari/fps-opt-493/karsilastirma.json) tutulur.

## Kapsam ve tekrar çalıştırma

Bu set daha önce model/sürüm seçiminde kullanılmıştır; bağımsız nihai test değildir. Sonuç yalnız mevcut 493 görüntü için doğruluğun korunmasını ve işlem hızını gösterir. Görüntü okuma, tarayıcı yayını ve IMU bu FPS'ye dahil değildir. Kaynak 3 FPS demo akışı, yüksek FPS kamera uçtan uca hızı ve Ubuntu 22.04 referans ortam eşdeğerliği bu ölçümle doğrulanmaz.

Karttaki ayrı aday kopyasında, yeni bir sonuç klasörüyle:

```bash
cd /home/gemstone/medimotion-fps-b09PWX/parallel
CIKTI=$(mktemp -d "$HOME/medimotion-fps-tekrar-XXXXXX")
sudo python3 olcum/calistir.py --takim medimotion --cikti "$CIKTI" --sakla
cat "$CIKTI/medimotion/cikti/sonuc.json"
```

Karşılaştırılabilir hız için başka çıkarım/demo çalışmamalıdır. Resmî yürütücü, kurulumdan sonra değerlendirmeyi internetsiz çalıştırır. Mevcut kartın asıl repo ve demo dosyaları optimizasyon adayıyla değiştirilmedi.
