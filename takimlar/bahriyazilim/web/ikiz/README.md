# Bahrirota STABIL · İDA dijital ikizi

**Önce `build/STABIL-3D.html` dosyasını tarayıcıda aç.** Kayıt modunda uygulama internetsiz çalışır. Üç boyutlu sahne için WebGL 2 gerekir. Model çıktıları önceden hesaplanmış olduğundan kayıtları izlemek için Node.js, Python veya kart gerekmez.

## Dalga simülasyonu

Üst menüde **Simülasyon** düğmesiyle açılır. **Kayda dön** ile aynı ölçüm anına dönülür. Durgun, Baş, Çapraz ve Borda ayarlarını deneyin. Dört ayardan birini seçmek yüksekliği, periyodu ve yönü birlikte ayarlar. Kaydırıcılarla serbestçe değişiklik yapabilirsiniz. Her değişiklikte aynı 90 saniyelik zaman aralığı yeniden hesaplanır. Simülasyonda yön tuşları beşer saniye ilerler ve geri gider. **Hidrodinamik model** bölümünden farklı yönlerdeki hareketleri karşılaştırabilir ve 901 örnek içeren CSV dosyasını indirebilirsiniz. Her satırda SIMULATION etiketi bulunur.

**Kapsam.** Bu bölüm yalnızca bir görselleştirme ve duyarlılık deneyidir. GRU ve Doppler ağları bu kipte çalışmaz. Deney, O1'in sensör girdisini, değerlendirme kodunu, test setini ve sonuçlarını değiştirmez. Tarayıcı isteğe bağlıdır. STABIL'in kart üzerinde çıkarım yapması veya yarışma değerlendirmesi için bu ekranın açılması gerekmez. Simülasyon, canlı demo veya gerçek tekneyle yapılmış doğrulama olarak sunulmamalıdır.

### Fizik ve varsayımlar

İleri hızı sıfır kabul edilen iki gövdeli bir tekne için üç hareket hesaplanır. Bunlar düşey yer değiştirme, yalpa ve yunuslamadır. Tekneyle birlikte hareket eden eksen takımında x başa, y yukarıya, z sancağa bakar. Pozitif yalpa sancak tarafını aşağıya, pozitif yunuslama başı yukarıya taşır. Dalganın geldiği yön başa göre ölçülür.

- Çizim ölçeği için 6,05 m boy, 2,22 m gövde merkezleri arası açıklık ve 0,55 m su çekimi kabul edildi. Örnek su hattı alanı 8,46 m², kesit hacim katsayısı 0,78, su yoğunluğu 1025 kg/m³ ve bunlardan tahmin edilen kütle 3,72 t. Bunlar Bahrirota'nın ölçülmüş özellikleri değildir.
- Üç doğrusal dalga bileşeni aynı yönde yayılır. Ana açısal frekansın 1,00, 0,79 ve 1,21 katları, toplam genliğin sırasıyla %72, %18 ve %10'unu taşır. Kayıtların tekrarlanabilmesi için başlangıç fazları sabittir. Derin su bağıntısı k = ω²/g kullanılır. [MIT dalga ders notları, s. 11](https://ocw.mit.edu/courses/12-802-wave-motion-in-the-ocean-and-the-atmosphere-spring-2008/fca533a5edb5f5d3e975ec4c2e63019f_MIT12_802S08_lec03.pdf#page=11). Ekrandaki yükseklik, olası toplam tepe ile çukur farkının üst sınırıdır. İstatistiksel belirgin dalga yüksekliği olarak yorumlanamaz.
- Su hattı 24 alana bölünür. Her alanda yerel su yüksekliği ile gövdenin düşey hareketi arasındaki fark hidrostatik kuvvet değişimini verir. Etkin batma değişimi −0,55 ile +0,65 m arasında sınırlıdır. Bağıl hıza bağlı ikinci dereceden sürükleme, ek kütle, ağırlık ve kaldırma merkezleri farkı ile doğrusal sönüm hesaba katılır. Küçük açılı kuvvet denklemleri açık orta nokta yöntemiyle 100 Hz'de çözülür. 12 saniyelik başlangıç geçişi atılır. Sonuçlar 10 Hz'de saklanır. Su yüzeyinin ana dalgaları ve kuvvetler aynı bileşenlerden gelir.
- Ekrandaki açısal hız iki eksenin bileşkesinin 100 ms içindeki RMS değeridir. Gerçek kayıtlardaki üç eksenli verilerle aynı kapsamda değildir. Zaman çizelgesi karekök ölçeğindedir. Küçük grafikler son altı saniyede kendi ölçeğine göre çizilir.
- Akıntı, yatay sürüklenme, itki, sapma, dalga kırılması, çarpma ve gövdeler arası dalga etkileşimi çözülmez. Görsel küçük dalgacıklar ve köpük ek kuvvet üretmez. Katsayılar varsayımdır. Bu ekran deniz deneyi, CFD sonucu, emniyet analizi veya operasyon tavsiyesi sunmaz.

### Yeniden üretilebilir kontroller

`npm test` ile sıfır dalga dengesi, serbest hareketin sönmesi, simetri, tekrarlanabilirlik ve sayısal yakınsama sınanır. 90 senaryoda 0,10 / 0,42 / 0,60 m ile 2,6 / 3,4 / 6,0 s ve on yön kullanıldı. 0,60 m grubundaki 30 koşul 200 Hz'de de çözüldü. 100 Hz çözümüyle fark düşeyde 0,05 mm ve her iki açıda 0,003° altında kaldı. Bu karşılaştırma zaman adımının etkisini sınar. Gerçek tekneye uyumu ölçmez.

**Örnek simülasyon** için yükseklik sınırı 0,42 m, ana periyot 3,4 s ve süre 90 s alındı.

| Geliş | En yüksek mutlak yalpa | En yüksek mutlak yunuslama | Açısal hız RMS |
|---|---:|---:|---:|
| Baş 0° | 0,00° | 5,20° | 5,12 °/s |
| Sancak 55° | 5,14° | 3,03° | 5,86 °/s |
| Sancak 90° | 6,58° | 0,00° | 6,45 °/s |

### Demo ayrımı

[Uzaktan gösterim yanıtı](https://community.t3gemstone.org/t/fiziksel-t3-gem-o1-karti-olmadan-uzaktan-erisim-kullanan-takimlar-icin-demo-videosu-nasil-cekilmeli/1110) ve [canlı IMU ile yapay girdinin ayrılması hakkındaki yanıt](https://community.t3gemstone.org/t/uzaktan-o1-demosunda-canli-imu-verisi-ve-kopyaya-eklenen-cift-darbe/1090) esas alınarak bu kısım bağımsız bir inceleme ekranı olarak tasarlandı. Yarışma demosunda gerçek O1 çıktısını kesintisiz gösterin. Simülasyonun bu özel uygulaması için organizatörden ayrıca uygunluk onayı alınmadı.

## Kayıtları bir dakikada incele

1. Seyir 12 yaklaşık 7,8. saniyeden başlar. Boşluk tuşuyla duraklat. Sağdaki **GRU · Neden?** düğmesi tahmini, belirsizlik payını, ilk ölçüm fırsatını ve seçilen andaki hareketi gösterir. İlk örnekteki 500 ms ek beklemede açısal hızın RMS değeri 1,018 °/s yerine 0,683 °/s olur. Bu tek bir örnektir.
2. Sola bir karar git. Bu istekte bekleme sonunda hareket artar. STABIL bu anda ölçüm önermemiştir. Zaman çizgisindeki yeşil noktalar önerileri, kırmızı noktalar temkinli kararları gösterir.
3. **Doppler seçimi** ile tamamlanmış son 900 ms penceresindeki hız paketlerini karşılaştır. Modelin sakladığı paket yeşil görünür. Referans hız yalnız seçimden sonra hata hesaplamak için kullanılır.
4. Üst menüden **Seyir 01** ile yüksek dönüşleri veya **O1-05** ile sabit kartın gürültüsünü incele. Kamera için sürükle, tekerlekle yakınlaş veya 1–4 tuşlarını kullan. Sağ ve sol oklarla kararları gez. F tam ekranı açar.

## Veriyi nasıl okumalı?

Tekne çizimi Bahrirota için tasarlanmış temsili bir katamarandır. Fiziksel İDA'nın CAD ölçüleri, konumu, mutlak yönü, dalga yüksekliği veya gerçek itki modeli kullanılmamıştır. Kayıt ve canlı kiplerinde kıyı ve su yüzeyi görseldir. Kadran bağıl dönüşü gösterir. Tekne kayıtlarında üç eksenli jiroskop ve ivmeölçerle yaklaşık yönelim hesaplanır. O1 akışında yalnız jiroskop bulunduğundan görsel yönelime 5 saniye zaman sabitli sönüm uygulanır. Bu filtre kararları veya ölçümleri değiştirmez. Ekran araç komutu üretmez.

GRU son 20 hareket bloğuyla çalışır. Her 5 saniyede bir istek başlatılır. 100 ms hazırlığa en çok 900 ms ek bekleme eklenebilir. 1,50 °/s eşiği standart profilin ayarıdır. Hedefin gerçekleşen değeri kararın iki blok sonrasında görünür. İlk fırsat ve seçilen an arasındaki fark, gövdenin dönme hareketini ölçer. Görev sensörünün hatası ayrı değerlendirilmelidir. Doppler seçimi ayrı bir ağın kayıt sonrası işlemidir.

| Kayıt | Zaman kararı | Doppler penceresi | Daha düşük / eşit / daha yüksek hareket |
|---|---:|---:|---:|
| H2OmniX · 12 | 56 | 56 | 21 / 19 / 16 |
| H2OmniX · 13 | 126 | 126 | 52 / 38 / 36 |
| H2OmniX · 01 | 18 | 0 | 8 / 5 / 5 |
| O1-05 · Sabit | 60 | 0 | 9 / 45 / 6 |

Tablo, seçilen aralığı aynı isteğin ilk fırsatıyla karşılaştırır. Temkinli kararlar ve ilk fırsatın seçildiği durumlar dahildir. Dört kayıt aynı deney koşullarını temsil etmez. Bunlar görselleştirme için kullanılan mevcut kayıtlardır. Yeni bağımsız saha testi yapılmadı.

## O1 randevusu

**Yerel prova.** Bu klasörde `python3 bridge.py --test` çalıştır. [Yerel ekranı aç](http://127.0.0.1:8765/) ve **Canlı O1** düğmesine bas. Yapay sinyal açıkça etiketlenir ve karar üretmez. 28 örnek sonunda akış kesilir, göstergeler boşalır. Prova kapanınca Ctrl+C ile sunucuyu kapat.

**Gerçek bağlantı.** STABIL'in karttaki SPI erişimi, model dosyaları ve Python bağımlılıkları hazır olmalıdır. SPI kullanan diğer testi bitir. Terminalde KART, yetkili SSH hedefi, TAKIM_DIZINI ise karttaki takım dizini olmalıdır. Aşağıdaki komut STABIL'in mevcut T3 ortamını ve dizin yapısını varsayar. Kart erişimi bu pakete dahil değildir.

```bash
set -o pipefail
ssh "$KART" "cd '$TAKIM_DIZINI' && export PYTHONPATH=\$HOME/stabil-deps && source /opt/t3-edgeai-env >/dev/null && python3 -B -u -m src.demo10" | python3 bridge.py
```

Yerel ekranı açıp **Canlı O1** seç. Karttaki demo başlangıç kalibrasyonu dahil yaklaşık 78 saniye çalışır. Canlı kipte ICM-20948 ve GRU çıktısı kullanılır. Eşzamanlı kayıtlı seyir kanalı işlenmez. Göstergeler yeni veri gelene kadar boş kalır. Akış sona ererse, sıra atlanırsa veya veri gecikirse son ölçüm temizlenir. **Kayda dön** düğmesi görseli arşive geri alır. Yerel sunucu yalnızca 127.0.0.1 üzerinde dinler. İş bitince Ctrl+C kullan.

## Tekrar üretme ve kaynaklar

- `npm ci`, `npm test` ve `npm run build` komutları sırasıyla bağımlılıkları kurar, kayıt zamanlaması ile örnek eşlemelerini sınar ve tek dosyalık ekranı oluşturur. İlk kurulumda paket deposuna erişim gerekir.
- Hazır `src/tracks.json` ile yeniden derleme için ham seyir dosyaları gerekmez. Bu dosyayı baştan oluşturmak için STABIL 1.1 takım dizinindeki modeller, Python ortamı ve `run/dmian` altında 1, 12 ve 13 numaralı IMU 1 kayıtları gerekir. Takımın `training.fetch11` aracı prior ve confirm gruplarını indirir. Sonrasında bu klasörden `python3 prepare.py /takim/dizini` çalıştırıp testi ve derlemeyi tekrarla.
- [DMIAN · Matko Batoš ve Đula Nađ](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d) H2OmniX hareket ve Doppler kayıtlarının kaynağıdır. Apache 2.0 metni `DMIAN-APACHE.txt` dosyasındadır. Verilerden 10 Hz hareket özetleri, bağıl zamanlar, tahminler, paket hız büyüklükleri ve hata değerleri türetildi. GPS, mutlak zaman ve ham seyirler pakette yoktur.
- Kart kaydı Bahriyazılım STABIL O1-05 arşivinden gelir. Uygulama kodu takımın MIT lisansını kullanır. Three.js lisansı `THREE-LICENSE.txt` dosyasındadır.
