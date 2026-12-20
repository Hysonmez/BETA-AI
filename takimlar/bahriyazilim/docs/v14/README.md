# STABIL 1.4 · Hangi ölçümü beklemeye değer?

**Karar** · Ana yarışma komutu CPU’da mevcut GRU’yu kullanır. Yeni ağ hareketli H2OmniX kayıtlarında daha sakin anlar seçti. Ancak ön onay sayısını artıramadı. Ana testte ve sonra alınan dört CANOE kesitinin her birinde GRU önde. Yeni yöntemi deneysel olarak saklıyoruz. En büyük uygulama kazancı, tamamlanmış Doppler kayıtlarını daha hızlı inceleyebilmek.

[Çevrimdışı panel](../../STABIL-V14.html) · [Deney planı](plan.md) · [Karar kuralları](kurallar.md) · [Sabitlenen dosyalar](lock.sha256) · [Tam tablolar](summary.json) · [O1 resmî betik çıktısı](board/durum.json)

## Hareket ve ölçüm önerisi

Bir istek geldiğinde son iki saniyedeki 20 tamamlanmış jiroskop bloğu kullanılabilir. Bir blok hazırlığa ayrılır. İlk olası hedef t+2, sonuncu t+11. Her yeni adımda yalnız o ana kadar gelen veriler okunur. Her yöntemin seçtiği tek an kesindir. Öneri verilmese bile o anın gerçekleşen hareketi puana girer. Yüzde değeri, 100 × (1 − seçilen hızların ortalaması / ilk fırsat hızlarının ortalaması) olarak hesaplanır. Başlangıç anları ve 1,50 °/s sınırı ortaktır.

| Grup | İstek | GRU | Sönümlü eğim | CNN | Kalibre CNN | Hibrit | GRU öneri / yanlış | Hibrit öneri / yanlış |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ana tekrar | 3.286 | %9,72 | %0,26 | %4,73 | %4,73 | %9,02 | 1.675 / 50 | 1.362 / 52 |
| H2OmniX 01–05 | 173 | %12,01 | %2,41 | %15,00 | %15,00 | %14,93 | 0 / 0 | 0 / 0 |
| H2OmniX 12–13 | 182 | %7,74 | %0,72 | %1,58 | %1,58 | %7,83 | 76 / 3 | 69 / 3 |
| CANOE yeni kesitler | 859 | %11,46 | −%1,71 | %5,02 | %5,02 | %9,55 | 477 / 18 | 388 / 15 |
| MITO 31, açıdan türetilen hız | 535 | %18,11 | −%1,42 | %11,91 | %11,91 | %17,42 | 1 / 0 | 2 / 1 |

CPU üzerinde yerel ve O1 seçimleri beş yöntemin her birinde 5.035/5.035 eşleşti. Satırlar farklı kaynak ve ölçüm koşullarından geliyor. Hepsini tek bir başarı yüzdesinde birleştirmiyoruz. Resmî betik yalnız ilk satırın GRU sonucunu üretir. Bu betiği ekip çalıştırdı. Sonuç bir jüri notu değildir.

**Gecikme sınırı** · Dokuz ek blok nominal 900 ms eder. Düzensiz örneklemede daha uzun sürebilir. Ana tekrarda GRU’nun 75, hibritin 49 önerisinde iki karar bloğu arasındaki gerçek fark 900 ms'yi geçti. Yeni CANOE kesitlerinde hedef zamanlarına göre 22 ve 17 geç öneri görüldü. Yanlış öneri sütunu yalnız hareket sınırını sayar. Eski testte hedef zamanları mevcut olmadığı için karar bloğu süresi kullanılır. Katı bir süre garantisi verilmiyor.

### H2OmniX’te sıfır ön onay neden devam ediyor?

173 isteğin 152’sinde on bloğun hiçbiri 1,50 °/s veya altında değildi. 21 istekte olası bir fırsat, bunların 20'sinde 900 ms içinde en az bir fırsat vardı. GRU dört, hibrit beş kez uygun bloğu seçti. Hibritin bu beş andaki düzeltilmiş tahminleri en az 1,82 °/s, üst tahminleri en az 3,49 °/s, uygunluk olasılıkları en çok %26,8 idi. Sistem yüksek hareketli bölgelerde kısa sakin aralıkları güvenilir şekilde öngöremedi. Basit eğim kuralı burada tek bir doğru ön onay verdi. Aynı kuralın ana testte 223 yanlış onayı var.

Sürekli kayıt yapan bir sensör varsa [tamamlanmış blok seçimi](../../training/archive11.py) bu 20 fırsatı sonradan bulur. İkinci IMU bunların 18'inde, üçüncü IMU 17'sinde sınır içi ölçüm verdi. Bu işlem ölçüm başlamadan izin gerektiren bir cihaza erken uyarı sağlayamaz. [Ayrıntılar](diagnostics.json)

### Yeni model ve kalibrasyon

- [Eğitim](../../training/fit14.py) Pohang 00–02 ve DMIAN 06–09 ile yapıldı. Toplam 91.595 örtüşebilen eğitim penceresi var. Geliştirme için Pohang 03 ve DMIAN 10–11 ayrıldı. İki kaynak dengeli örneklendi. 15 eğitim turunda en düşük doğrulama kaybı son turdaydı. [Eğitim kaydı](fit.json)
- Beş evrişimli ağ, 10 hedefin her biri için RMS açısal hız kestirimi, sınır içinde kalma olasılığı ve 0,90 koşullu kantili öğrenir. Üst tahmin deneysel bir dağılım ölçüsüdür. Yeni CANOE verisinde ilk hedefin kapsaması %74,62, H2OmniX 01–05’te %87,28. Nominal %90 her koşulda sağlanmadı.
- [Kalibrasyon](../../src/policy14.py) son 32 seçilmiş ve sonucu ulaşmış isteğin hatalarını tutar. İlk dört sonuçtan sonra ölçek, olasılık ve üst hata düzeltmesi uygulanır. Bu işlem saf CNN’de sıra düzenini korur. Ana testte yanlış öneriler 115’ten 65’e, toplam öneriler 1.682’den 1.185’e indi. Güvenilirlik ve kapsama birlikte değerlendirilmelidir.
- [15 ağırlık denemesinde](grid.json) geliştirme ölçütüne göre GRU %45, CNN %30 ve sönümlü eğim %25 seçildi. 173 isteğin sonuçları ve yeni kesitler görüldükten sonra ağırlıklar değiştirilmedi. Üretim sınırı [Advice](../../src/advice14.py) içinde. İsteğe bağlı deneysel çıktı ana kararı değiştirmez. Eylemler ÖLÇ, BEKLE ve ÇEKİMSER. Fiziksel tetikleyiciye komut gönderilmez.
- Aynı ilk hedefte hareket tahmini MAE, yeni CANOE’de GRU için 0,273, CNN için 0,342, son vektör için 0,348 °/s. H2OmniX 01–05'te sönümlü eğim 3,35, GRU 3,82, CNN 3,83 °/s. Hata ölçütü ve an seçme kazancı farklı soruları yanıtlar.

## Ayrı veri ve belirsizlik

[CANOE](https://registry.opendata.aws/canoe/) için daha önce kullanılan dört seyirde önceki son kayıttan 329,6–471,2 saniye sonraki aralıklar alındı. Bu aralıklar model ve politika geliştirmeye girmedi. Aynı tekne ile aynı seyirlerde daha sonraki bölümlerdir. H2OmniX 01–05 ve 12–13 önceki sürümlerde incelendi.

[MITO 31](https://data.mendeley.com/datasets/pz37h8vtjt/1) farklı bir teknedir. Serbest sürüklenme, yüksek hız ve dönüşü içeren üç dosyanın tamamında 543 adaydan 535’i veri sürekliliğini sağladı. PRDID yönelimlerinden Z-Y-X dönüş matrisleriyle ardışık iki gözlem arasındaki gövde açısal hızı hesaplandı. 100 ms kutularına yalnız bitiş anı geçmiş farklar alınır. Kutu başına 3–6 örnek aranır. Ham jiroskop yerine türev kullanmak açı yuvarlaması ve zaman hatalarını büyütebilir. Üç dosya üç farklı tekne veya bağımsız laboratuvar doğrulaması anlamına gelmez. [Yöntem](../../training/mito14.py) · [Kayıt sayıları](mito.json) · [Kaynaklar](../../NOTICE.md)

Seyir bazında 5.000 yeniden örneklemede hibritin GRU’ya göre hareket azaltma farkının orta %95 aralığı H2OmniX 01–05’te −4,60 ile +8,59, yeni CANOE’de −3,23 ile −0,70 yüzde puan. Az sayıda seyir ve aynı aracın tekrarlı kullanımı nedeniyle bunlar keşif amaçlı aralıklardır. Başka teknelerde benzer başarı garantisi vermez.

## Kart ve hızlandırıcı

O1-14'te ICM-20948 SPI ile 180 saniye boyunca sabit kartta deneysel CPU hibriti çalıştırıldı. 1.780 blok, 36 seçilmiş karar, sıfır sıfırlama ve sıfır model arızası. 36 önerinin 36'sı izlendi, hareket aşımı yok. Karar bloklarında son SPI çağrısının başlangıcından karara p95 9,03 ms. İlk örneğin okuması da sayılırsa p95 99,04 ms ve en yüksek 99,60 ms. Kartın sabitliği nedeniyle bu deney denizdeki yanlış öneri oranını ölçmüyor. [Canlı özet](board/summary.json) · [Zaman çizelgesi](board/events.jsonl)

Yeni CNN’de ilk adım farklı eksenlerde farklı uzunluktaydı. Komşu zaman örneklerini kanallara katlayarak aynı ağırlıklı filtreyi birim adımlı yaptık. CPU karşılaştırmasında 224 örnekte en yüksek ham fark 0,000004 altındaydı. O1’de TIDL8 ve TIDL16 her biri 9/9 düğümü alsa da 345 girişte her motor yalnız bir farklı çıktı üretti. CPU’da 345 farklı çıktı var. Kontrollü tekrar, giriş ölçekleme, çekirdek biçimi ve çıkış alanı değişiklikleri güvenilir eşdeğerlik sağlamadı. Kesin kök neden belirlenemedi. Hareket ağında iki TI motorunu da reddettik. Geliştirme betikleri tanı amaçlı geçersiz motoru ölçebilir. Ana yöntemde bu motorlara geçiş yok. [Profil ve başlangıç denetimi](board/timing.json)

## Doppler paketlerinin seçimi ve toplu işlem

İki ayrı deney var. [Yeni seçici](../../training/select14.py) 06–09 ile eğitildi. 10 ve 11'de her ikisinde de iyileşen bir müdahale eşiği yoktu. Kural, yatay hızı en düşük paketle kaldı. 12–13'te 182 isteğin hiçbirine müdahale etmedi. Seçiciye ek doğruluk kazancı yazmıyoruz. [Eşik tablosu](selector.json) · [Kararlar](board/doppler.json)

**Performans deneyinde** önceki quality11 ağındaki 1×1 evrişimler korundu. Her aday yalnız kendi hücresini etkiler. Her pencere için ortanca ve ortalama ayrı hesaplanır. Vektörleştirilmiş hazırlık, 13 seyirde tek tek hazırlıkla aynı girişleri verdi. 816 gerçek paket dört 16×16 tensöre yerleşti. Son 208 boş hücre seçimden çıkarıldı. 182 pencerenin tamamında CPU ve TIDL16 aynı kaydı seçti. TIDL8 seçimlerin 41’ini değiştirdi.

| O1-14, aynı 182 pencere | CPU | TIDL16 |
|---|---:|---:|
| Yalnız hazır tensörleri puanlama, 100 çiftin ortancası | 4,97 ms | 4,52 ms |
| Pencere başına önceki hazırlıkla tüm arşiv, 12 tekrar | 363,46 ms | 357,62 ms |
| Toplu hazırlıkla tüm arşiv, aynı 12 tekrar | 14,37 ms | 14,19 ms |
| Toplu hazırlıkla ek 60 tekrar | 14,44 ms | 14,02 ms |

En büyük kazanç CPU’da aynı yöntem için 25,30 kat hızlanan arşiv hesabı. Son 60 çiftte TI 54 kez daha hızlıydı, ortanca süre avantajı yaklaşık %2,93. Bu koşular bellekten başlar. Dosya okuma, ağ, oturum açma, veri toplama ve gerçek zamanlı bekleme dahil değildir. Tüm süreler birer tamamlanmış arşiv grubu içindir. Canlı GRU hızı veya ölçüm doğruluğu bu oranlarda artmadı. [Eşli ölçüm](board/bulk-paired.json) · [Hazırlık dahil tekrarlar](board/fast14.json) · [Yürütücü doğrulaması](board/bulk-profile.json)

## Tekrar çalıştırma

Takım dizininde Python 3.10 veya üstü, NumPy ve ONNX Runtime ile çalıştırın. Aşağıdaki kontroller ağ bağlantısı, Torch ve TI gerektirmez.

```bash
python3 -B -m training.check14
python3 -B -m unittest discover -s tests
python3 -B -m training.eval14 run/eval14
python3 -B -m training.inspect14
python3 -B -m training.select14 --out run/eval14/doppler.json
python3 -B -m src.advice14 cpu
```

[Çevrimdışı inceleme](../../STABIL-V14.html) yerel CPU kayıtlarından üretildi. Yeniden oluşturmak için değerlendirmeden sonra `python3 -B -m training.panel14` çalıştırılır. Toplu seçim için `src.archive14.Archive().choose(windows)` her pencerede (göreli zamanlar, N×3 hız, jiroskop RMS) alır. Çıktı her penceredeki seçili paketin sıfırdan başlayan sıra numarasıdır.

İsteğe bağlı eğitim ayrı bir çalışma kopyasında, takım dizininde `mkdir -p run`, `python3 -B -m training.fit14` ve `python3 -B -m training.tune14` ile yapılır. Seçici için `python3 -B -m training.select14 --train` kayıtlı ağırlıkları değiştirir. Eğitim sürümleri [fit.json](fit.json) içinde. TI derleyicisi proje ZIP’ine dahil değildir. Yalnız üreticinin 11.0 ortamına sahip bir makinede `python3 -B -m training.bulk14 --convert` ve `bash training/tibulk14.sh` ile toplu arşiv modeli hazırlanabilir. Donanım testleri için cihazın gerektirdiği izinler ile ayrı SPI bağımlılığı gerekir.

Bu sürümün asıl değerlendirme komutu değişmedi. Kaynak arşivden çalıştırılan resmî ölçümde commit kimliği yoktur. Ölçümden sonra yerelde eklenen panel, arşiv arayüzü ve doğrulama dosyaları kartta yeniden çalıştırılmadı. Kartta çalışan dosyaların özetleri [executed.sha256](board/executed.sha256) içinde. Derlenmiş bazı üretici dosyaları yalnız özel donanım paketinde tutulur.
