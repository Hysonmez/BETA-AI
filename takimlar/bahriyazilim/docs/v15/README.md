# Bahrirota STABIL V1.5 · Dokuz eğitim, tek karşılaştırma

**Karar** · V1.4’ü ana sürüm olarak koruyoruz. Daha büyük modeller bazı kayıtlarda daha sakin bir an seçti. Hiçbiri geçiş koşullarının tamamını karşılamadı. Bu çalışma yerel ve deneyseldir. GitHub teslimi, degerlendir.sh ve ana model değişmedi.

[Karşılaştırma paneli](../../STABIL-V15.html) · [Tüm gruplar](groups.csv) · [Seyirler](trips.csv) · [Eşli farklar](paired.csv) · [Deney planı](plan.md)

## Ana testin 3.262 ortak isteği

Azalma, ilk fırsata göre ortalama RMS açısal hızın yüzde değişimini iyileşme yönünde gösterir. Hareket hesabına çekimser kalınan istekler de girer. Öneri sütunlarında 1,50 °/s sınırı ve nominal 900 ms ek süre ayrı denetlenir. Yanlış ve geç aynı istekte kesişebilir. Bekleme, seçilen anın ilk fırsata uzaklığıdır. İşlemci gecikmesi bu tabloda ölçülmedi.

| Model | Geçmiş | Parametre | Azalma | Bekleme | Öneri | Yanlış | Geç | Doğru ve zamanında |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1.4 GRU | 2 sn | 2.842 | %9,57 | 277 ms | 1.663 | 50 | 74 | 1.539 |
| GRU-96 | 2 sn | 32.074 | %6,85 | 170 ms | 1.343 | 48 | 19 | 1.276 |
| GRU-96 | 4 sn | 32.074 | %10,16 | 455 ms | 1.511 | 43 | 273 | 1.200 |
| GRU-96 | 8 sn | 32.074 | %9,12 | 313 ms | 1.522 | 43 | 117 | 1.364 |
| CNN-2× | 2 sn | 124.910 | %5,01 | 337 ms | 891 | 53 | 104 | 736 |
| CNN-2× | 4 sn | 124.910 | %4,77 | 657 ms | 743 | 40 | 466 | 265 |
| CNN-2× | 8 sn | 124.910 | %6,74 | 251 ms | 1.046 | 61 | 22 | 965 |
| CNN-4× | 2 sn | 489.406 | %5,37 | 192 ms | 865 | 53 | 12 | 800 |
| CNN-4× | 4 sn | 489.406 | %4,32 | 642 ms | 713 | 52 | 459 | 225 |
| CNN-4× | 8 sn | 489.406 | %5,52 | 298 ms | 890 | 60 | 33 | 797 |

## Sonucu nasıl okuyoruz?

**Zaman seçimi.** GRU-96 / 4 sn ana testte %10,16 ile en fazla hareket azalması gördü. V1.4’e fark +0,59 yüzde puan. On kaynağın altısında önde. Aynı seyrin devamını birlikte tutarak yapılan 5.000 tekrarın orta %95 aralığı −0,66 ile +2,19 yüzde puan. Bu aralık sıfırı içeriyor. Ortalama ek bekleme yaklaşık 178 ms arttı. 806 istekte son adımı seçti. V1.4 bu adımı 245 kez seçti.

**Sürenin etkisi.** Dört saniyelik GRU’da 273 geç önerinin tamamı son adımda, 263’ünde aşım 1 ms altında. Önceden belirlediğimiz 900 ms sınırını değiştirmedik. Ana setteki süreler kayıtlı karar bloklarının zamanına dayanıyor. CANOE sonraki kesitleri ve H2OmniX hedef zamanlarını, MITO nominal zamanları kullanıyor. Süre koşulu kaldırıldığında bile hareket sınırına uyan öneri V1.4’te 1.613, GRU-96 / 4 sn’de 1.468. V1.4’ün 50 hatasına karşı 43 hata var, toplam öneri de 1.663’ten 1.511’e düştü.

**Model seçimi.** İlk yarı geliştirme setinde en düşük ağırlıklı log tahmin hatası GRU-96 / 8 sn ile elde edildi. Testteki en yüksek hareket azalmasının 4 saniyede görülmesi, tahmin hatası ile ölçüm zamanının farklı hedefler olduğunu gösteriyor. 8 saniyelik GRU 1.364 doğru ve zamanında öneriyle yeni modellerin en iyisi. V1.4 aynı koşulda 1.539 öneri verdi.

## Diğer kayıtlarda hareket azalması

| Model | Geçmiş | H2OmniX 01–05 | H2OmniX 12–13 | CANOE sonraki | MITO 31 |
|---|---:|---:|---:|---:|---:|
| V1.4 GRU | 2 sn | %12,37 | %8,37 | %11,16 | %18,06 |
| GRU-96 | 2 sn | %15,82 | %6,26 | %6,79 | %16,38 |
| GRU-96 | 4 sn | %12,05 | %11,37 | %11,69 | %15,92 |
| GRU-96 | 8 sn | %10,81 | %10,13 | %9,72 | %15,77 |
| CNN-2× | 2 sn | %13,68 | %1,74 | %3,59 | %10,34 |
| CNN-2× | 4 sn | %14,55 | %-0,91 | %4,80 | %9,08 |
| CNN-2× | 8 sn | %16,47 | %0,99 | %6,71 | %10,69 |
| CNN-4× | 2 sn | %16,21 | %5,82 | %4,38 | %14,18 |
| CNN-4× | 4 sn | %16,54 | %1,67 | %4,39 | %12,85 |
| CNN-4× | 8 sn | %12,33 | %0,74 | %4,32 | %10,41 |

H2OmniX 01–05 grubunda 163 ortak istekten 19’unda zamanında fırsat vardı. CNN-4× / 4 sn hareketi %16,54 azalttı. Dokuz modelin hiçbiri bu grupta erken öneri veremedi. Sönümlü eğim kuralı bir doğru öneri üretti. MITO’da yönelimden türetilmiş açısal hız kullanılıyor. Örnekler daha önce incelendi. Sonuçlar bağımsız deniz doğrulaması sağlamıyor.

## Karşılaştırmayı nasıl yaptık?

- Aynı 91.175 eğitim penceresini aynı sırayla kullandık. Pohang 00–02 ile DMIAN 06–09 toplam kayba eşit ağırlıkla katıldı. Örtüşen pencereler bağımsız sayılmamalı. Her ağ 15 tur, tek tohum 1515 ile Mac’te PyTorch MPS üzerinde eğitildi. İlk hedef ve 10 hedef ortalamasının log hız hataları eşit ağırlık aldı. Geliştirme için Pohang 03 ve DMIAN 10–11’in ilk yarısındaki 13.560 pencere, pay kalibrasyonu için ikinci yarısındaki 270 ayrı görev kullanıldı.
- GRU, 96 gizli birimiyle 10 hareket değeri verir. CNN ağları hızla birlikte olasılık ve üst kantili de öğrenir. Aynı erken öneri kuralı için yalnız hız tahminleri kullanıldı. CNN’de ilk üç evrişimden sonra son hücre korunur ve daha eski hücreler üç ortalama ile özetlenir. Böylece geçmiş büyüdüğünde parametre sayısı değişmez. Ağ yapıları ve öğrenme hedefleri farklı olduğu için yalnız parametre sayısının etkisi ayrıştırılamaz.
- Eşit giriş için her seçenekte son 20 bloğa göre ölçekleme, her yeni modelde aynı kalibrasyon yöntemi ve son 40 sonuç için nedensel düzeltme uygulandı. V1.4 kendi özgün payını korur. Aynı geliştirme payıyla yeniden kalibre edilmiş sürümü de v14-recal satırında. Bu kontrolde ana grupta 1.527 doğru zamanında öneri görüldü.
- Mevcut 5.035 isteğin 49’unda yeterli geçmiş yoktu. Yedi istek süreklilik koşulunu geçemedi. Ortak 4.979 istek ana 3.262, H2OmniX 163 ve 178, CANOE sonraki 851, MITO 525 olarak ayrıldı. Ana grubun 24 istek eksik olması nedeniyle V1.4’ün resmî betikle elde edilen 3.286 istekteki %9,72 sonucu burada doğrudan kıyas değeri olarak kullanılamaz.
- V1.4 ortak isteklerde yeniden başlatıldığında tam kart kaydıyla karşılaştırılan 4.979 zaman seçimi aynı kaldı. Önceki isteklerin eksilmesiyle 19 öneri kararı değişti. Yerel tek tek karar ve toplu CPU karşılaştırması 12 yöntemin tamamında her biri 4.979 test ve 270 geliştirme isteği için eşleşti. V1.5 ağırlıkları O1 veya TIDL üzerinde çalıştırılmadı.
- Aday geçişi için yanlış veya geç öneri artmamalı, H2OmniX 01–05 en az bir doğru ve zamanında öneri vermeli, ana ve sonraki CANOE hareket kazanımı en fazla 0,50 puan gerilemeli, doğru zamanında önerilerin toplamı düşmemeli. Başarısız koşullar [özetin failures bölümünde](summary.json) yer alır.

## Tekrar ve dosyalar

Proje klasöründe Python 3.12, NumPy 1.26.4 ve ONNX Runtime 1.21.0 ile yerelde doğrulamak için aşağıdaki komutları çalıştırın. Tekrar eğitim veya ağ bağlantısı gerekmez.

```bash
python3 -B -m unittest discover -s tests
python3 -B -m training.check15
```

training.compare15, training.audit15 ve training.report15 modülleri sırasıyla tam karar CSV’si, tek tek çıkarım kontrolü ve eşli karşılaştırmayı run dizininde yeniden oluşturur. training.panel15 mevcut raporu okuyup çevrimdışı paneli üretir. Eğitim için ayrı bir kopyada training/requirements.txt bağımlılıklarını ve kayıtlı eğitim girdilerini kullanın. training.fit15 --device mps ve training.export15 modülleri yeni ağırlıkları üretir. Grafik işlemcisi ve sürüm farkları aynı eğitim sonucunu garanti etmez. training.windows15 yalnız eski kaynak önbellekleriyle kesitleri baştan hazırlamak içindir. Hazır data/v15 kesitleri değerlendirme için yeterlidir.

Ek dosyalar [girdi listesi](../../data/v15/index.json), [eğitim günlüğü](training.txt), [tekli karar denetimi](audit.json), [birim testleri](tests.txt) ve [kaynak lisansları](../../NOTICE.md). Ek pencereler aynı kayıtlardaki daha uzun göreli hareket kesitleridir.
