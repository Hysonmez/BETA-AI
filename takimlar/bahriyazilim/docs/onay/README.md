# STABIL · Seçilen anda ölçüm önerelim mi?

Bir teknenin hareketinin azalacağını tahmin etmek, o anda ölçüm yapmaya yetecek kadar sakin olacağını garanti etmez. STABIL iki kararı ayırır. İlk ağ bekleyip beklemeyeceğini belirler. Zaman seçimi kesinleştikten sonra üç yardımcı ağ, hareketin üst sınırını tahmin eder. Bu ikinci adım yalnızca öneriyi etkiler. Deneyde fiziksel bir sensör veya eyleyici tetiklenmedi.

[Proje](../../README.md) · [Önceden yazılan plan](plan.md) · [Kartta yarışma betiği](o111/durum.json) · [İstek bazında kayıt](o111/pairs.csv) · [Seyir sonuçları](o111/summary.json) · [Çapraz denetim](dogrulama.json)

## Aynı anda alınan iki karar

O1-11 üzerinde önceki ve yeni yöntem 3.286 isteğin tamamında aynı zamanı seçti. Seçilen anda gerçek RMS açısal hız **2.548 istekte** 1,50 °/s veya altındaydı. Her iki kural da bu aynı 2.548 olumlu ve 738 olumsuz örnekle değerlendirildi. Öneri vermemek de bir karardır.

| Ölçüt | Önceki güven kuralı | Yeni denetim |
|---|---:|---:|
| Doğru öneri (TP) | 1.625 | **1.917** |
| Yanlış öneri (FP) | 50 | **41** |
| Kaçırılan sakin seçim (FN) | 923 | **631** |
| Doğru çekimserlik (TN) | 688 | **697** |
| Kesinlik | %97,01 | **%97,91** |
| Duyarlılık | %63,78 | **%75,24** |
| Öneri F1 | 0,7696 | **0,8509** |

595 karar değişti. Yeni verilen 439 önerinin 421’i doğru, 18’i hatalı çıktı. Geri çekilen 156 önerinin 129’u doğru, 27’si hatalıydı. Net değişim 292 ek doğru öneri, 9 daha az yanlış öneri ve **8,13 yüzde puanlık F1 artışı**.

**İki farklı soru** ele alıyoruz.

1. Daha sakin bir an seçtik mi? Yarışmadaki ana metrik, tüm istekler için `100 × (1 − seçilen RMS toplamı / ilk fırsattaki RMS toplamı)`. İki kolda da **%9,72**. Ölçüm önermediğimiz anlar da hesaba girer.
2. Seçtiğimiz anı ölçüm için doğru sınıflandırdık mı? Ek metrik `F1 = 2 TP / (2 TP + FP + FN)`. Etiket, seçilen 100 ms içindeki gerçek açısal hızdan üretilir. İstek sırasında herhangi bir sakin fırsat bulunması ayrı bir ölçüttür. Ana sette en az bir uygun seçenek bulunan 2.894 istek vardı. Zamanlama ağının bunlardan kaçını seçtiği, güven kararından önce belirlenir.

## Hesaplama sırası

1. [Zamanlama GRU’su](../../model/gru09.onnx) yalnız son 20 tamamlanmış jiroskop bloğunu görür. En fazla dokuz ek blok bekleyebilir. Bir hazırlık bloğu bırakır. Karar anı `t` ise ilk hedef `t+2` bloğudur.
2. Eski yöntemde [hata payı](../../src/mission10.py) hareket değişkenliğiyle ölçeklenir. Denetimde bu karar da her istekte yeniden hesaplanır. [Doğrulama kodu](../../training/approval_audit.py) eski uygulamayı ayrıca çalıştırır, zaman, hedef, tahmin, karar ve hata geçmişi uzunluğunu karşılaştırır.
3. Yeni yöntemde [üç GRU](../../src/wave17.py) yalnız seçilen adımda aynı iki saniyelik geçmişe bakar. Ağların merkez tahmini `m` ve üst kuyruk tahmini `u` ile `genişlik = max(0,025 + 0,05 × m, u − m)` hesaplanır. [Yeni kural](../../src/approval.py) `max(ana GRU tahmini, m + q × genişlik) ≤ 1,50 °/s` olduğunda önerir. Bu değer deneysel bir tahmindir. Garantili güven aralığı sağlamaz.
4. Başlangıç katsayısı 1,05. Son 40 tamamlanmış isteğin ölçekli hataları ve önceki önerilerin sınır aşımı geçmişi katsayıyı etkiler. Geri bildirim, hedef ölçüldükten sonra işlenir. Ana testte ardışık istekler arasında hedefin tamamlanmasına yetecek boşluk var. Sürekli akış bu beklemeyi ayrıca uygular. Eksik geçmiş, zaman kopması ve model arızasına yönelik [testler](../../tests/test_approval.py) bulunur. Kıyas sırasında modelin hata vermesi koşuyu durdurur.

## Model katkısı ve maliyet

Aşağıdaki yöntemler aynı anları, gerçek hedefleri ve 1,50 °/s hareket bütçesini kullanır. İlk üç satır karşılaştırma içindir. Sabit paylı sürümde `q = 1,05` kalır.

| Öneri kuralı | Ana F1 | Ana yanlış | 370 ek istekte F1 | Ek yanlış |
|---|---:|---:|---:|---:|
| Yalnız ana GRU tahmini, ek koruma yok | 0,9396 | 236 | 0,9285 | 38 |
| Önceki güven kuralı | 0,7696 | 50 | 0,7904 | 12 |
| Yardımcı ağlar ve sabit pay | 0,8469 | 43 | 0,7992 | 3 |
| Yardımcı ağlar ve çevrimiçi pay | **0,8509** | **41** | 0,7924 | **3** |

Salt F1’i en yükseğe çıkaran kural ana sette 236 yanlış öneri veriyor. [Planda](plan.md) yanlış önerilerin artmamasını da şart koştuk. Kazancın büyük bölümü yardımcı ağların tahmininden geliyor. Çevrimiçi pay sabit paya göre ana sette 14 ek doğru, iki daha az yanlış öneri getirdi. Ek 370 istekte ise üç doğru öneri kaybettirdi.

**Basit kurallarla ek kıyas** için aynı seçilen anda son bir, beş veya yirmi jiroskop bloğunun ortalama vektörlerini aldık. Vektör normlarının RMS değeri 1,50 °/s veya altındaysa öneri verdik. Bu sonradan yapılan test yalnızca öneri kuralını değiştiriyor. Zaman seçimi her satırda ana GRU’ya ait. Bütün yöntemi değiştiren anlık eşik ve frekans kıyası [ayrı raporda](../deney10.md#yapay-zekânın-katkısı).

| Kullanılan geçmiş | Ana F1 | Ana yanlış | Ek F1 | Ek yanlış |
|---|---:|---:|---:|---:|
| Son blok | 0,9170 | 219 | 0,9156 | 33 |
| Son beş blok | 0,8823 | 172 | 0,8892 | 32 |
| Son yirmi blok | 0,9144 | 165 | 0,9148 | 30 |

Basit kurallar F1’de önde. Bunun karşılığında ana sette 165–219, ek kesitlerde 30–33 hatalı öneri verdiler. Mevcut projede yanlış önerileri sınırlamak öncelikli. Farklı bir ölçüm görevi için tercih değişebilir.

**Sıralama gücü** için karar eşiğini değiştirmeden ortalama kesinliği (AP) de hesapladık. Düşük üst tahmin daha güvenli kabul edildi, eşit puanlar birlikte işlendi. Ana sette önceki ve yeni üst tahminler için AP 0,9710 ve 0,9838. Ek kesitlerde 0,9199 ve 0,9831. Bu sonradan yapılan analizde yeni ayar seçilmedi.

**Neden bütün zamanlayıcıyı değiştirmedik?** [V1.7’nin ayrı kart deneyinde](../v17/board/v17-durum.json) tam zamanlayıcı ana sette daha yüksek hareket azalması (%14,64), 2.210 doğru ve 27 yanlış öneri sağladı. Ortalama bekleme 377 ms, istek hesabı 38,34 ms idi. O deney farklı zamanlar seçtiğinden olumlu etiketleri de değiştirir. Bu karşılaştırmada hedefimiz 278 ms’lik ortalama beklemeyi koruyarak güven kararını geliştirmekti. Farklı kart oturumlarındaki süreleri doğrudan hız oranı olarak kullanmıyoruz.

## Tüm kayıtlar

Her hücrede önce eski, sonra yeni değer yer alıyor. Farklı koşulları tek bir başarı yüzdesinde birleştirmiyoruz.

| Kayıt | İstek | Doğru öneri | Yanlış öneri | F1 |
|---|---:|---:|---:|---:|
| Ana test | 3.286 | 1.625 → 1.917 | 50 → 41 | 0,7696 → 0,8509 |
| CANOE ek | 481 | 120 → 166 | 6 → 5 | 0,5854 → 0,7297 |
| H2OmniX | 173 | 0 → 0 | 0 → 0 | 0 → 0 |
| CANOE V1.4 | 859 | 459 → 540 | 18 → 12 | 0,7793 → 0,8619 |
| CANOE V1.6 | 1.032 | 350 → 398 | 18 → 14 | 0,6167 → 0,6751 |
| CANOE son kesitler | 561 | 31 → 25 | 12 → 7 | **0,1737 → 0,1445** |
| Valkyrie | 1.106 | 43 → 45 | 4 → 1 | 0,5890 → 0,6207 |
| Plan sonrası CANOE | 370 | 213 → 208 | 12 → 3 | 0,7904 → 0,7924 |

- **Zorlu 561 istekte gerileme** var. Seçilen 314 sakin anın yalnız 25’i önerildi. Aşırı çekimserlik sürüyor.
- **H2OmniX** üzerinde sıfır hatayla birlikte sıfır öneri var. On aday bloktan en az biri 21 istekte uygundu, sabit zamanlayıcı yalnız dördünde uygun an seçti. [Altı eksenli V2.1 deneyindeki](../v21/README.md) 19 fırsat farklı zaman şartlarına ve yönteme aittir.
- **900 ms katı sınırı** eklenirse ana sette 240, yeni kesitlerde 22 seçim geç kalır. Geç seçimleri olumsuz sınıfa alıp verilen önerileri değiştirmeden tekrar saydık. Ana F1 0,7541 → 0,8298, hatalı öneri 125 → 135. Yeni kesitlerde F1 **0,7692 → 0,7549**, hatalı öneri 25 → 20. Dokuz blok sınırı fiziksel zaman garantisi vermez.
- Bu çalışma, hareket bütçesini değerlendirir. [Doppler ve sonar sonuçları](../final21/quality/README.md) ayrı bir araştırma sürümüne aittir. Buradaki F1’den sonar veya kamera doğruluğu çıkarılamaz.

## Eğitim ayrımı ve belirsizlik

Ana GRU, Pohang 00–02 ile eğitildi. Yardımcı modellerin [eğitim kayıtlarında](../v17/fit-1711.json) Pohang 00–02, DMIAN 06–09 ve CANOE’nin önceki üç kesiti bulunur. Geliştirme için Pohang 03, DMIAN 10–11 ve diğer iki CANOE kesiti kullanıldı. [Ayrılmış eski CANOE bölümleri](../v17/sources.json) eğitim veya geliştirmeye alındı. Ana testteki bölümlerle aralarındaki zaman boşlukları kayıtlıdır. Bu değişiklikte ağırlıklar yeniden eğitilmedi.

Önceki yedi grup geliştirmede görüldü. [Plan ve dosya özetleri](plan.sha256) son 370 istek alınmadan önce yerelde yazıldı. Bağımsız zaman damgası yok. Bu 370 istek, **aynı teknenin dört seyrinde** önceki parçalar arasındaki on aralıktan geliyor. Ayrı bir tekneye genelleme iddiası taşımıyor. [Kaynak listesinde](../../data/onay/sources.json) tüm aralıklar ve ham bayt özetleri var. Hiçbir istek çıkarılmadı. [Denetim](../../training/approval_verify.py), 15 eğitim ve geliştirme dizisinde ana teste ait 32.860 ve yeni kesitlere ait 3.700 olası giriş penceresiyle birebir aynı 20 × 3 float32 dizisi bulmadı. Bu test yakın benzerlikleri dışlamaz.

Aynı seyrin parçalarını birlikte tutarak seyirleri 10.000 kez eşleştirilmiş biçimde yeniden örnekledik. Ana sette on seyir için F1 farkının %2,5 ve %97,5 yüzdelikleri **+0,0531 ile +0,1036** arasında. Bir seferi dışarıda bıraktığımızda fark hep pozitif. Dört seyirlik yeni kesitlerde aralık **−0,1428 ile +0,0407**. Bu küçük kümede F1 kazanımının kalıcı olduğuna dair güçlü kanıt yok. [Seyir bazında ayrıntı](dogrulama.json)

## O1-11 ve yeniden çalıştırma

- Python 3.10.12, NumPy 1.26.4, ONNX Runtime 1.15.0, ARM64, CPU. [Resmî betik](o111/durum.json) kartta ekip tarafından çalıştırıldı. 3.286 istek için 53,04 saniye. Ortalama istek hesabı 14,48 ms, p95 25,45 ms. Bu süreler ham sensör okumasını içermez.
- [Eşleştirilmiş ayrı koşuda](o111/summary.json) istek başına ortalama hesap 6,81 ms’den 14,44 ms’ye çıktı. İki yöntemin toplam süreç tepe belleği 70,33 MiB. [On çalışma testi](o111/tests.txt) geçti. Kart ve bilgisayar, 7.868 isteğin her birinde aynı adımı ve her iki öneriyi üretti.
- [Kart paketi](o111/runtime.sha256), çalışma kodu, modeller, resmî betik ve konumsuz dizilerden oluşan sınırlı kopyaydı. Kullanılmayan sütunlar çıkarılıp NPZ arşivleri tekrar sıkıştırıldı. Bu yüzden arşiv dosyalarının özeti depodakiyle farklı olabilir. Git geçmişi kopyalanmadığı için betik `commit` alanına `null` yazdı. Sonuç takım ölçümüdür.
- [35 kimlik okumasında](o111/imu-identity.json) ICM-20948’in beklenen 0xEA kodu alınamadı. O1-11’de canlı IMU sonucu yok. [Mevcut demo](https://youtu.be/mQza_kA8VuE) O1-05’te V1.0 ile çekildi.

### Kayıtlı hareketin özgün hızda tekrarı

Kartta iki kesitin zaman damgalarını izleyerek her tamamlanan 100 ms bloğunu [akış uygulamasına](../../hizli/akis_onay.py) tek tek verdik. Bir istek birden fazla bekleme adımı içerebilir. Sonuçlar son 370 isteğin **142 tanesini** tekrarlar. Bu sayılar ek bir başarı testi olarak toplama katılmadı.

| Kayıt | Süre | İstek | Öneri | Yanlış | İşlem adımı | Hazır olma p95 / en uzun | Tek çekirdek ortalaması | Tepe RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [20-18-07](o111/paced/20-18-07-84000000.json) | 356,79 sn | 71 | 66 | 0 | 233 | 10,25 / 11,27 ms | %0,58 | 53,47 MiB |
| [21-14-08](o111/paced/21-14-08-84000000.json) | 356,69 sn | 71 | 50 | 0 | 315 | 10,10 / 10,29 ms | %0,64 | 53,60 MiB |

7.135 blokta sıfırlama veya model arızası olmadı. Bekleme veya seçim yapan 548 adımda 100 ms işlem bütçesi aşılmadı. Her adımın hazır olma süresi, bloğun planlanan oynatma anından karar hesabının bitişine kadardır. İşletim sistemi gecikmesini kapsar. Sensör okumasını ve istek için fiziksel bekleme süresini kapsamaz. Üç termal bölgede yaklaşık 10 saniye arayla okunan değerler 40,15–42,92 °C arasındaydı. Bu iki kısa kayıt uzun süreli saha güvenilirliğini kanıtlamaz.

Özgün zamanla tekrar için aşağıdaki komutu takım klasöründe çalıştırın. Yaklaşık 12 dakika sürer. Sonuçlar önceki dosyaların üzerine yazılmaz.

```bash
python3 -B hizli/akis_onay.py --paced --check docs/onay/o111/pairs.csv --out run/zamanli01
```

### Tekrar komutları

[Kurulumdan](../../README.md#kurulum-ve-çalıştırma) sonra takım klasöründe çalıştırın. İlk komut kayıtları kontrol eder. Sonraki komutlar yeni deneyi yürütür. İnternet gerekmez.

```bash
python3 -B -m training.approval_verify
bash degerlendir.sh
python3 -B -m training.approval_audit --main-result run/approval/kararlar.json
python3 -B -m training.approval_verify --audit run/approval-audit --out run/dogrulama.json
python3 -B hizli/akis_onay.py --replay --check run/approval-audit/pairs.csv --out run/akis01
```

[CSV](o111/pairs.csv) için anahtarlar `group`, `key` ve `ix`. Seçilen ek blok `slot`, kaynak saatine göre gecikme saniye cinsinden `delay`. `first` ve `measured` gerçek RMS değerleridir. `reference` ile `decision` önceki ve yeni öneri, `ms` ise yeni yöntemin süre ölçümüdür. [Özet dosyası](o111/summary.json) her grubun istek kimlikleri, seçilen adımları ve iki kararından üretilen sıralı SHA-256 değerlerini içerir. Süreler bu özete katılmaz.

Ham kesitleri baştan hazırlamak isteğe bağlıdır ve yalnız bu adımlar internet gerektirir. [CANOE ve lisans bilgisi](../../NOTICE.md) geçerlidir. Hedef klasörler yeni olmalıdır.

```bash
python3 -B -m training.approval_data run/canoe-kaynak run/kesit-yeni
python3 -B -m training.approval_stream run/canoe-kaynak run/akis-kaynak
```
