# STABIL 1.3 · Ölçüm için ne kadar beklemeye değer?

Tekne dönerken kısa bir ölçüm için ilk fırsatı kullanmak yerine en fazla dokuz blok bekliyoruz. Ana deneyde bütün 3.286 isteğin ilk ölçülebilir zamanındaki ortalama açısal hızını, GRU’nun seçtiği zamandaki ortalamayla karşılaştırıyoruz. Burada “ilk” hazırlık bloğundan sonraki ilk ölçülebilir zamanı ifade eder. Hareket bütçesini geçmesi de mümkündür. Seçilen an için öneri verilmemiş olsa da o anın hareketi hesaba girer.

**Ana bulgu** · O1-14 üzerinde ortalama hareket %9,72 azaldı. Ortalama ek bekleme 278 ms. 1.675 önerinin 1.625’i 1,50 °/s içinde kaldı, 50’si sınırı geçti. 1.611 istekte sistem öneriden kaçındı. Bu sonuç [önceki resmî çalıştırmada](board/official12.json) alınmıştı. Ana yolun kodu, ağırlıkları ve girişleri 1.3’te korunuyor. Yüzde, ölçüm cihazının doğruluğu veya yarışma puanı anlamına gelmez.

## 1 · Dış teknede sıfır öneriyi açıklayan üç sayı

[H2OmniX 01–05 kararlarını aç](prior.csv) · [CANOE](canoe.csv) · [H2OmniX 06–11](dev.csv) · [Önceden görülmüş 12–13](seen.csv)

| 173 isteğin ayrımı | Sayı | Neden |
|---|---:|---|
| Hareket sınırını sağlayan hiçbir blok yok | 152 | On hedefin tamamı sınır dışında. |
| En az bir uygun blok var, seçilen blok uygun değil | 17 | Zamanlama hatası. |
| Seçilen blok uygun, ana yöntem öneri vermedi | 4 | Ham tahmin bile sınırı aşıyor. |

21 fırsatın 12’sinde tek bir uygun blok vardı. Altısında en düşük hız 1,30 °/s üzerindeydi. Gerçek zaman farkı 900 ms ile sınırlandırılırsa fırsat sayısı 20’ye iner. Aşağıda CSV’deki istek numaraları 1’den başlar. Tüm hızlar °/s.

| Seyir / istek | Gerçek | Ham tahmin | Güven payı | Üst tahmin |
|---|---:|---:|---:|---:|
| 01 / 12 | 1,08 | 2,65 | 8,48 | 11,13 |
| 02 / 12 | 1,35 | 5,28 | 37,47 | 42,75 |
| 02 / 13 | 1,03 | 1,86 | 21,09 | 22,96 |
| 05 / 02 | 0,89 | 2,47 | 0,63 | 3,11 |

Dördünde de güven payını tamamen kaldırsak bile öneri çıkmıyor. Seçilen 173 anda yalnız iki ham tahmin sınır içinde. Gelecekte farklı dinamikleri kapsayan veri ile tahmin hatasına odaklanmak gerekiyor.

### Geçmişteki tüm hedeflerle karar kuralını sınadık

[Önceden yazılan deney ölçütleri](../plan13.md) · [Uygulama](../../src/replay13.py) · [20 koşul, tüm hatalar ve süre aşımları](timing.json)

Her adımda yalnız o ana dek tamamlanmış son 20 blokla GRU çalışır. Her kural o an için onayını kaydeder. İlk onaydan sonra karar değişmez. Yalnızca on hedef de kapandığında sekiz güven payı çarpanıyla oluşacak kararlar ayrı ayrı puanlanır. Son 40 tamamlanmış istekte en az 10 öneri sağlayan ve hata oranı en çok %3 olan adaylar arasında doğru sayısı en yüksek olanı alırız. Hiçbiri uygun değilse 1 çarpanı kullanılır. Bu deneysel hedef gelecekteki hata oranına garanti vermez. GRU’nun kendi hata geçmişi her zaman özgün seçiminden güncellenir.

Başlangıç çarpanı karşı teknenin geliştirme sonuçlarından seçildi. CANOE ve DMIAN’ın ikisinde de sekiz adaydan hiçbiri hedefi sağlayamadı. Örneğin en geniş pay ile 109 öneride 4 ve 61 öneride 2 hata vardı. İki yönde de varsayılan 1 kullanıldı. Dolayısıyla aktarım ve boş geçmişle başlangıç aynı sonuçları verdi. Yeni kuralların hiçbiri ana yönteme alınmadı.

**Aşağıdaki her hücre öneri sayısını ve bunların kaçının yanlış olduğunu gösterir.** Öneri verilirse bir tam nominal hazırlık bloğu ayrılır. İptal yoktur. Son vektör kuralı, normu sınır içinde olan en erken tamamlanmış jiroskop vektörüne bakar.

| Normal başlangıç | Ana GRU | İlk uygun üst tahmin | Geçmişle ayarlanan ilk uygun | Son vektör |
|---|---:|---:|---:|---:|
| CANOE · 481 | 126 / 6 | 208 / 20 | 212 / 20 | 411 / 146 |
| 01–05 · 173 | 0 / 0 | 1 / 1 | 1 / 1 | 22 / 16 |
| 06–11 · 459 | 64 / 2 | 73 / 3 | 72 / 4 | 157 / 59 |
| 12–13 · 182, görülmüş | 76 / 3 | 103 / 6 | 94 / 7 | 151 / 24 |

Teknenin daha sakin olduğu 06–11 grubunda geçmişe göre ayar 62 doğru öneriyi 68’e çıkardı, hata sayısı 2’den 4’e çıktı. CANOE’de tüm yöntemlerden rastgele 126 öneri tutulduğunda beklenen hata sırasıyla 6,00 / 12,12 / 11,89 / 44,76. Bu bir oran düzeltmesidir, karar anında uygulanmış eşit kota deneyi değildir. 01–05 için ortak kota sıfır olduğundan eşleştirme anlamsızdır. CANOE normal başlangıçta ilk hedefe göre 900 ms’yi aşan onaylar sırasıyla 7 / 7 / 6 / 3. Nominal zaman sınırı fiziksel son süre garantisi vermez. Onay yoksa hareket karşılaştırmasında özgün GRU anı yalnız tanı amacıyla korunur. Beş faz aynı kayıtları paylaşır. 6.438 pencereyi bağımsız deneme olarak yorumlamıyoruz.

### Hazırlık iptal edilebiliyorsa

[V1.2 iki aşamalı deney](../deney12.md) · [Kayıtlar](../results12.json)

| Aynı 4.041 H2OmniX penceresi | Hazırlık | İptal | Ek öneri | Ek hata | Gerçek süre aşımı | Toplam kaçan |
|---|---:|---:|---:|---:|---:|---:|
| Basit eşik | 731 | 620 | 111 | 1 | 4 | 733 |
| Sabit | 159 | 101 | 58 | 2 | 2 | 787 |
| Uyarlamalı | 176 | 114 | 62 | 1 | 3 | 782 |

Bu tabloda da kaydırmalar örtüşüyor. Hazırlık bedelsizse basit eşik daha fazla fırsat kazandırdı. Uyarlamalı yöntem 555 daha az hazırlık başlattı. Enerji veya aşınma maliyeti ölçülmedi. Son kontrolden sonra bir tam 100 ms kalmayabilir. Bu nedenle ek öneriler ana erken önerilerin yerine kullanılamaz.

## 2 · Ağ Doppler arşivine ne katıyor?

[629 + 182 eşleşmiş karar](doppler.csv) · [Tüm yöntemler, zaman dilimleri ve seyirler](doppler.json) · [İkinci aşama planı](../plan13b.md)

DVL, su altı Doppler hız ölçeridir. Cihazdan kaydedilen gerçek paketler 900 ms’lik pencerenin sonunda karşılaştırılır. Seçilen paket kendi zaman damgasıyla saklanır. Aşağıdaki hata yatay hız vektörünün kendi zamanındaki referansa uzaklığıdır. Kaynakta birim açıklığı sınırlı olduğu için m/s varsayıyoruz. Referans ve hedef hata karar girdisi olarak kullanılmaz.

| Yöntem | 01–11 dışarıda bırakma, ortalama | 12–13 aynı sabit ağla kontrol, ortalama | 12–13 p95 |
|---|---:|---:|---:|
| İlk paket | 0,16619 | 0,07451 | 0,17668 |
| Eşit olasılıklı rastgele seçim, beklenen hata | 0,16476 | 0,06944 | — |
| En düşük yatay hız | 0,15132 | 0,05291 | 0,10262 |
| Aykırı hızları eleyen basit kural | 0,15132 | **0,05171** | 0,10172 |
| Hız + 0,5 m × açısal hız | 0,14632 | 0,05233 | 0,10262 |
| Önceki sinir ağı | **0,13707** | 0,05224 | **0,09423** |
| Yeni sıralama ağı, beş tohum ortalaması | 0,13769 | — | — |
| Yalnız güçlü farkta müdahale | 0,14055 | — | — |
| Gerçek hata önceden bilinseydi | 0,11513 | 0,04113 | 0,08479 |

**Sabit ağın sınırı.** 06–09’da eğitilmiş ağ, 10–11’de 0,06497 ile en düşük hızın 0,06142 değerine yenildi. Daha önce incelenmiş 12–13’te her iki yöntem 182 seçimin 99’unda aynı paketi aldı. Kalan 83 seçimde ağ 38 kez daha iyi ve 45 kez daha kötüydü. Ortalama kazanç %1,26, beş istekli bloklarla yaklaşık %95 aralık −%5,55 ile +%7,99. Yeni basit kural ortalamada ağı geçti. Bu kural, hızın pencere ortancasına uzaklığı ortanca mutlak sapmanın üç katından büyük paketleri eler ve kalan en yavaş paketi alır. Diğer basit kuraldaki 0,5 m bir varsayımdır. Gerçek montaj mesafesi ölçülmedi.

Sabit ağın ortalama paket yaşı 419 ms, en yavaş kuralının 441 ms. Pencere sonundaki referansla ölçersek hata sırasıyla 0,05412 ve 0,05369. Pencere içi ortalama referans süratine göre ortalama hız yanlılığı +0,02671 ve +0,01490. Her pencere hatasını ortalama referans süratine bölersek (payda en az 0,05) ortalamalar 0,337 ve 0,322. Değerlendirme anı ve ölçüt değişince yöntemlerin sıralaması değişebiliyor. Ayrıntılı rapor 300 ms’lik yaş aralıklarını da içeriyor.

**11 seyirlik geliştirme analizi.** Her seferinde başka bir seyri tamamen dışarıda tutan ilk ağ, kalan on seyirle yeniden eğitildi. 632 istekten 629’unda geçerli pencere var. En düşük hız kuralına karşı ortalama kazanç %9,42. Seyir 09–11’de basit kural kazandı. Yatay hız aralığı en fazla 0,05 olan 223 pencerede kazanç %7,17. Her eğitim kümesinin ortanca hızıyla ayrılan düşük ve yüksek hızlarda kazanç %8,14 ve %10,07. Seyir bazlı özetler, paket sayısı, hız, jiroskop ve referans zaman aralığı tabloda kayıtlı. Bu veriler farkın mekanizmasını tek başına kanıtlamaz.

**Seçici müdahale.** 48 giriş, 32 ve 16 gizli birim ve tek çıkışlı ağ, her pencerenin tüm paket çiftlerini karşılaştırır. Kayıp, logaritmik hataların farkından hesaplanan yumuşak hedef ile ikili çapraz entropidir. Her pencere eşit ağırlıklı. Beş tohum ayrı ayrı %8,21–9,69 kazanç sağladı. Ortalama puanlar %9,00 kazandırdı. Yatay hızı ve bundan türeyen tüm özellikleri çıkarıp yeniden eğitince kazanç %2,91’e düştü. İlk taramada 0,10 puan farkı 11 seyirde de iyi göründü. Bu sonuç eşik seçimiyle iç içe.

Daha sıkı kontrolde her dış seyir için kalan on seyirden birini daha dışarıda bıraktık. Dokuz seyirle kurulan 55 iç eğitim grubunda beşer tohum kullandık. En kötü iç seyirde kazancı yüksek tutan eşik, dış seyri görmeden seçildi. Eşik 5 kez 0,10 ve 6 kez 0,20 oldu. Yalnız puan farkı bu eşiği aştığında ağ en düşük hız kuralına müdahale etti.

- 557 aynı paket, 63 daha iyi seçim, 9 daha kötü seçim. Müdahalelerin 63/72’si yararlı oldu.
- 629 isteğin tümünde ortalama hata %7,12 azaldı. Sekiz seyir iyileşti, üçünde fark olmadı. Seyirlere eşit ağırlık verirsek kazanç %8,99. Seyirleri 10.000 kez yeniden örnekleyince betimsel %95 aralık %5,11–13,09.
- Önceki ağ 144 kez daha kötü seçim yapmıştı, ancak ortalama hata azalması daha yüksekti. Bu karşılaştırma aynı geliştirme verisinde. Eşikler ve yöntemler bu kayıtlar incelendikten sonra araştırıldı. İlave bağımsız tekne yok. 12–13’e yeni ağ veya yeni eşik uygulanmadı. Bu seçenek çevrimdışı araştırmada kalıyor.

## 3 · O1-14 donanım kanıtı

[Özet ve model farkları](board.json) · [Kaynak kayıtlar](board/) · [Canlı zamanlama kodu](../../training/live13.py) · [Profil kodu](../../training/profile13.py)

Ana GRU’nun bütün işlemleri CPU’da. Doppler deneyindeki sabit ağ, aynı 816 paketi içeren 182 pencereyi CPU, TIDL16 ve TIDL8 ile ayrı ayrı işledi. Her motor için gerçek ONNX Runtime profili ve model/girdi özeti denetlendi. İki TIDL günlüğünde de 5/5 düğüm bir gruba aktarıldı. Her birinde TIDL sağlayıcısında 182 çekirdek olayı görüldü. Ön işleme, çıktı sıralaması ve karar CPU’da. Profil açılmadan önceki üç ayrı turun p95 değerlerinin medyanı aşağıda. Profil açık ölçümler süre tablosuna katılmadı.

| Motor | Ağ p95 | Ön işleme ve seçim dahil p95 | Seçim farkı | Ortalama mutlak puan farkı |
|---|---:|---:|---:|---:|
| CPU | 0,434 ms | 3,436 ms | 0 | 0 |
| TIDL16 | 1,306 ms | 4,759 ms | 0 | 0,00004468 |
| TIDL8 | 1,246 ms | 4,393 ms | 32 | 0,01321216 |

8 bit 10 kez daha iyi ve 22 kez daha kötü paket seçti. CPU’yu koruduk. Bu ağ farklı bir görev yapan GRU’nun hızlandırılmış sürümü değildir. Süreler 900 ms pencere tamamlandıktan sonraki işlem içindir. Önceki öğrenci ağı ve toplu tekrar, canlı yolun sonuçlarına katılmaz.

**Canlı ICM-20948.** O1-14, Ubuntu 22.04.5, Edge AI 11.0, NumPy 1.26.4, ONNX Runtime 1.15.0, SPI, yaklaşık 100 Hz. 180 saniye, 1.780 tam blok, 36 ana karar, 36 doğrulanmış öneri ve sıfır sıfırlama. İşlemin ortalama CPU süresi bir çekirdeğin %10,53’üne karşılık geldi. Beş saniye arayla ölçülen en yüksek sıcaklık 38,28 °C. Başka kullanıcıların yükü ayrıştırılamadı.

| Karar üreten 36 blok | p95 | En uzun |
|---|---:|---:|
| Hesap | 6,23 ms | 6,54 ms |
| Son SPI okuması bittiği andan karara | 6,72 ms | 7,06 ms |
| Son SPI okumasının başlangıcından karara | 7,21 ms | 7,53 ms |
| On örneğin ilki okunmaya başlandığı andan karara | 97,19 ms | 97,48 ms |

Bütün blokların en uzunu 99,75 ms. İlk SPI çağrısından itibaren 100 ms’yi aşan blok yok. Süreler sensörün dahili dönüşümünü, geçmişi ilk kez doldurmayı, beklenen ek blokları, ekranı ve fiziksel bir tetikleyiciyi kapsamaz. Kart sabitti. Gerçek dalgada canlı başarı ve bağlı DVL ölçülmedi. [V1.2 deneyinde](../deney12.md) açıklanan yöntem aynı kaldı. Aynı randevudaki önceki eşzamanlı yük denemesinde üç zaman sıfırlaması görülmüştü.

## Yeniden üretme

Takım dizininde NumPy ve ONNX Runtime ile çalıştırın. İlk komut bütün 1.3 deneylerini kayıt ve ağırlıklardan yeniden hesaplar. İkincisi 1.2 karşılaştırmasını yeniden üretir. Canlı kayıtta fiziksel zamanları tekrar üretmek yerine saklanan zaman damgalarının istatistikleri ve profil kayıtları doğrulanır.

```bash
python3 -B -m training.check13
python3 -B -m training.check12 --full
```

1.3 dosya özetleri [plan13.sha256](../plan13.sha256) içindedir. Sonuçlar run/replay13 altına yazılır. CSV satırlarında seçim yapılmadığında adım −1’dir. Hız ve zaman boş bırakılır. Ana GRU tahmini ve güven payı her durumda ayrı saklanır. [Veri ve lisanslar](../../NOTICE.md)

İsteğe bağlı yeniden eğitim için training/fetch11.py ile doğrulanmış DMIAN kaynakları run/dmian içinde, CANOE ham kesitleri training/fetch10.py düzeninde run içinde olmalıdır. Ayrı bir araştırma kopyasında training/prepare13.py konumsuz özetleri, training/ranking13.py dış ağırlıkları, training/nested13.py iç kat skorlarını üretir. Bu işlemler PyTorch gerektirebilir. Doğrulama komutu paketlenmiş dış ağırlıklardan çıkarım yapar, saklanan iç skorlarla eşik seçimini tekrarlar. Eğitim yapmaz. Model veya veri indirmez. TIDL profilini yeni kartta almak için üretici ortamı ve training/ti11.sh ile hazırlanmış derleme çıktıları gerekir. İkili SDK dosyaları teslim ZIP’ine eklenmedi.
