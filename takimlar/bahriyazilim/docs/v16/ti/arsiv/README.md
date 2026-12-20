# Tekli karar ve arşiv hesabı

Bu deney V1.4'ün dondurulmuş hareket ağını O1-14 üzerinde inceliyor. Ağı yeniden eğitmedik. Çalışan STABIL'de tek ölçüm için CPU yolu geçerli. TIDL16 için kullanım adayı, geçmişi hazır olan **birden fazla bağımsız ölçüm isteğini birlikte puanlamak**. Bir teknenin yeni sensör örneği için demet dolmasını beklemiyoruz.

Arşiv hızı ölçümünde 96’lı demetler ve eşitliklerde CPU tekrarıyla 3.286 hazır başlangıç vektörünü en hızlı CPU ayarının 5,72 katı hızla puanladık. Bütün minimum konumları aynı kaldı. Canlı tekli seçimler için bu kazanım geçerli değildir.

## Neyi karşılaştırdık?

- 345 mühendislik girdisi, 173 H2OmniX geçmişiyle dört CANOE dizisinin her beşinci geçmişini kapsıyor. Diğer 3.286 girdi V1.4'teki ana görevler. İlk 20 bloktan çıkan 3.631 özellik dizisinin baytları birbirinden farklı. Bu kayıtlar önceden incelendi. Hiçbirini yeni kör doğrulama olarak saymıyoruz.
- Her istek için on hedefin hareketini, uygunluk olasılığını ve üst niceliğini temsil eden 30 ham çıktı var. Hata birimi ağın çıkış ölçeği. İlk on değer arasındaki en düşük puanın konumunu ve ilk konumun minimum olup olmadığını ayrıca denetledik. Bu iki sayım, tek adımda sıralama uyumunu gösterir. Ölçümün gerçekten iyi olup olmadığını tek başına göstermez.
- Ana arşiv ölçümünde CPU özgün 4×10 ONNX grafiğini kullanır. TIDL16 sabit genişlikli 4×16 grafiği kullanır. B adet bağımsız 4 satırlık geçmişi üst üste yerleştirip B ayrı çıktı alırız. İlk üç filtre satırlar arasında bilgi taşımaz. Son iki filtre, kendi adımıyla aynı yüksekliğe sahip olduğu için komşu dörtlüye geçmez. Boş hücreleri ölçüme katmıyoruz.
- [Yerel test](cpu_checks.json) 36 gerçek giriş, 41 yapay giriş ve 96 kalibrasyon satırı üzerinde hem sıralama değişimini hem boş hücrelerin etkisini ölçtü. En büyük yeniden düzenleme farkı 0,00000763. Komşuların sırasını ve boş hücreyi değiştirmek sonuçları değiştirmedi. Buradaki 173 giriş, H2OmniX görev sayısıyla tesadüfen aynı.
- [Plan](plan_ti16.md) altı adayın karşılaştırmasını ve seçim sırasını önceden belirledi. Deneyin sonraki iki kısmı keşif amaçlıdır. Tekli ×4 seçeneğini [ek tanıda](ek_tani.md), yakın puanların CPU'da yeniden hesaplanmasını ise ilk kart sonuçlarını gördükten sonra araştırdık.

## 16,61'lik fark nereden geldi?

[Çıkış kaydı](outlier.csv) ve [kaynağa göre sonuçlar](target-sets.csv) 345 geçmişin 142'ncisinde, ilk hedefin olasılık logitinde en büyük farkı gösteriyor. Kayan noktalı özgün CPU değeri −26,494665. İlk sabit genişlikli derlemede 52 çıktı aynı alt değere yığılmış. Aralığın genişlemesi bu yığılmayı kaldırdı. Bu örüntü nicemleme aralığının doymasını destekliyor. Hangi iç katmanın ne kadar katkı verdiği ölçülmedi.

| Derleme | Aynı konumdaki TIDL16 değeri | En alt değerdeki çıktı sayısı | 345 girişte en büyük mutlak fark |
|---|---:|---:|---:|
| İlk sabit genişlikli 192 kalibrasyon girdisi | −9,886010 | 52 | 16,608655 |
| ×2, tekli | −19,772020 | 3 | 6,722645 |
| ×4, tekli, ek tanı | −26,493832 | 1 | 0,009505 |
| ×2, 32'li arşiv | −26,496244 | 1 | 0,013490 |

Yeni [altı emülatör denemesinin](kalibrasyon.csv) her biri 96 eğitim örneğine dayanır. İlk aile özgün 96 satırı kullanır. İkinci aile 91.595 eğitim penceresinden çıkış uçlarına göre seçilen 96 satırı kullanır. ×2 ve ×4, yalnızca derleyici kalibrasyonuna giren matrisin çarpanlarıdır. Çarpılan diziler gerçek ölçüm sayılmadı. Test ve çıkarım girdilerine çarpan uygulanmadı. Geliştirmedeki 128 girişte azami farkı 0,005334 olan özgün ×2 seçildi. Bu aday sonraki 345 girdide **33 kez** 0,05 mutlak farkı aştı. Arşivde toplam 96 kalibrasyon girdisi değişmeden kaldı. B büyüdükçe derleyiciye sunulan kare sayısı sırasıyla 96, 6, 3 ve 1 oldu. Çıkış basamağının da değiştiğini gördük. Demetleme ve nicemleme etkilerini tamamen ayıramıyoruz.

## Kart ve TI emülatörü

Beş TIDL16 derlemesinin her birinde girdi, ONNX ve iki TI ikilisinin SHA-256 değerleri eşleşti. O1 günlüğünde 10 düğümün 10'u da TIDL'e devredildi. 5 × 3.631 × 30 = **544.650 ham değerin** tamamı TI x86 emülatörü ile kartta aynı çıktı. İlk 345 girişin sırasını ters çevirince de sonuç değişmedi. CPU'nun özgün tekli ve doğrudan demetli sürümleri kendi aralarında eşleşti. [Tam tablo](archive-check.csv) ve [dosya kimlikleri](archive-identities.json) tüm modları tutar.

| TIDL16 modu | İlk 345'te minimum konumu aynı | 3.286'da minimum konumu aynı | 3.286'da ilk hedefi seç / bekle aynı | 3.286'da ortalama mutlak fark | 3.286'da en büyük fark |
|---|---:|---:|---:|---:|---:|
| ×2 tekli | 337 | 3.282 | 3.286 | 0,001199 | 0,444108 |
| ×2, B = 16 | 342 | 3.276 | 3.285 | 0,001655 | 0,009683 |
| ×2, B = 32 | 345 | 3.278 | 3.286 | 0,001875 | 0,017235 |
| ×2, B = 96 | 344 | 3.277 | 3.285 | 0,002520 | 0,016934 |
| ×4 tekli, ek tanı | 343 | 3.273 | 3.284 | 0,001663 | 0,009999 |

H2OmniX'in 173 başlangıç vektöründe CPU ile aynı en küçük puan konumu sayısı, ilk sabit genişlikli sürümde 161, ×2 B = 32'de 173. Ölçüm önerisi sayısı hakkında buradan sonuç çıkarılamaz. Uygunluk kararı, olasılık eşiğine ve üst niceliğe de bağlıdır.

## Yakın puanlarda CPU denetimi

B = 32 için 3.286 başlangıçtaki sekiz sıra farkının hepsinde TI'ın en küçük iki hareket puanı eşitti. Bunu gördükten sonra iki kuralı karşılaştırdık. Eşitlik kuralı, en küçük iki TI puanı aynıysa o geçmişi CPU'da yeniden çalıştırır. İkinci kural 345 tanı girdisinde gözlenen en küçük pozitif puan aralığının 2,01 katını (0,00242486) kullanır. İlk deneydeki 345 satır bu yüzden eşik geliştirme verisidir. Her iki kural da yalnız eldeki TI puanlarını okur. CPU'nun daha sonra ne seçeceği ve sahada gerçekleşen hareket bu seçime girmez.

| TIDL16 ×2 | 345'te eşitlik / yakınlık | 3.286'da eşitlik / yakınlık | Denetim sonrası minimum uyumu |
|---|---:|---:|---:|
| B = 16 | 5 / 20 | 34 / 193 | 345 ve 3.286 tam |
| B = 32 | 2 / 20 | 32 / 194 | 345 ve 3.286 tam |
| B = 96 | 3 / 20 | 35 / 190 | 345 ve 3.286 tam |

O1-14 üzerinde 16'lı özgün CPU grafiği seçilen geçmişlerin 30 çıktısını yeniden hesapladı. [Doğrulayıcı](audit_guard_ti16.py) sayılan her indis ve sonuç değerini önceki saf CPU ve TI çalışmalarıyla denetledi. [Tam sonuçlar](guard-check.csv) iki kural için de CPU'nun aynı en küçük puan konumuna ulaşıldığını gösteriyor. Örneğin B = 96'da yalnız 35 / 3.286, yaklaşık %1,07 CPU tekrarı yeterli oldu. Diğer çıktılarda ham fark sürdü. Yeni veride iki kuraldan biri de sıra hatası yapabilir. Tekli ×2'de doygunluk sıralamayı eşitliğe gerek kalmadan bozduğu için bu çözümü oraya genellemedik.

## Tam kararların ardışık sınaması

Aynı 3.286 görev bu kez zaman sırasıyla ve tek geçmiş üzerinden işlendi. Her hesaplama yalnız o anda erişilen 20 bloğu kullandı. Üç politika karar verince her birine kendi seçtiği zamandaki gözlem bildirildi. Geçmişler kesildiğinde uyarlama durumu sıfırlandı. Bir politika erken durduğunda sonradan gelen tahminleri kendi kararına ekleyemedi. TIDL yalnız CNN çıkarımını yapıyor. Hibrit politikada GRU, basit eğilim hesabı ve karar kuralları CPU'da.

Özgün CPU çalışması, V1.4'ün kart kaydındaki tüm 3.286 görevde üç politikanın da hem seçtiği zamanı hem de öneri durumunu yeniden üretti. Aşağıdaki tablo bu CPU çalışmasına göre eşleşen sayıların tamamını gösteriyor. Arşiv için geliştirilen CPU tekrarı bu ayrı deneyde kullanılmadı.

| TIDL16 tekli | Politika | Aynı zaman | Aynı öneri durumu | İkisi birden |
|---|---|---:|---:|---:|
| ×2 | CNN | 3.282 | 3.282 | 3.279 |
| ×2 | Uyarlamalı CNN | 3.282 | 3.283 | 3.280 |
| ×2 | Hibrit | 3.284 | 3.285 | 3.283 |
| ×4 | CNN | 3.272 | 3.278 | 3.268 |
| ×4 | Uyarlamalı CNN | 3.272 | 3.277 | 3.268 |
| ×4 | Hibrit | 3.285 | 3.282 | 3.281 |

Hibrit politikada CPU 1.362, ×2 TIDL16 1.363 öneri verdi. 1,5 eşiğini aşan öneri sayısı 52'den 53'e çıktı. Her iki çalışmada 49 önerinin beklemesi 900 ms'yi geçti ve 1.261 öneri hem zaman hem hareket koşulunu karşıladı. Bu nedenle %99,91 yalnız işlemciler arası ortak karar oranıdır. Canlı ana yolu değiştirmiyoruz. [Ayrıntılı eşleştirme](sequence.json) her politika için ayrı sonuçları içerir.

[Kimlik denetimi](sequence-identities.json) kart üzerinde seri koşulan üç çalışmanın başlangıç geçmişi karmasının aynı olduğunu doğruluyor. CNN sırasıyla 12.641, 12.639 ve 12.629 kez çalıştı. Gerekli adım sayısı farklılaştığından ×2 için 12.633 ve ×4 için 12.623 ortak adımı eşleştirdik. Azami ham farklar sırasıyla 0,444108 ve 0,010783. ×4 büyük farkı azaltsa da en küçük puanların birbirine yakın olduğu durumlarda daha fazla sıralama farkı oluşturdu. Ayrıca arşivde önceden hazırlanmış tensörle kartta tek tek hesaplanan ilk adım çıktıları arasındaki azami fark CPU için 0,00000274, ×2 için 0,000604 ve ×4 için 0,001207. Bu iki deneyin sonuçlarını birleştirmedik.

Tekli kararlar için [ayrı bir CPU denetimini](../seri/README.md) de karşılaştırdık.

## Zaman ölçümünün kapsamı

[Arşiv denemeleri](archive-times-all.csv) ve [CPU tekrarı](guard-times.csv) 3.286 bağımsız geçmiş için giriş kontrolünden tüketilebilir 30 çıktıya kadar paketleme, çalıştırma ve ayırma maliyetlerini kapsar. CPU denetimi gereken durumlarda indis seçimi, kopyalama ve yeniden çalıştırma süreye dahildir. Oturum açılışı ayrı kaydedildi. Sensör, özellik çıkarma, ağ, depolama ve daha sonraki karar adımları bu süreye girmez. İlk doğrulama koşusu uzun IMU sınamasıyla çakıştı. Bu koşudan hız üstünlüğü sonucu çıkarmıyoruz.

## Arşiv hızının ayrı ölçümü

**3.286 hazır geçmişi aynı kartta 922,76 ms yerine 161,31 ms'de puanladık.** İki sürenin oranı **5,72×**. Bu sonuç yalnız başlangıç vektörlerinin toplu hesabına aittir. TIDL16, 96'lı demetleri işledi. En iyi iki puanın eşit olduğu 35 geçmişi doğrudan CPU'da yeniden hesapladık. 3.286 geçmişte de en küçük puanın konumu CPU ile eşleşti. Ham değerler arasında farklar sürüyor. **Tekli girişte CPU daha hızlı.** Bu ölçümlerden canlı karar süresine veya doğruluğa 5,72 kat kazanım aktarılmaz.

20 Aralık 2026'da O1-14 üzerinde diğer STABIL çalışmaları bittikten sonra CPU ve TIDL16 karşılaştırması UTC 03.15.05–03.16.52, koşullu CPU tekrarı 03.17.03–03.17.26 arasında alındı. İşletim sisteminin diğer süreçleri denetlenmedi. Demet boyutları ve yöntemler iki turda farklı sıralarla çalıştırıldı. Her turdaki üç ölçümden toplam altı sıcak çalışmanın ortancası aşağıda. Bu tekrarlar aynı kayıtların süre dağılımını gösterir.

| Demet | Özgün CPU, 1 iş parçacığı | Özgün CPU, 4 iş parçacığı | TIDL16 ×2 | Eşitlikte CPU ile | Yakınlıkta CPU ile |
|---|---:|---:|---:|---:|---:|
| 1 | 1.605,20 ms | — | 3.094,59 ms | — | — |
| 16 | 996,13 ms | 981,62 ms | 337,34 ms | 335,46 ms | 381,19 ms |
| 32 | 959,18 ms | 936,67 ms | 236,52 ms | 231,29 ms | 285,99 ms |
| 96 | 939,36 ms | **922,76 ms** | 165,22 ms | **161,31 ms** | 206,08 ms |

CPU'da özgün ONNX grafiğinin yedi yapılandırmasını denedik. En hızlısı 96'lı, dört iş parçacığı ayarlı sürümdü. CPU ve TIDL16, 35 adet 96'lı grupta 74 dolgu satırını sonuca katmadan aynı 3.286 geçmişi işledi. CPU tekrarı gerekenler 16'lı özgün ONNX ile yeniden hesaplandı.

| 96'lı çalışma | A turu ortancası | B turu ortancası | Altı ölçümün aralığı | CPU'ya göre süre oranı | CPU ile aynı minimum konumu |
|---|---:|---:|---:|---:|---:|
| En hızlı CPU | 921,73 ms | 923,78 ms | 916,45–936,07 ms | 1,00× | 3.286 |
| Yalnız TIDL16 | 165,73 ms | 164,91 ms | 144,12–166,03 ms | 5,58× | 3.277 |
| 35 eşitlikte CPU | 180,43 ms | 161,22 ms | 160,84–194,58 ms | 5,72× | 3.286 |
| 190 yakınlıkta CPU | 205,31 ms | 223,05 ms | 204,32–238,48 ms | 4,48× | 3.286 |

Oran en hızlı CPU'nun altı ölçümlük ortancasının ilgili yolun altı ölçümlük ortancasına bölünmesidir. 35 eşitliği denetleyen yol A turunda 5,11×, B turunda 5,73× çıktı. Bu koşullarda en kısa CPU süresiyle en uzun eşitlik denetimli süreyi karşılaştırsak dahi oran 4,71× olur. Bunlar bu kayıtlara ait gözlemlerdir. İki turu geniş bir güven aralığı tahmini için yeterli görmüyoruz.

Eşitlik denetimi ile yalın TIDL16 farklı süreçlerde ölçüldü. Aralıkları örtüşüyor. CPU tekrarı aynı hesap içinde yaklaşık 16 ms ek süre aldı. Denetimli yolun birleşik ortancasının düşük çıkması, ek denetimin kendisinin işlemi hızlandırdığı anlamına gelmiyor.

[Saf çalışma karşılaştırması](archive-ratios.csv), [koşullu CPU karşılaştırması](guard-ratios.csv), [her ölçüm](archive-times-all.csv) ve [denetimin üç ayrı süresi](guard-times.csv) yeniden hesaplanabilir. 66 doğrudan ölçümde kayıtlı tekrarlama farkı sıfırdı. İlk ölçüm, ters sırayla kontrol ve başlangıç doğrulaması aynı sonuçları verdi. 36 denetimli ölçüm de tamamlandı. CPU'ya tekrar gönderilen bütün indisler ve yeniden oluşturulan bütün sonuçlar doğrulandı.

## Deneyi tekrarlama

Komutlar takım klasöründe başlar. Python ortamında proje eğitim bağımlılıkları ve ONNX Runtime gerekir. İlk komutları çevrimdışı, kart veya TI imajı olmadan çalıştırabilirsiniz.

```sh
export PYTHONPATH=.
tool=docs/v16/ti/arsiv
python3 -B "$tool/check_ti16.py"
python3 -B -m unittest discover -s tests -p 'test_ti16.py'
```

TI derlemesi için yerel x86-64 Linux imajı içinde TI 11.0 AM67A araçları, `TIDL_TOOLS_PATH` ve TI sağlayıcılı ONNX Runtime 1.15.0 yapılandırılmış olmalı. `TI_IMAGE` yerelde bulunan imaj adıdır. Betik bu imajı dağıtmaz. Yeni ve boş bir çıktı dizini adı verin. Eğitim ve derleme verileri kartta gerekmez. Tanı amaçlı ek CPU kontrol betiği sonraki aşamada ayrıca eklendi.

```sh
TI_IMAGE=bahrirota-tidl:11.0 sh "$tool/build_chain_ti16.sh" run/ti16-replay
cp "$tool/guard_ti16.py" run/ti16-replay/
```

O1 üzerindeki izinli ve özel bir çalışma dizininde paketi açın. Ayrı `guard_ti16.py` dosyasını `archive16/` altına koyun. `STABIL_TEAM` takım kaynakları, model ve veri kesitleri içeren kökü göstermelidir. Kartta proje kaynakları yalnızca `sequence` için kullanılır. Her çalıştırma için yeni bir sonuç klasörü gerekir.

```sh
sh archive16/archive_ti16.sh validate
sh archive16/archive_ti16.sh sequence "$STABIL_TEAM"
python3 -B archive16/guard_ti16.py test
sh archive16/archive_ti16.sh bench-a
sh archive16/archive_ti16.sh bench-b
python3 -B archive16/guard_ti16.py a
python3 -B archive16/guard_ti16.py b
```

Karttaki `result-*` çıktılarını ekip bilgisayarında `run/ti16-replay/measure/` altında aynı klasör adlarıyla toplayın. Aşağıdaki komutlar ham yanıtları, dosya kimliklerini ve günlükleri denetleyip tabloları yeniden üretir.

```sh
r=run/ti16-replay
python3 -B "$tool/audit_archive_ti16.py" "$r/archive" "$r/measure" "$r/report"
python3 -B "$tool/audit_sequence_ti16.py" "$r/archive" "$r/measure" "$r/report"
python3 -B "$tool/audit_guard_ti16.py" "$r/archive" "$r/measure" "$r/report"
```

[İlk genişlik deneyinin](../README.md) `wide` çıktılarını da aldıysanız `clipping_ti16.py` için sırasıyla aynı `archive`, `measure`, ilk denemenin `verify/wide` ve yeni `report` dizinini verin. Ölçülen süreler kart yüküne ve derleme sürümüne bağlıdır. Sonraki bir derlemede ikili dosya karmalarının aynı çıkması beklenmez. İki ortamın aynı denemede kullandığı ikililer kontrol edilir.
