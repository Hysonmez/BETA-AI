# Ardışık kararlar için TIDL16 ve CPU denetimi

Beklemenin açıkça daha iyi göründüğü adımlarda CPU’da CNN çalıştırmayı atlamayı denedik. Önceki [arşiv deneyi](../arsiv/README.md) birden fazla hazır vektörü birlikte işler. Burada her adım tek bir geçmişi kullanır. Karar verdikten sonraki adımları ağa göndermiyoruz. Politika, gerçekleşen değerlerden yalnız kendi seçtiği andaki gözlemle güncelleniyor.

### Denetim hangi bilgiyi kullanıyor?

[V1.4 uyarlamalı CNN](../../../../src/policy14.py) ve tekli ×4 grafiği sabit. Her adımda `determine` yalnızca TI'ın 30 ham değerini, kalan aday sayısını ve yöntem adını alıyor. Eşik, daha önceki 128 geliştirme örneğinde ölçülen azami hareket farkının yuvarlanmış değerinin iki katı. Böylece ilk iki adayın zıt yönde sapmasını hesaba katıyoruz. 0,0064 ham puan payı **deneysel** bir sayıdır. Gerçek hata daha büyük olabilir. Modelin 1,50 °/s sınırı, 0,90 onay olasılığı ve 900 ms geç kalma tanımı korunuyor.

1. **Kenar** yönteminde şu anın puanı ile kalanların en küçüğü 0,0064 veya daha yakınsa işlemci yeniden hesaplar.
2. **Olası öneri** ayrıca şu an seçilecek görünüyorsa ve TI logiti, düzeltme sonunda onaya ulaşabilecek aralıktaysa işlemciye başvurur.
3. **Seçim öncesi**, yani birincil yöntem, ilk iki seçenek açıkça ayrışsa da şu an seçilecek görünüyorsa CPU'ya döner. Sürenin sonunda da işlemci kullanılır. Nedeni öneri verilmeyen ölçümlerin bile sonraki uyarlama katsayılarını etkileyebilmesidir.

Üçü de olası doygunluk ve sıfıra kırpılma durumunda CPU'ya geçer. [Önceden yazılan plan](plan_ti16.md) bu koşulları sayısal olarak açıklar. Eşikleri ayarlarken hedef etiketleri kullanılmadı. Kimlik kontrolü için [kartta kullanılan iki dosyanın karmaları](margin_ti16.sha256) saklandı.

### Verileri nasıl ayırdık?

- Ana 3.286 istek ve 173 H2OmniX başlangıcı geçmiş denemelerde incelendi. Bu kayıtlarla hata incelemesi yapılabilir.
- Ek 1.032 CANOE isteği aynı dört seyrin daha ileri, ayrılmış kesitlerinden gelir.
- [Zenodo 18390431](../../extra/extra16.md) farklı bir teknenin tek deney kaydından oluşur. Bu kaydı daha önce diğer V1.6 adayları kullandı. Yeni CPU denetimi için ilk değerlendirmeden önce plan, kod ve sabitler donduruldu. Zamanlar yayıncının belirttiği 40 Hz üzerinden nominaldir. Olay başına gerçek saat damgası yok. Tek kayıtla bir tekne filosuna genelleme yapılamaz.

### O1-14 üzerinde tam karar eşleşmesi

Denetim sonrası ilk iş, seçilen zamanın ve öneri durumunun birlikte özgün CPU ile uyuşmasını sınamaktı. **Seçim öncesi denetim dört grupta da bütün kararları eşleştirdi.** İlk çalıştırmada CPU ile başlandı. İkincisinde yöntemlerin ve grupların sırası tersine çevrildi. Her seyir kendi zaman sırasını korudu. İki turda kararlar, tahminler, CPU çağrıları ve denetim nedenleri aynı çıktı. [Kart sonuçları](decisions.csv) tekrarlanan kayıtları ikinci bir örneklem olarak saymaz.

| Grup | İstek | Yalnız TIDL16 | Kenar | Olası öneri | Seçim öncesi | Seçim öncesi yöntemde CPU adımı |
|---|---:|---:|---:|---:|---:|---:|
| Ana | 3.286 | 3.268 | 3.284 | 3.285 | 3.286 | 3.463 / 9.902 |
| H2OmniX | 173 | 171 | 173 | 173 | 173 | 189 / 895 |
| İleri CANOE | 1.032 | 1.031 | 1.032 | 1.032 | 1.032 | 1.084 / 3.031 |
| Zenodo | 1.910 | 1.907 | 1.910 | 1.910 | 1.910 | 1.943 / 4.596 |

- Ana kayıtta kenar yöntemi, denetimsiz TIDL16'nın 18 karar farkından 17'sini düzeltti ama yeni bir fark oluşturdu. Olası öneri yöntemi 18'ini düzeltti, yeni bir fark oluşturdu. İki yöntem de zaman seçimlerinin tamamını eşleştirdi. Kalan farklar öneri durumunda.
- Seçim öncesi yöntem ana kayıtta adımların %34,97'sinde CPU'da CNN'i tekrar çalıştırdı. **Her isteğin en az bir adımı** CPU'da yinelendi. 3.286 son seçime ek 177 bekleme adımı denetlendi. 6.439 bekleme adımında yalnız TI çıkarımı yetti. Bu sayılar cihazın genel CPU kullanımı hakkında doğrudan bilgi vermez.
- Tam eşleşme, aynı hataların da korunması demek. Ana gruptaki 1.185 önerinin 1.101'i hem zaman hem hareket koşulunu karşıladı. H2OmniX'te yine hiç öneri gelmedi. İleri CANOE'da 238 önerinin 214'ü, Zenodo'da 19 önerinin 18'i doğru ve zamanındaydı. Bu deney ağın tekneler arası başarısını değiştirmedi.

### Aynı işi tamamlamak ne kadar sürdü?

İki turda da canlı IMU sınaması sürdü. A turu UTC 02.11.48–02.19.58 aralığında çalıştı. 02.16.47'ye kadar ayrıca bir denetim süreci vardı. B turu UTC 02.19.58–02.27.44 aralığında çalıştı. 02.22.30 sonrası zamanlanmış CANOE akışı da başladı. Tablo **ana grupta 3.286 istek** için yük altındaki süreleri verir. A ve B ayrı gösterilmiştir.

| Yöntem | Toplam A / B (s) | Adım ortancası A / B (ms) | Adım P95 A / B (ms) | İstek P95 A / B (ms) |
|---|---:|---:|---:|---:|
| Özgün CPU | 40,70 / 37,65 | 4,06 / 3,77 | 4,58 / 4,15 | 35,75 / 32,60 |
| Yalnız TIDL16 | 48,05 / 43,71 | 4,81 / 4,38 | 5,33 / 4,88 | 41,10 / 36,80 |
| TIDL16 ve seçim öncesi CPU | 54,25 / 49,53 | 5,21 / 4,74 | 6,44 / 5,92 | 44,68 / 40,09 |

[Zaman kaydı](times.csv) her adımda özellik çıkarma, model, sayısal denetim, gerekli CPU tekrarı, çıktı dönüşümü ve seçim işlemini kapsar. İstek süresi karar verilene kadarki adımların hesap süreleri toplamıdır. Sensör beklemesi, ağ, oturum açılışı, dosya işlemleri ve daha sonra yapılan çevrimiçi güncelleme süreye dahil değildir. Güncellemeyi ayrıca ölçtük. A'da seçim öncesi denetim toplamının 17,29 saniyesi TI, 3,55 saniyesi CPU çıkarımı ve 2,51 saniyesi denetim kuralı için geçti.

**Canlı çalışma için CPU'yu koruyoruz.** Karar eşitliğine ulaştık, ancak ana grupta seçim öncesi yöntem A turunda %33,3, B turunda %31,6 daha uzun sürdü. Bu koşulda diğer üç grupta da özgün CPU daha hızlıydı. Aynı isteği peş peşe iki işlemcide hesaplamanın maliyeti var. Bu ölçümlerde paralel iş yükü değiştiği için süreleri kartın izole performansı olarak kullanmıyoruz.

### TI emülatörü ile kartın karşılaştırması

[İlk H2OmniX denemesi](smoke.json) sonrası [TI x86 emülatöründe](host-decisions.csv) aynı beş yol çalıştırıldı. [İki ortam karşılaştırmasında](host-vs-board.csv) her yöntemde kararlar ve CPU'ya dönüş adımları eşleşti. Aynı kartın iki turunda başlangıç özellik dizilerinin karmaları aynı. Kart ve x86 ön işlemesinde bu karmalar farklı. CPU’ya dönmeyi belirleyen dört değer ortak adımlarda eşleşse de seçilen hareket tahminlerinde en çok 0,00002031 °/s fark vardı. Bu nedenle burada karar düzeyinde uyum raporluyoruz. [Arşiv deneyinde](../arsiv/README.md) aynı hazırlanmış tensörler doğrudan her iki ortama verilmişti.

### Yeniden çalıştırma

Takım klasöründe [arşiv paketini](../arsiv/README.md) üretin. Ek paket yalnızca iki betik ve doğrulama dosyası taşır. Mevcut `archive16/` klasöründeki modelleri ve takım klasöründeki mevcut verileri kullanır.

```sh
export PYTHONPATH=.
s=docs/v16/ti/seri
r=run/ti16-replay
python3 -B "$s/check_ti16.py"
python3 -B "$s/package_ti16.py" "$r/ti16-margin.tar"
```

Yalnız izinli O1 çalışma dizininde `archive16/` klasörünün bir üstünde şu komutlar kullanılır. Takım klasöründe konum içermeyen girişler, `training/cuts16.py`, `docs/v16/cuts.json` ve `docs/v16/extra/` bulunmalı.

```sh
tar -xf ti16-margin.tar
sh archive16/margin_ti16.sh a "$STABIL_TEAM"
sh archive16/margin_ti16.sh b "$STABIL_TEAM"
```

Her iki çalışmanın `result-margin-*` klasörlerini bilgisayara, önceki `result-validate` ve `result-sequence` ile aynı `measure/` dizinine alın. Aşağıdaki komutların ilki yalnızca kart kayıtlarını denetler. Diğerleri, aynı derleme ürünlerine sahip yerel TI x86 imajında gerçekleştirilen isteğe bağlı mimari karşılaştırmadır.

```sh
python3 -B "$s/verify_ti16.py" "$r/archive" "$r/measure" "$r/serial-report"
python3 -B "$s/host_ti16.py" --prepare "$r/archive" "$r/host"
docker run --rm --cpus=1 --network none --platform linux/amd64 \
    -v "$PWD/$r/host:/work" -w /work bahrirota-tidl:11.0 \
    sh -ec 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B host_ti16.py --execute > host.log 2>&1'
python3 -B "$s/host_check_ti16.py" "$r/host" "$r/serial-report"
python3 -B "$s/crosscheck_ti16.py" "$r/host" "$r/measure/result-margin-a" "$r/serial-report"
```

[Karar kayıtları](decisions.csv) ve [zamanlar](times.csv) ayrıdır. Tetikleyici nedenleri sayaçta ilk gerçekleşen koşula göre sıralanır. 1 doygunluk, 2 sıfır tabanı, 3 yakınlık, 4 olası seçim veya son aday ve 5 olası onay anlamına gelir. Donanımın [özet ayarları ve dosya kimlikleri](identities.json) saklanır. [Çevrimdışı sınamalar](check_ti16.py) girdi sınırlarını, son adımı, karar sonrası etiket değişikliğini ve sayılan CPU çağrılarını denetler.
