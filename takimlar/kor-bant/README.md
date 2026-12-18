# KörBant

[Canlı O1 deneyi · 65,5 saniye](https://youtu.be/AYliP2K33n8) · [Test sonuçları](#sonuçlar) · [480 örnek](test-seti/) · [Jüri notu](docs/bulgular.md)

Bir titreşim dedektörü gürültünün örttüğü çift darbeleri geri bulabilir mi? 17 Aralık 2026’da tek bir uzak O1’in gerçek zemininde ham ağ 240 yapay çiftin 125’ini buldu. 240 negatifte 6 pozitif verdi. Ham ağın Macro-F1’i **0,7342**. Sabit ton süzgecinin başarısı girişimin kararlılığına bağlı.

## Problem ve kullanım senaryosu

Bir makinenin arka plan titreşimi kısa bir örüntüyü örtebilir. KörBant özgün sinyali önce inceler. Ayrı bir sayısal kopyaya bilinen iki dalga paketi ekleyip dedektörün yanıtının nasıl değiştiğini ölçer. Hesabı kartta yapmak, uzak bağlantı kesildiğinde bile veriyi ve çıkarımı aynı yerde tutar. Fiziksel uyarım, pompa arızası, sensör hassasiyeti ya da arızanın nedeni hakkında sonuç çıkarılamaz.

## Donanım düzeneği

T3-GEM-O1 üzerindeki ICM-20948, SPI `/dev/spidev0.3`, Z ekseni. Kartın kendi çevre birimi kullanılır. Dış mikrofon ve kamera kullanılmaz. [Resmî IMU sayfası](https://docs.t3gemstone.org/tr/boards/o1/peripherals/imu) örneğinden farklı olarak sabitlenmiş sürücünün varsayılan ±2 g aralığı korunur. Manyetometre kapalı. Sensör ayarı nominal 1125/11 Hz, okuma hedefi 100 Hz. Z, g biriminden mg'ye çevrilir. Saat, okuma sonrası CLOCK_MONOTONIC değeridir. Okuma sıklığı her ölçümün yeni bir donanım örneği olduğunu kanıtlamaz.

```text
ICM-20948 → SPI → Z ve zaman → özgün 2 s pencere → işaretsiz kararlar
                                  └→ ayrı kopyalar → aynı ağ ve iki kural
                                          ├→ ham
                                          └→ sabit ton süzgeci → karşılaştırma
```

## Kurulum ve çalıştırma

Hedef T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04, t3-gem-o1-edgeai 11.0. Çıkarım Python 3.10+ standart kütüphanesiyle çevrimdışı çalışacak biçimde hazırlanmıştır. Okuyucu için mevcut Linux C derleyicisi ve SPI kullanıcı izni gerekir. İmaj, paket, overlay, erişim yetkisi veya sistem ayarı değiştirmeyin. Sürücü açılışta SPI kipini ayarlar, IMU'yu sıfırlar ve yapılandırır. Bu normal çevre birimi başlatma işlemini yalnız size ayrılan izinli oturumda yapın. İzin yoksa durun.

### Linux · yeni kayıt gerektirmeyen test

Mevcut model ve 480 örnekle doğrudan değerlendirme yapılabilir. Takım klasöründe çalıştırın. Yeni bir çıktı dizini seçin. Bu komut sensörü başlatmaz.

```bash
python3 -B src/olcum.py test-seti ../../../kor-test-17
```

### Linux · isteğe bağlı yeni veri toplama

Bu bölüm yeniden eğitim içindir. Kilitlenmiş sürümü koruyun. Yeni deney için ayrı bir çalışma kopyası ve yeni boş veri dizini kullanın. Dağıtılan model, test örnekleri, etiketler ve kilitler yeni eğitim kopyasında bulunmamalıdır. Randevu portalı ve sistem ayarları için herhangi bir değişiklik gerekmez.

```bash
ls -l /dev/spidev0.3
command -v cc
python3 --version
bash derle.sh
python3 -B src/kayit.py pilot ../../../kor-ham
```

Yeni özel dizin, fork kökünün dışındadır. Pilot 10 saniyelik tek çalıştırmadır. Sürücü kimliği, 1.000 satır, yaklaşık 100 Hz (98–102), artan zaman, sonlu Z ve beş geçerli pencere aranır. İlk ve son örnek arası nominal 9,99 saniyedir. Süre, p95 ve en büyük aralık, standart sapma ve red nedenleri basılır. Gecikme 25 ms'yi aşarsa, pencerenin uçları arası 1,99 s değerinden 20 ms'den çok saparsa veya beş ayrı Z değeri yoksa pencere reddedilir. Bunlar deney için önceden seçilmiş kalite ölçütleridir. Kayıt eksikse başarısız olur. Hatalı dosyayı koruyun, aynı adın üzerine yazmayın. Gerekirse nedenini kaydederek temiz bir deney dizininde yeniden başlayın.

Pilot başarılı olunca plan.json oluşturulur. Pilot eğitim ve teste girmez. Sonraki her çağrı farklı zamanda bağımsız 120 s kayıttır. Döngü kurmayın. Her oturumdan sonra özel dizini izinli alana yedekleyin. Kart sıfırlanırsa aynı planla önceki özel dizini geri taşıyın. Depoda yalnızca anonim test kesitleri ve bunların etiketli kopyaları yer alır.

```bash
python3 -B src/kayit.py e1 ../../../kor-ham
# Ayrı zamanlarda e2, e3, d1, t1 ve t2 için aynı komutta yalnız kodu değiştirin.
# Altı farklı oturum tamamlandıktan sonra
python3 -B src/kayit.py kilitle ../../../kor-ham
```

### Windows PowerShell · yerel eğitim bilgisayarı, takım klasöründe

NumPy yalnız eğitim içindir. Eğitim ortamı Windows, Python 3.11 ve NumPy 2.4.3. Eğitim başka ortamda yapılabilir. Ham dizini eksiksiz ve kişisel dosyalardan ayrı tutun.

```powershell
py -3 -B training/egit.py egit ../../../kor-ham
# Doğrulama sonuçlarını ve docs/donmus.json kaydını inceleyin.
py -3 -B training/egit.py test-hazirla ../../../kor-ham
```

### Linux · eğitim bilgisayarı için alternatif

```bash
python3 -B training/egit.py egit ../../../kor-ham
python3 -B training/egit.py test-hazirla ../../../kor-ham
```

### Linux · kilitli sürüm ve test setiyle izinli O1

Takım klasöründe çevrimdışı test için yeni çıktı dizini, ardından yeni bir IMU oturumu için iki canlı seçenekten biri kullanılır. Canlı komut okuyucuyu doğrudan başlatır, kayıt dosyası kabul etmez. Test ve canlı komutları prova modelini reddeder.

```bash
python3 -B src/olcum.py test-seti ../../../kor-sonuc
python3 -B src/canli.py kiyas
# Alternatif canlı görünüm
python3 -B src/canli.py harita
```

Referans fork kökünde ilk komut yapıyı denetler. İkinci komut yalnız organizatörün açıkça yetkilendirdiği hazır referans değerlendirme ortamı içindir. Ortak oturumda kendiliğinizden yönetici yetkisi kullanmayın.

```bash
python3 -B olcum/kontrol.py --takim kor-bant
# Yalnız yetkili referans ölçümünde
python3 -B olcum/calistir.py --takim kor-bant --cikti kor-olcum-17
```

## Model

- İkili sınıflandırma. Girdi 100 Hz'de 200 Z örneği ve sorgulanan merkez. Sekiz adet 250 ms dilimde sinüs ve kosinüs izdüşümleri alınır. Komşu bantlar ve tepe biçimiyle 12 özellik elde edilir. 12–16–1 tam bağlı ağ, tanh ve sigmoid, 225 parametre, Adam 300 adım ve tohum 182. Normalleştirme yalnız eğitimden. Model `model/bant.json` içinde. Haricî model yok.
- Ölçüm, işaret üretimi, süzgeç, öznitelikler, tüm ağ katmanları, kurallar ve sayaçlar CPU üzerindedir. TIDL, C7x veya NPU kullanılmaz. Hızlandırıcı kazancı ölçülmedi.
- Altı kayıt önceden üç eğitim, bir doğrulama, iki test rolüne atanır. Kaynak kimliği, SHA-256 ve rol tüm kayıtlar için ilk pencerelemeden önce sabitlenir. Eğitim adımı test dosyalarının bütünlüğünü denetler, puanlarını görmez. Test hazırlığı aşamasında model, kaynak kodu ve kilit tekrar kontrol edilir. Aynı örnek değerlerini taşıyan pencere reddedilir. Dönüştürülmüş veya kesilip yeniden adlandırılmış bir kaydın kökenini salt özetler saptayamaz. Bağımsız çekim ve oturum günlüğü zorunludur.
- Her kayıtta örtüşmeyen 45–60 geçerli pencere. Aynı zeminin tüm türevleri aynı rolde kalır. Ana sette her tekrarda bir özgün zemin ve tek darbe veya sürekli ton negatif, iki çift darbe pozitif. Eğitimde dört, doğrulamada iki, testte bir tekrar. Üretim tohumları sırasıyla 213, 781, 977. Frekanslar 8, 16, 24, 32 Hz, sapma ±0,42 Hz, genlik 0,5–8 mg. Faz, konum ve Gauss genişliği rastgele. Örüntü ailesi ortaktır. Yeni şekillere genelleme kanıtlanmaz.
- Ana ölçüt önceden seçilen ham ağın iki sınıflı Macro-F1 değeridir. Her iki sınıfın F1 değeri eşit ağırlıktadır. Aynı örnekler normalize spektral tepe ve iki tepe kuralıyla da sınanır. Her yöntem için tek eşik d1'de her iki kolda FPR ≤ %5 iken ham Macro-F1'i en çok yapar. Eşitlikte daha az toplam yanlış alarm, ardından daha yüksek eşik seçilir. Testte sınır aşılabilir. Yanlış alarm maliyeti için örnek ağırlık 5 × FP + FN, gerçek saha fiyatı bilinmiyor. Testten sonra ayar değişmez.
- Süzgeç 1, 4, 5 ve 8. dilimlerin ortak bileşenini çıkarır. Genlik / komşu taban ≥ 2,5 ve faz tutarlılığı ≥ 0,90 gerekir. İşaretli ve işaretsiz kopyalarda karar yeniden hesaplanır. Kayma olunca dilimlerin fazları birbirini götürebilir. Sonradan geliştirilen iki yöntem ayrı doğrulamalarda sınandı. Önceden belirlenen tüm koşulları karşılamadıkları için bu test sürümüne alınmadılar. [Karar gerekçesi](docs/bulgular.md).

## Sonuçlar

İlk 10 saniyelik pilotta 1.000 okuma, 100,0004 Hz etkin hız ve 10,014 ms p95 okuma aralığı elde edildi. Pilot eğitim ve test dışında tutuldu.

17 Aralık 2026’da gerçek O1 üzerinde resmî `olcum/calistir.py` ile ağ erişimi kapalıyken `basarili` durumu elde edildi. Bu, takımın ölçümüdür. Ubuntu 22.04.5, ARM64, Python 3.10.12, CPU, normal kullanıcı. İmajda Edge AI 11.0 paketi yoktu. Tam referans imaj eşdeğerliği doğrulanmadı. [Çevrimdışı ölçüm özeti](docs/olcum/ozet_anonim.json).

Ham ağın ortalama karar süresi 1,709 ms, p95 süresi 1,891 ms. Bu sınıflandırıcı iki saniyelik örtüşmeyen her pencere için bir canlı karar üretir. Tek merkezde saniyede 0,5 yeni pencere alınır. İşlem süresinin tersini kamera FPS değeri olarak kullanmıyoruz.

| Yöntem | Macro-F1 | Duyarlılık | FPR | p95 ms | 5 FP + FN |
|---|---:|---:|---:|---:|---:|
| Ağ · ham | 0,7342 | %52,08 | %2,50 | 1,891 | 145 |
| Ağ · süzülmüş | 0,7323 | %52,08 | %2,92 | 3,145 | 150 |
| İki tepe · ham | 0,6924 | %44,58 | %1,67 | 1,526 | 153 |
| İki tepe · süzülmüş | 0,6924 | %44,58 | %1,67 | 2,767 | 153 |
| Spektral tepe · ham | 0,3512 | %2,92 | %5,42 | 1,535 | 298 |
| Spektral tepe · süzülmüş | 0,3533 | %2,92 | %4,58 | 2,759 | 288 |

Ham ağ 115 yapay çifti kaçırdı. 120 işaretsiz özgün zeminin 2’sinde pozitif karar verdi. Diğer 4 yanlış pozitif, çift darbe içermeyen sayısal kontrollerdedir. Altı ayrı 120 saniyelik kayıt aynı randevuda ve kartta alındı. 360 özgün eğitim, doğrulama ve test penceresinin tümü geçerliydi. Diğer kartlara veya yeni darbe ailelerine genelleme gösterilmedi.

**Önceden belirlenen kayma deneyi.** 16 Hz, 2 mg hedefli yapay çift darbe, 3 mg sabit 16 Hz girişimle ortak negatif 107 zeminde hamda 0, süzülmüşte 55 kez bulundu. Ekleme öncesinde 0 ve 13 pozitif var. Tüm çiftlerde maliyet 118’den 122’ye çıktı. Doğrusal 16 → 16,7 Hz kaymada faz tutarlılığı ortalaması 0,979’dan 0,395’e düştü. Süzgeç darbe eklenmeden önce 120 denemede hiç açılmadı. İki kol da ortak negatif 119 örneğin 4’ünü buldu.

[Ham ölçüm raporu](docs/olcum/sonuc.json) · [300 satırlık harita](docs/olcum/harita.csv) · [Test oturumları](docs/olcum/ayrinti.json) · [Örnek kararları](docs/olcum/tahmin.csv)

JSON içindeki `yapay=false` zemin kaynağının fiziksel IMU olduğunu belirtir. Hedef çift darbelerin ve ek girişimlerin tamamı sayısaldır. Testte tüm örnekler sayılır. `sonuc.json` ana skoru ve ek ölçütleri, `ayrinti.json` iki oturumu ayrı ve toplu, `tahmin.csv` örnek kararlarını verir. p95 her kolun filtre varsa filtreyi, özellik çıkarımını ve tek kararını kapsar. İki saniyelik veri bekleme, dosya okuma, ekleme, tüm haritayı üretme ve görüntüleme hariçtir. Kurallar ağ çalıştırmaz.

`harita.csv` aynı test zeminlerini kullanan ayrı duyarlılık incelemesidir. 4 merkez × 5 genlik × 5 koşul × 3 yöntem. Özgün pencere önce işaretsiz incelenir. Tonlu her kopyada da çift darbeden önce karar alınır. Ek ton yok, sabit 16 veya 16,7 Hz (3 mg), 2 saniyede doğrusal 16→16,7 Hz (3 mg) ve 24 Hz (5 mg) seçenekleri bulunur. Tek birim referansın farklı genlikleri ve tüm ton koşulları eşleştirilir. `ham0/suz0` ekleme öncesi, `ham1/suz1` sonrası pozitif sayılarıdır. `ortak` iki kolun önce negatif olduğu payda, `*_ortak` bu paydada yakalama sayısıdır. Boş paydada oran tanımsızdır. `*_yeni` negatiften pozitife geçenleri, `*_net` tüm çiftlerde pozitif oranı farkını verir. `etkin0/1` süzgecin devreye girdiği sayılardır. Kural başına payda değişebilir. Yöntemler arasında tüm örneklerin ölçütlerini kıyaslayın. Doğal pozitifin fiziksel nedeni bilinmez.

## Demo videosu

**[Canlı gösterimi izle · 65,5 saniye](https://youtu.be/AYliP2K33n8)**

[17 Aralık tarihli ekip yanıtı](https://community.t3gemstone.org/t/uzaktan-o1-demosunda-canli-imu-verisi-ve-kopyaya-eklenen-cift-darbe/1090/2) uyarınca izinli uzak O1'de yeni 60 saniyelik IMU akışı 30 pencereyle izlendi. SSH terminali bilgisayarda gerçek zamanlı görüntülendi ve doğrudan 1080p MP4 olarak kaydedildi. Çıkarım ve sinyal işleme O1’de yapıldı. Fiziksel kart görüntüsü gerekmiyor. Kayıtta kamera, mikrofon, kurgu veya önceden kaydedilmiş test girdisi kullanılmadı.

İlk bölüm her yeni iki saniyelik pencerede değişmemiş Z ivmesinin aralığını ve işaretsiz ağ kararlarını gösterir. İkinci bölümde yalnız ayrı kopyalar üzerindeki **yapay çift darbelerin** geri bulunması ve ekleme öncesindeki pozitifler birikir. Boş payda tanımsızdır. Görünen p95, canlı pencerenin tüm karşılaştırmalarının işlem süresidir. Tek karar gecikmesi çevrimdışı değerlendirmede ayrıca ölçülür. İşaret eklenmemiş gerçek verideki pozitifler tek başlarına bir arızayı veya yanlış alarmı kanıtlamaz.

## Bu yarışmadaki katkı

Başlangıç paketindeki ağ ve sabit ton süzgeci korundu. Katkı, gerçek akıştan ayrı kopyalar üzerinde kontrollü geri bulma haritası, frekans kaymasının açıklanması ve yanlış pozitiflerin görünür tutulmasıdır. Benzersizlik iddiası yoktur.

## Kullanılan yapay zekâ araçları

ChatGPT ve Codex araştırma tasarımı, kod, dokümantasyon ve yazılım kontrolü, ölçüm ve raporlamada kullanıldı. Model gerçek O1 zemininde sayısal olarak üretilen hedeflerle eğitildi.

## Takım ve lisans

- **Takım** — KörBant
- **Takım kaptanı** — [canerbaba33](https://github.com/canerbaba33)
- **Üyeler** — Bireysel katılım, yalnız kaptan
- **Danışman** — Var

[MIT](LICENSE) özgün kodu kapsar. [T3 Foundation ICM-20948 sürücüsü](https://github.com/t3gemstone/examples/tree/1df986fb53307ea811e0e8e20349b13e712832b7/imu) değiştirilmeden [Apache-2.0](surucu/LICENSE) ile korunur. [Python](https://docs.python.org/3/license.html) PSF, [NumPy](https://numpy.org/doc/stable/license.html) BSD-3-Clause. Test verisinin kaynak ve kapsamı [test notunda](test-seti/README.md) açıklanmıştır. Test kesitleri ve yapay referanslı kopyalar depo lisansı (MIT) kapsamındadır.
