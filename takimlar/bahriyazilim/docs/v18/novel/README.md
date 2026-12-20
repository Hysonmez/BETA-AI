# V1.8 · Valkyrie VI ile tekne değişimi sınaması

**Bir yeni tekne, bir kayıt, 1.106 istek.** Bu paket teknik hazırlık ve veri denetimi içerir. Eğitim, tahmin ve başarı hesabı yapmaz. [İşlem planı](plan.md) kaynak incelendikten sonra ve bu kayıtta model çalıştırılmadan önce yazıldı.

## Kaynak ve atıf

Anum Pirkani (2024), veri toplama Dillon Kumar, University of Birmingham. [STREAM, Maritime Environment, Side-looking Perspective, sürüm 1](https://doi.org/10.5281/zenodo.14174138). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bahriyazılım ekibi PC4 jiroskop verilerini seçti, birimlerini dönüştürdü, göreli zamanla bloklara ayırdı ve değerlendirme pencerelerini oluşturdu. Türetilmiş veri aynı lisansla sunuluyor. Kaynak sahiplerinin projeyle ortaklığı veya onayı ima edilmez.

Gosport Marina, Portsmouth çevresindeki deneyde Valkyrie VI üzerindeki üç Xsens 680G aygıtından yalnızca çatıdaki PC4 kullanıldı. Farklı aygıtların eşzamanlı kayıtları ek seyir sayılmadı. Kaynağın deney geneli için verdiği yaklaşık Douglas 3 deniz durumu her saniyeye atanamaz. Duruş ve hareket bölümleri ayıklanmadı. Radar ve kamera dosyaları kullanılmadı. Bu sınamanın hedefi, hareketli teknede IMU ile gözlenen açısal hızdır. Gerçek bir radarın ölçüm hatasını ölçmek için ayrı doğrulama gerekir.

## Bağımsızlık

[CANOE dizinindeki](https://canoe-data.s3.amazonaws.com/?list-type=2&delimiter=%2F) sekiz kayıt kimliğinin tamamı [V0.8 listesinde](../../sources08.json) zaten bulunuyordu. Yeni zaman dilimleri aynı seferlere ait kalacaktı. Bu nedenle farklı bir tekne ve kaynağa geçildi. STREAM kaydı önceki bir arama sonuçları listesinde yer almıştı. Önceki STABIL eğitim, ayar ve sınama paketlerinde bu teknenin verisine rastlanmadı.

[Ek denetim](check.py) bu kayıtta her isteğin olası on başlangıcının tamamını taradı. Her giriş üç eksende ardışık 20 bloktan oluşur. İşaretli sıfırlar eşitlenerek float32 düzeyinde karşılaştırıldı. 11.060 ayrı girişin, eğitim ve geliştirme kayıtlarındaki 167.623 geçmişle ve önceki dokuz sınama grubundaki 113.900 geçmişle [birebir eşleşmesi yok](disjoint.json). Bu kontrol döndürülmüş, yuvarlanmış veya benzer hareketleri dışlayamaz. Temel ayrım tekne ve kayıt kökenidir.

Aynı kayda ait istekler ortak koşullardan etkilenir. 1.106 istek, tekne çeşitliliği hakkında 1.106 bağımsız gözlem sağlamaz. Gelecek sürümlerde bu sonuçlara bakarak ayar yapılırsa aynı kayıt artık daha önce görülmemiş bir sınama olarak sunulmamalıdır.

## Ölçüm ve saat

[Üreticinin MTi belgeleri](https://mtidocs.xsens.com/mti-system-overview) kalibre edilmiş üç eksenli açısal hızın birimini rad/s olarak veriyor. XBus paketleri içindeki `0x8023` alanı `0x8020` hızının 64 bit kayan noktalı gösterimidir. Eksenler sensör çerçevesinde bırakıldı. [Xsens iletişim kılavuzuna](https://www.xsens.com/hubfs/Downloads/Manuals/MT_Low-Level_Documentation.pdf) göre her mesajın uzunluğu ve sağlama toplamı, `0x1020` paket sayacı, `0x1060` zaman sayacı ve `0xE020` içindeki 11–13 numaralı jiroskop doyum bitleri denetlendi. Üreticinin metin çıktısının ilk iki sütunu ile ikili paketlerin iki sayacı 215.763 satırın tümünde eşleşti. Doyum bayrağına rastlanmadı.

| Denetim | Gözlem |
|---|---:|
| İlk ve son örnek arası | 5.530,8098 s |
| Örnekler arası en kısa, ortanca ve en uzun süre | 20,0 / 25,0 / 30,1 ms |
| Kaydedilmiş paketler arası sayaç artışı | 4, 5 veya 6 |
| 100 ms’lik tam aralık | 55.308 |
| 3 / 4 / 5 gerçek örnek içeren aralık | 5.604 / 49.570 / 134 |
| Her 5 saniyede bir başlayan 3,1 saniyelik tam görev | 1.106 |

Sayaç artışları tek tek 5 ms ile çarpıldığında gözlenen zaman farkları ile uyumlu, fark en çok 0,1 ms. Kayıt her ham sensör adımını içermiyor. Bloklarda az sayıda ölçüm bulunması kısa hareketleri kaçırabilir. Örnekler eşit ağırlıkla kullanıldı. Girdi °/s cinsinden üç eksenin blok ortalaması, hedef ise aynı bloktaki hız normlarının kareli ortalamasının karekökü. Ham örnekler arasında ara değer üretilmedi.

Paket on hedef saklar. [V1.8 karşılaştırma planı](../plan.md) ilk dokuz karar anını kullanır. Karar (j) için yalnız `g[i, j:j+20]` açılır. Hazırlık bloğundan sonra gelen `j+21` numaralı blok hedef olur. Her hedef zamanı ilgili bloğun son gerçek örneğidir. Bekleme ilk hedefe göre verilir. Sensörün örnekleme aralığı ile bir makinedeki çıkarım süresi farklı büyüklüklerdir. Burada canlı aktarım gecikmesi ölçülmedi.

## Tekrarlama

[Türetilmiş pakette](../../../data/novel18/sources.json) mutlak saat, konum, cihaz kimliği veya ham arşiv bulunmuyor. Komutlar takım dizininden çalıştırılır. İlk iki komut NumPy ile çevrimdışı çalışır. Son komut ayrıca mevcut proje bağımlılıklarını ve önceki veri paketlerini gerektirir. Hiçbiri tahmin üretmez.

```sh
python3 -B -m training.novel18
python3 -B docs/v18/novel/check.py
python3 -B docs/v18/novel/check.py --prior
```

[Üreticiyi](../../../training/novel18.py) baştan çalıştırmak için [Zenodo üstverisini](https://zenodo.org/api/records/14174138) `stream.json` ve [PC4 dosyasını](https://zenodo.org/api/records/14174138/files/PC4_Forward_RLG.zip/content) `PC4_Forward_RLG.zip` adıyla ayrı bir geçici klasöre kaydedin. Ham arşiv konum bilgisi içerdiğinden takım dizini dışında tutun. Aşağıda ilk yol bu geçici klasörü, ikinci yol henüz oluşmamış çıktı dizinini gösterir. Yerel ikinci üretimde hem NPZ hem kaynak listesi bayt düzeyinde aynı çıktı.

```sh
python3 -B -m training.novel18 --build ../hazirlik --out ../yeniden-uretim
```
