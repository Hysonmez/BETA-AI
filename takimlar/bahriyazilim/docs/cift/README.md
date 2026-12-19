# Referans ve güncel görüntüyle su çizgisi takibi

Bu deneyde, aynı kapta sabit kalan kenarlardan suyun değiştirdiği bölgeleri ayırmak istiyoruz. Mevcut AQUA-Net ve resmî ölçüm yolu korunuyor. **Çift görüntü modeli** panelde isteğe bağlıdır. Sonraki [O1-11 kart ölçümünde](../v6/README.md) bu yol üç yeni kayıtla sınandı.

[Dolum durduğunda ön uyarı deneyi](DURAKLAMA.md). Yaklaşık 10 cm’de duran kayıtta çift görüntü seçeneğinin toplam ön uyarı süresi 14,4 sn’den 10,6 sn’ye indi. İki ön uyarı da oluştu.

## Gerçek su deneyi

Mac CPU ile [A3 kısa kesitinin](../a3k/README.md) aynı on başlangıç karesi ve sonraki 349 kare tüm yöntemlere aynı sırayla verildi. Seviye ve zaman etiketleri çıkarım bittikten sonra açıldı. Etiketler daha önce geliştirmede kullandığımız tek bir dolumdan alınan 42 görsel tahmindir. Etiketsiz karelerde doğruluk bilinmiyor.

| Yöntem | Okuma / 349 | ±0,3 cm | Ortalama mutlak hata | Ön uyarı | 12 cm bildirimi |
|---|---:|---:|---:|---:|---:|
| Optik takip, ağ kapalı | 323 | 39/42 | 0,1289 cm | 40,0 sn | 53,6 sn |
| V5.9 | 323 | 39/42 | 0,1380 cm | 40,0 sn | 53,6 sn |
| Çift görüntü, CPU | 330 | 41/42 | 0,1137 cm | 41,6 sn | 50,2 sn |
| Çift görüntü, TIDL8 x86 benzetimi | 330 | 41/42 | 0,1135 cm | 41,6 sn | 50,4 sn |

Dördü de ±0,5 cm içinde 42/42. Cetvelde 12 cm geçişi yaklaşık 49–51 sn. Yeni CPU bildirimi bu aralığın içinde. İlk ön uyarı geçişten yaklaşık 7,4–9,4 sn önce geldi. V5.9 daha erken uyardı. İlk geri sayım yeni modelde 4,4 sn ile gerçekleşen süreden kısaydı. Hata farkı cetvel okumasındaki belirsizlikten küçük olabilir.

[CPU ölçümleri](a3.json) · [TI benzetimi](benzetim.json) · [Kontrol deneyleri](duyarlilik.json)

**Ağ çıktısını değiştirince ne oluyor?** Aynı anda veya geçmişte üretilmiş ağ haritalarından rastgele seçerek 20 tekrar yaptık. Ortanca eşik zamanı 53,6 sn, ortanca mutlak hata ortalaması 0,1181 cm. Bir tekrarda hata 0,1136 cm oldu. Bu kesitte doğru zamanlı ağ çıktısının en açık etkisi eşik zamanında görülüyor. Ortalama hata tek başına kesin üstünlük göstermiyor.

**Işık ve hareket.** Aynı videoya uygulanan yedi dönüşüm ayrı çekim sayılmaz. Pozlamayı tüm karelerde 0,55 ile çarpıp 3 gri düzey standart sapmalı gürültü eklediğimizde V5.9 ve yeni model hata ortalamaları 0,1569 ve 0,1259 cm oldu. Başlangıç sonrası parlaklığı 12 birim düşürdüğümüzde ±0,5 cm isabeti 39/42’den 41/42’ye çıktı. Düşük ışıkta gerçek çekimle sınamak gerekiyor.

## Daha uzun kayıtlar

[Beş dosyanın ölçüm özeti](ozel-ozet.json). Bunlar dört fiziksel çekimdir. B2, B1’in kısaltılmış halidir. A3 kısa kesiti de uzun A3 ile aynı dolumdur. Özel dosyalar dağıtılmadığından bu tablo dışarıdan tekrarlanamaz. Burada A1–A3 standart boş başlangıç, B1–B2 kısmi başlangıç kullanır. Üstteki kısa kesitte hızlı başlangıç ve şerit düzeltmesi kullanıldı.

| Kayıt | Okuma V5.9 → çift | Ön uyarı (sn) | Eşik (sn) |
|---|---:|---:|---:|
| A1 susuz | 0 → 0 | Yok | Yok |
| A2 beyaz zemin | 441 → 444 | 62,8 → 62,6 | 78,0 → 77,6 |
| A3 benekli | 358 → 363 | 53,4 → 52,4 | 63,6 → 63,8 |
| B1 aralıklı | 299 → 299 | 50,4 → 50,6 | 58,8 → 58,4 |
| B2 kesit | 185 → 185 | 28,6 → 28,6 | 36,8 → 36,4 |

## Karar nasıl veriliyor?

1. Aynı hareket düzeltmesinden geçen başlangıç ve ölçüm görüntülerinde on dikey şerit incelenir. [Altı kanal](../../src/cift_girdi.py) başlangıç ve şu anki yatay dokuyu, parlaklık farkını, iki dikey değişimi ve ortalamadan sapmayı içerir. İki yöndeki parlaklık değişimi de korunur.
2. [Ağ](../../model/cift.onnx) her şeritte her satıra puan verir. [Birleştirme kodu](../../src/cift.py) optik adayın ağırlığını en fazla %35 artırabilir. Optik puanı sıfır olan bir satır tek başına ağ oyuyla geçerli olamaz.
3. Seçilen optik konumun en fazla yedi satır yakınında ağ tepesi aranır. Şerit desteği arttıkça ağın payı artar, güçlü optik kenarda veya doğrulanmış şerit düzeltmesinde azalır. Konum düzeltmesindeki pay en fazla %80’dir. Bu değer olasılık değildir.

Yalnızca ham ağ tepesini kullanan tanılama deneyinde 214 yapay sulu örneğin 203'ünde en fazla altı satır fark vardı. 86 yapay kuru örneğin 25’inde yanlış aday oluştu. Bu nedenle optik kontroller ve zaman doğrulaması korunur. Bu test eğitim üreticisini farklı tohumla kullanır.

## Çalıştırma

Takım klasöründen çalıştırın. Her çıktı için yeni bir dizin seçin. İlk komut dört yöntemi ve karıştırma kontrolünü, ikinci komut 20 tekrarı çalıştırır.

```bash
python3 -B training/cift_kiyas.py --motor cpu --stres --out sonuclar-cift
python3 -B training/cift_kontrol.py --out duyarlilik.json
AQUA_MOTOR=cpu python3 -B src/server.py --port 8765
```

Panelde dosya veya kamera seçin. Ölçeği ayarlayıp alanı işaretleyin. Çift görüntü kutusunu açın. İlk beş saniye boşsa **Boş kapla başlat**, sabit üst desen ve alt yarıda su varsa **Benekli fon · Kısmen dolu** seçin. Yalnızca dosyada, ilk saniyesi kuru olan A3 kısa kesiti için **Hızlı başlangıç** kullanın. CSV’de `cift_goruntu` yöntemi, `ag_payi` konum düzeltmesindeki ağırlığı gösterir. Donanım çağrı sayacı panel sunucusu boyunca birikir.

[Özel NPZ hazırlığı](../v51.md) ardından `python3 -B training/cift_kiyas.py --kayit klip.npz --baslangic bos --out sonuclar-yeni` komutunu kullanın. Kısmi başlangıçta `kismi` seçilir. Özel girdi çalışmasında etiketler okunmaz, sonuçlarda doğruluk iddiası yoktur.

## Eğitim ve derleme

[Eğitim](../../training/cift_egit.py) yalnız 3.000 sentetik görüntü çiftiyle 18 dönem sürdü. [Eğitim günlüğü](egitim.txt). İlk 2.400 çiftlik denemede ağın güçlü kap kenarlarını seçtiğini gördük. Son eğitimde yatay parlak bantlar ve hizalama hataları eklendi. Renkli görüntülerin gri düzey ve doku değişimleri kullanılıyor. Ağırlıklar gerçek karelerle eğitilmedi. Tasarım ve yöntem seçimi eski çekimlerden etkilendi.

[Ortamlar](../deney.md) ile sırasıyla PyTorch, ONNX ve x86 TI ortamında çalıştırın. Çift görüntü modeline ait TIDL8 dosyaları ayrı `model/cift-tidl8` dizinindedir. Özel derleme çıktısını var olan modelin üzerine yazmayın.

```bash
python3 training/cift_egit.py cift-agirlik.npz
python3 training/aktar.py cift-agirlik.npz cift.onnx
# Derleme öncesinde yeni bir çalışma kopyasında cift.onnx dosyasını model/cift.onnx olarak yerleştirin.
python3 training/tidl.py yeni-cift 8 --cift
python3 training/tidl.py yeni-cift 8 --cift --compare
```

ONNX aktarımının ilk sekiz örneğinde PyTorch’tan en büyük mutlak fark 0,00000477 oldu. TI x86 araçlarında 9 düğüm tek alt grafiğe aktarıldı. 60 yapay çiftte CPU’nun pozitif puan verdiği 490 şeridin 474’ünde tepe farkı en çok bir satırdı. GraphViz görselleştiricisi yüklenemedi. Derleme ve sayısal sınama tamamlandı. Donanım doğrulaması için O1’de TI ortamı açıkken `python3 -B training/cift_kiyas.py --motor tidl8 --out sonuclar-kart-cift` kullanın. Gerçek kartta her çıkarım çağrısının TIDL işlem sayacı denetlenir.

[Yeni çekimlerin sınama planı](PROTOKOL.md)
