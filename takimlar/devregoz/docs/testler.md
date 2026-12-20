# Testler

İki tür test var: kart gerektirmeyen yazılım testleri ve O1 üzerinde yapılan testler. Kart çıktısı olmayan hiçbir donanım testi "geçti" sayılmadı.

## Yazılım testleri (kart gerekmez)

`bash scripts/check fast` şunları sırayla çalıştırır: kod denetimi (Ruff), derleme denetimi, 80 birim testi, kabuk betiklerinin sözdizimi, satır sonları ve yarışmanın resmî klasör denetimi (`olcum/kontrol.py`).

| Alan | Test | Örnek davranış |
|---|---|---|
| Kamera ve ayarları | 9 | Yalnız en yeni kare verilir; ayar geri okunarak doğrulanır; her yeniden açılışta tekrar uygulanır |
| Görüntü geometrisi | 6 | Kutular kırpma ve ölçekten sonra doğru yere döner; canlı ve kayıtlı yol aynı tensörü üretir |
| Model çıkışı | 8 | Bozuk çıkış hata verir; bir parçada en güçlü etiket kalır |
| Kart tanıma ve sayım | 4 | Dört kart, hatalı sayımlarla da tanınır; bilinmeyen sahnede yalnız sayım yapılır |
| Sayfa ve sunucu | 7 | Sunucu yalnız kendi makinesini dinler; her kare bir kez gönderilir; sayfa dış kaynak kullanmaz |
| Görüntü modu | 6 | Klasör ve yükleme çalışır; bozuk dosya reddedilir |
| Metrikler ve rapor | 8 | mAP, pycocotools ile karşılaştırılır; sonuç dosyası resmî denetleyiciden geçer |
| Test seti ve değerlendirme | 6 | Eksik, fazla ve bozuk örnekte çalışma durur |
| Model sözleşmesi | 11 | Dosya özeti tutmazsa kurulum başarısız olur; sınıf listeleri her yerde aynıdır |
| Eğitim araçları | 6 | Eğitim ve test arasında sızıntı varsa ayırma reddedilir |
| Araçlar, kayıt, kaynak kullanımı | 9 | Okunamayan değer sıfır değil, boş yazılır |

## O1 üzerindeki testler

| Test | Kabul ölçütü | Sonuç |
|---|---|---|
| Referans model hızlandırıcıda | bütün düğümler C7x'te, hatasız | geçti: 283/283 düğüm, yaklaşık 9,5 ms |
| Kamera, 60 sn | en az 1.710 kare, kopma yok | geçti (3. deneme): 1.799 kare. İlk iki deneme 921 ve 1.601 kareyle kaldı |
| Resmî değerlendirme | `calistir.py` başarılı, INT8 kaybı en çok 0,03 | geçti: mAP@0.5 0,968, kayıp 0,006 |
| CPU ve TIDL karşılaştırması | aynı 20 görüntü, ayrı süreç | geçti: 1.462 ms ve 26,8 ms |
| Canlı deneme, dört kart | yanlış kart adı 0 | geçti: 26 durgun anda 0 yanlış ad, 23'ünde bütün sayılar doğru |
| Boş masa, 60 sn | kutulu kare en çok %5 | geçti: %0. Masada başka nesne yoktu |
| Kararlılık, 10 dakika | hata 0, bellek farkı en çok %5 | geçti: hata 0, bellek farkı %1,7, en yüksek 74,7 °C, 17,9 tespit/sn, kamera 29,9 kare/sn. Masa boştu |
| Kamera kopması, 3 kez | kopukken kutu 0, kendiliğinden geri gelme | geçti: 5 saniyelik üç kopmada görüntü 6,1-6,2 sn kesildi, sonra uygulama kendisi devam etti. Kablo çekilmedi, USB aygıtı Linux üzerinden kapatılıp açıldı |
| Sıfırdan kurulum | README adımları hatasız, aynı puan | geçti: 466 paket kaldırılmış kopyada kurulum betiği, resmî ölçüm (0,968) ve canlı uygulama çalıştı |
| Yeniden başlatma | kamera ve hızlandırıcı kendiliğinden hazır | geçti: açılıştan sonra kamera görüldü, resmî ölçüm yine 0,968 |
| Kamerasız, tek seferlik | her görüntü için hızlandırıcı sonucu | geçti: 45 / 45 görüntü |
| Kamerasız, klasöre yeni dosya | sayfada görünür | geçti: yaklaşık 0,3 sn. İlk denemede kaldı, çünkü test önce görüntü yüklemişti ve yüklenen görüntü klasörün yerine geçer; temiz başlatmayla tekrarlandı |
| Sayfadan görüntü yükleme | JPEG ve PNG kabul, bozuk dosya ret | geçti: 200, 200, 400 |

Resmî değerlendirme betiği `degerlendir.sh`'ı ağ bağlantısı olmayan ayrı bir ağ alanında çalıştırır; değerlendirmenin internetsiz çalıştığı böylece doğrulanmış olur.

## Yapılmayan testler

| Test | Neden |
|---|---|
| Enerji tüketimi | Kartta güç sensörü yok, harici güç ölçer kullanılmadı |
| Eğitimde olmayan bir kart | Denenmedi; bu konuda başarım iddia edilmiyor |
| Farklı masa, yükseklik ve ışık | Sistematik ölçülmedi |
| Kameradan ekrana toplam gecikme | Ayrıca ölçülmedi; sayfa yalnız tespitin yaşını gösterir |
| Parçası sökülmüş kart | Denenmedi; eksik parça yalnız örtülerek gösterilebilir |
| Yeni yazılmış imajda kurulum | Yapılmadı. Yerine, imajdan sonra kurulan 466 paket geçici bir dosya sistemi kopyasında kaldırılıp README adımlarıyla yeniden kuruldu |

## Komutlar

```bash
bash scripts/check fast                                            # yazılım testleri (takım klasöründe)
sudo python3 olcum/calistir.py --takim devregoz                    # resmî değerlendirme (kartta, repo kökünde)
bash scripts/kart_testleri.sh h01 <kamera>                         # kamera, 60 sn (kartta, root)
bash scripts/kart_testleri.sh b01                                  # CPU ve TIDL karşılaştırması
bash scripts/kart_testleri.sh canli H04 <kamera>                   # boş masa, 60 sn
bash scripts/kart_testleri.sh canli B05 <kamera>                   # 10 dakika kararlılık
```
