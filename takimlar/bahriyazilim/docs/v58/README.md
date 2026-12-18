# Dalgalı ve aralıklı dolum · V5.8

**Soru** — Dalga varken yükselen bir su seviyesi ile yerinde salınan bir yüzeyi ayırabilir miyiz? Düzenli aralıklarla gelen dolum durduğunda ne olur?

Bu arşiv [V5.8 kaynak koduyla](https://github.com/batuhanmuyltlu-prog/challenge-01/tree/fd97602408551da749852c0411aa9ca284c8d8db/takimlar/bahriyazilim) Mac CPU’da üretildi. Aşağıdaki komutlar bu eski sürüm içindir. [Güncel deneyler](../v59/README.md). Önceki O1-03 sonuçları önceki sürümlere aittir. Ağ ağırlıkları aynı kaldı. [İzleyici](../../src/takip.py) ve [ek eğilim hesabı](../../src/egilim.py) değişti.

## Panelde hangi modu seçmeli?

**Sürekli izleme** varsayılandır. Döngü tahmini kapalıdır. Dalgalı ve sürekli yükselen seviyeler için bu ayarı kullanın. Bilinen bir periyotta tekrar dolan düzeneklerde **Sonraki dolumu tahmin et** kutusunu işaretleyin. Mod değişikliği ölçümü baştan başlatır. Kaydı önce dışa aktarın. Periyodik tahmin, bir sonraki dolumun yapılacağı varsayımına dayanır.

| 244 yapay dizi | V5.7 | V5.8 panel varsayılanı | V5.8 döngü açık |
|---|---:|---:|---:|
| Dalgalı dolumda en az 5 sn erken | 10/44 | 44/44 | 44/44 |
| Aralıklı dolumda en az 5 sn erken | 6/44 | 1/44 | 44/44 |
| Geçiş olmayan dizide yanlış ön uyarı | 4/156 | 0/156 | 20/156 |

Yukarıdaki karşılaştırmada her sütunun ayarı sabittir. Sonuca bakarak deney başına en iyi modu seçmedik. Aşağıdaki V5.8 sütunları ve komut satırı izleyicisi döngü tahmini açık hâli gösterir. JSON raporunda sürekli izleme için `surekli` anahtarı kullanılır.

## Ölçümden uyarıya

Dalgalı dolumda son 12 saniye altı parçaya ayrılır. Birkaç kez tepe ve çukur görüldükten sonra parçaların ortalamaları tutarlı yükseliyorsa ortalama seviyenin eşiğe kalan süresi hesaplanır. Böylece tek bir dalga tepesini kalıcı artış sanma riski azalır. Gerçek eşik bildirimi yine ölçülen seviyeye bağlıdır.

Aralıklı dolumda en az üç tamamlanmış yükseliş, benzer süre ve benzer seviye artışı aranır. Sonraki bir dolum eşiğe götürebilecekse panel **koşullu ön uyarı** verir. Bir sonraki döngü başlamazsa tahmin bırakılır. Seviye toleransı yalnızca öngörü içindir. 12 cm bildiriminin eşiği değişmez.

## Sayısal girdiler

Önceki iki regresyon testi aynı sinyali ve en az 5 saniyelik erken uyarı şartını koruyor. T1’de ilk uyarı 14,8 sn, ortalama seviyenin hedef zamanı 30 sn. T5’te ilk uyarı 73,2 sn, hedef 82 sn. Bunlar doğrudan santimetre değerleriyle yapılan izleyici testleridir.

[244 dizi ve ham sonuçlar](v58.json) · [Yeniden üretim](../../training/egilim_sina.py). Aynı girdilerde önceki algoritma ve V5.8 karşılaştırıldı. İlk dört satır hedef zamandan en az beş saniye önce ön uyarı veren dizi sayısını gösterir. Dalga varken hedef zaman dalganın anlık tepesiyle değil ortalama seviyenin geçişiyle tanımlanır.

| Yükselen seviye | V5.7 | V5.8 |
|---|---:|---:|
| Dalga ve dolum | 8/24 | 24/24 |
| Aralıklı dolum | 6/24 | 24/24 |
| İki dalga ve gürültüyle dolum | 2/20 | 20/20 |
| Aralıkları değişen dolum | 0/20 | 20/20 |

Aşağıdaki satırlarda küçük değer daha iyi. Tek bir ön uyarı verilmesi o diziyi yanlış uyarılı sayar. Koşullu uyarılar da sayılıyor.

| Eşiğe ulaşmayan dizi | V5.7 | V5.8 |
|---|---:|---:|
| Sabit ve azalan dalga, gürültü | 0/72 | 0/72 |
| İki dolum sonrası duruş | 4/24 | 0/24 |
| Yalpa ve tek dolum | 0/40 | 0/40 |
| Altı döngüden sonra yedincinin iptali | 0/20 | 20/20 |

**Bedeli** — Toplam yanlış ön uyarılı dizi 4/156’dan 20/156’ya çıktı. İptal örneklerinde son dolum başlayana kadar görüntüden gelecek davranış anlaşılamaz. 20 iptalin hiçbirinde eşik bildirimi olmadı ve deney sonunda açık uyarı kalmadı. Operatör koşullu uyarıyı izlemelidir. Bu çıktı tek başına pompa komutu için uygun değildir.

## Görüntüden uyarıya

[1.475 yapay RGB kare](goruntu.json) · [Üretici ve ölçüm kodu](../../training/goruntu_egilim.py). Tek model çıktısı her iki izleyiciye de verildi. V5.7 iki dolumda da erken uyarı üretemedi. V5.8 sonuçları aşağıda.

| Senaryo | Hedef | İlk ön uyarı | Eşik bildirimi |
|---|---:|---:|---:|
| Dalgalı dolum | 30,0 sn | 15,2 sn | 30,4 sn |
| Aralıklı dolum | 82,0 sn | 73,2 sn | Yok |
| Sabit dalga, iki dolum sonrası duruş | Yok | Yok | Yok |
| Son döngü iptal | Yok | 73,2 sn, son uyarılı kare 80,6 sn | Yok |

Aralıklı görüntüde gerçek seviye senaryo sonunda tam 12 cm’de kalıyor. Görüntüden ölçülen yükseklik biraz daha düşük kaldığı için eşik bildirimi kaçtı. Erken uyarı ve eşiğin doğrulanması ayrı değerlendirilmelidir. Bu sentetik deneyler geliştirmede kullanıldı, bağımsız saha doğrulaması sağlamaz.

## Gerçek dolum ve telemetri

[Anonim A3 kısa kaydının](../a3k/README.md) üç CPU tekrarında 349 satırlık ölçüm çıktıları aynıydı. 323 karede seviye okundu. 42 görsel etiket ±0,5 cm içinde kaldı. Ön uyarı 40,0 sn’de, eşik 53,6 sn’de. İlk ön uyarı anındaki 4,5 sn tahmin, gözlenen 9–11 sn’den kısaydı. Bu kayıtta ağ katkısı kapatıldığında da aynı 42 etiket tolerans içinde kaldı.

İsteğe bağlı yerel JSONL çıktısı için takım klasöründen boş bir dosya adı seçin.

```bash
python3 -B src/server.py --telemetri sonuclar-telemetri.jsonl --port 8765
```

[Çıktı biçimi](../../src/telemetri.py) her ölçüm için bir satır oluşturur. Panelin kalibrasyon kareleri dahil edilmez. Var olan dosyanın üzerine yazılmaz. Kaynak görüntüsü saklanmaz. Yerel dosyayı başka bir uygulama okuyabilir. Bir İDA’ya bağlanma, telsiz aktarımı veya pompa kontrolü yapılmadı.

- `seq` mesaj sırası, `stream` panel oturumu, `source` görüntü kaynağı, `t_s` kaynak saniyesidir.
- `level_cm` seviye, `limit_cm` eşik, `rate_cm_s` hız ve `eta_s` tahmini kalan süredir. Ölçüm yoksa `valid=false` ve değerler `null` olur. Yardımcı görsel okumalar bu alana girmez.
- `state=near` ön uyarıdır. `conditional=true` bir sonraki doluma bağlı olduğunu belirtir. `state=limit` kısa süreyle korunabilen eşik uyarısıdır. `above` o an raporlanan seviyenin eşikte veya üstünde olup olmadığını gösterir.

## Tekrar çalıştırma

Takım klasöründe her komuta yeni bir çıktı yolu verin.

```bash
python3 -B -m unittest discover -s tests
python3 -B training/egilim_sina.py --seed 5819 --out egilim.json
python3 -B training/goruntu_egilim.py --motor cpu --out goruntu.json
python3 -B training/kart_tekrar.py --motor cpu --tur 3 --out sonuclar-yerel
```

[O1 üzerinde karşılaştırma](../../KART.md). Uzun yerel tekrar hızları O1 donanım ölçümü değildir.
