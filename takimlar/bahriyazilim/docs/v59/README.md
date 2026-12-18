# V5.9 ölçüm doğrulaması

Mac CPU, Python 3.11, NumPy 1.26.4 ve ONNX Runtime 1.21.0 kullanıldı. ONNX ve TIDL dosyaları değişmedi. Bu sürüm için O1 ölçümü henüz yok. [Kartta doğrulama](../../KART.md).

## 12 cm çizgisinin iki yanı

[Eğitim hedefi](../../training/cnn.py) yüzey koordinatına yarım satır ekliyor. Önceki [çözücü](../../src/algila.py) dönüşte yine yarım satır ekliyordu. Artık o yarım satırı çıkarıyor. 192 satır ve 16 cm’lik alanda bir satır 0,083 cm’ye karşılık gelir. Deney eşiği aynı kaldı.

| CPU deneyi | V5.8 | V5.9 |
|---|---:|---:|
| 430 görünür karede ortalama mutlak hata | 0,1348 cm | 0,0814 cm |
| Mutlak hatanın 95. yüzdeliği | 0,2545 cm | 0,1779 cm |
| 60 kuru ve 10 örtülü karede yanlış ölçüm | 0 | 0 |
| Dalgasız 11,9 cm senaryolarında eşik bildirimi | 0/10 | 0/10 |
| Dalgasız 12,0 cm senaryolarında eşik bildirimi | 0/10 | 10/10 |
| Dalgasız 12,1 cm senaryolarında eşik bildirimi | 10/10 | 10/10 |
| Ayrı stres testinde ±0,5 cm isabet | 1.387/1.792 | 1.386/1.792 |
| Aynı stres testinde kuru karede hatalı ölçüm | 55/1.216 | 55/1.216 |

[Önceki eşik testi](esik-v58.json) · [Yeni eşik testi](esik.json) · [Ana test ve stres kararları](karsilastirma.json). Stres testinde bir yansıma karesi toleransı aştı. Dosyadaki karar kodları sırasıyla 0 ölçüm yok, 1 isabet, 2 kuru karede ölçüm, 3 tolerans dışı. Her grup için geçiş denetiminden sonraki sonuç kullanıldı.

Eşik bildirimi son 0,55 sn içindeki ölçümlerin kısa medyanına dayanır. Dalgalı dolum tahmini ise daha uzun süreli ortalamayı kullanır. Ortalama 11,9 cm’de kalsa da tepe 12 cm’yi geçtiğinde 10 dalgalı senaryonun 10’unda bildirim oluştu. Ortalama seviyeye göre bu, yanlış eşik uyarısıdır. 60 senaryo iki hız, dalga, zaman sapması ve kare kaybı kombinasyonlarını içerir. Bazı koşullar aynı görüntüyü kullanır.

## Ağın katkısı

[Doğrusal filtreyle kıyas](dogrusal.json). İki yöntem için 371 tohumlu aynı üretici, 1.500 eğitim örneği, aynı hedef ve 18 pozitif sınıf ağırlığı kullanıldı. Filtre 55 katsayılı lojistik regresyondur. Testte yalnızca konum puanlarını üreten model değişti. Kullanılan NumPy sürümleri farklı olduğundan eğitim karelerinin bit düzeyinde eşitliği doğrulanmadı.

| Yapay girdi | AQUA-Net | Doğrusal filtre |
|---|---:|---:|
| Ana test, ±0,5 cm isabet | 430/430 | 428/430 |
| Ana test, okunanlarda ortalama hata | 0,0814 cm | 0,1596 cm |
| Ek beş tohum, görünür su | 600/600 | 600/600 |
| Düşük ışık | 60/60 | 0/60 |
| Benekli fon | 0/60 | 1/60 |
| Koyu fon ve parlak su | 0/60 | 0/60 |
| Yağ filmi benzetimi | 60/60 | 60/60 |
| Perspektif | 60/60 | 60/60 |

Geliştirmede görülen ana test ve benzer üreticilerin ek örnekleri saha başarısını ölçmez. Hata ortalaması yalnızca okunan kareleri kapsar. İsabetin paydasında okunamayan görünür kareler de var.

[A3 kısa kesiti](saha.json) · [Ağ çıktısı değiştirme deneyi](a3.json). Kuru referanslı yöntemde ağ açıkken ortalama hata 0,138 cm, kapatıldığında 0,129 cm. Mevcut veya önceki karelerden rastgele ağ çıktısı seçildiğinde hata 0,141 cm ve ilk uyarı 41,6 sn oldu. Üçü de 42/42. Referanssız yol bu sahnede 0/349 okuma verdi. Bu nedenle benekli kap için kuru referans öneriyoruz.

Gerçek kesitte ön uyarı 40,0 sn’de, cetvel geçişi yaklaşık 49–51 sn’de ve eşik bildirimi 53,6 sn’de. İlk tahmin 4,5 sn ile gerçekleşen süreden kısa. Satır düzeltmesi bu optik gecikmeyi gidermedi. Etiketler tek geliştirme çekimine ait görsel tahminlerdir. [Kaynak cetvel görüntüleri](../a3k/cetvel.png).

## Uyarıların anlamı

[1.475 yapay RGB kare](rgb.json) üzerinde dalgalı dolumda her iki mod 15,0 sn’de ön uyarı, 30,2 sn’de eşik bildirimi verdi. Aralıklı dolumda 82,0 sn’deki geçiş 82,8 sn’de bildirildi. Sürekli modda ön uyarı yoktu. Döngü açıkken 73,2 sn’de koşullu ön uyarı verildi.

| [244 sayısal dizi](sinyal.json) | Sürekli izleme | Döngü açık |
|---|---:|---:|
| Dalgalı dolumda en az 5 sn erken | 44/44 | 44/44 |
| Aralıklı dolumda en az 5 sn erken | 1/44 | 44/44 |
| Geçişsiz dizide yanlış ön uyarı | 0/156 | 20/156 |

20 iptal eşinin tamamında girdiler aynıyken ilk koşullu uyarı da aynıydı. Son dolum gerçekleşmediğinde, planlanan başlangıçtan son koşullu karenin hemen ardından gelen ilk temiz kareye kadar ortalama 1,24 sn geçti. Bu 20 yanlış uyarı toplamda sayıldı. İptallerde eşik bildirimi oluşmadı.

Panel ve değerlendirmede varsayılan sürekli izlemedir. Panelde **Sonraki dolumu tahmin et** veya çevrimdışı ölçümde `AQUA_DONGU=1` ile açılır. `ortam.json` seçimi, CSV’de `kosullu` ilgili kareyi gösterir. [Telemetride](../../src/telemetri.py) `conditional` koşullu öngörü, `above` anlık raporlanan seviyenin eşiğe ulaşması, `latched` ise tutulan eşik uyarısıdır. Kısa ölçüm kaybında kilit sürebilir. Akış kesilirse yeni paket üretilmez. İzleyici sıfırlanınca kilit de silinir. Bu çıktı otomatik pompa kontrolü için kullanılmamalıdır.

## Yeniden üretme

Takım klasöründe, yeni çıktı adlarıyla çalıştırın. Geçmiş karşılaştırma için [V5.8](https://github.com/batuhanmuyltlu-prog/challenge-01/tree/fd97602408551da749852c0411aa9ca284c8d8db/takimlar/bahriyazilim) kullanıldı. Eski sürümün dinamik testini çalıştırmak için son komutta nokta yerine eski takım klasörünü verin.

```bash
python3 -B -m unittest discover -s tests
AQUA_MOTOR=cpu AQUA_DONGU=0 bash degerlendir.sh
python3 -B src/saha.py --motor cpu --out yeni-saha
python3 -B training/goruntu_egilim.py --motor cpu --out rgb.json
python3 -B training/egilim_sina.py --seed 5819 --out sinyal.json
python3 -B training/gecis_kiyas.py stres.json
python3 -IB training/dogrusal_taban.py . dogrusal.json
python3 -IB training/ablasyon_a3.py . a3.json
python3 -IB training/esik_dinamik.py . esik.json
```
