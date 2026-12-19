# V7.5 · Isınma uyarısı ve sıcaklık tahmini

**O1-11 üzerinde yeni 10 dakikalık ölçüm** · 600 canlı HDC2010 örneğinde 561 ortak hedefi karşılaştırdık. V7.3’e göre 30 saniyelik sıcaklık tahmininin ortalama mutlak hatası 0,1059 °C’den 0,1055 °C’ye düştü (%0,4 azalma). Farkın yaklaşık %95 aralığı sıfırı içerdiği için kalıcı bir kazanım gösteremiyoruz. Son ölçümü korumanın hatası 0,1104 °C oldu.

V7.3 yedi sıcaklık artışının altısını, V7.5 ise yedisini de önceden haber verdi. İki sürümde de karşılıksız uyarı veya yarım kalan değerlendirme penceresi yoktu. V7.5’in ortanca ön uyarı süresi 2 saniyeydi. Bunlar yazılımın sıcaklık artışı kuralına göre ölçüldü. Bağımsız tehlike etiketi yok.

**Önceki 30 dakikalık geliştirme kaydı** · Yedi karşılıksız ısınma uyarısı sıfıra düştü. Yakalanan artış sayısı 14/15’ten 15/15’e çıktı. Ortanca ön süre 2,5 saniyeden 2,0 saniyeye kısaldı. Bu kayıt ayar seçiminde kullanıldı.

[Ölçüm planı](plan.md) · [Sabit girdiler](girdi.sha256) · [Yeni ham kayıt](sensor.jsonl) · [Olay zamanları ve sayısal sonuçlar](sonuc.json) · [Tekrar betiği](../../training/kanit75.py)

![Aynı sıcaklık ölçümlerinde iki tahmin ve uyarılar](sicaklik.svg)

## Yeni zaman diliminde sonuçlar

Aynı kartta 1 Hz örnekleme ile her iki yöntem aynı anda çalıştı. Her tahminin hedefi 30 adım sonrasıdır. İlk on örnek geçmişi oluşturdu. İlk hedef 39. saniyededir. 600/600 örnek önceki ortam modelinin eğitim aralığı dışındaydı. Kartta tutulan iki sürümün çıktıları aynı ölçümlerde baştan hesaplandı.

| Yöntem | Sıcaklık MAE (°C) | Nem MAE (yüzde puan) | Yakalanan artış | Karşılıksız | Kaçan | Eksik pencere | Ortanca ön süre (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7.3 | 0,10589 | 0,11043 | 6/7 | 0 | 1 | 0 | 5,5 |
| V7.5 | 0,10548 | 0,11043 | 7/7 | 0 | 0 | 0 | 2,0 |
| Son ölçüm | 0,11040 | 0,11152 | — | — | — | — | — |

Panelin sıcaklık hatası eksi önceki sürümün hatası -0,00042 °C (yaklaşık %95 aralık -0,01007 ile 0,01394 °C). Son ölçüme göre fark -0,00493 °C (yaklaşık %95 aralık -0,01252 ile 0,00363 °C). Eksi değer V7.5 lehinedir. Aralıklar 60 örneklik eşli hareketli bloklar ve 2.000 yeniden örneklemeyle elde edildi. Hedef pencereleri örtüşür. Bu kısa seri tek kartın tek oturumuna aittir.

## Geliştirmede kullandığımız kayıt

[Önceki deneydeki](../v74/README.md) 1.800 sensör ölçümünü yeniden oynattık. 1.761 tahmin hedefi vardı. V7.3’te 474, 594, 681, 998, 1200, 1338 ve 1441. saniyelerdeki uyarılardan sonra 30 saniye içinde eşleşen artış olmadı. Yeni kural bu zamanları girdi olarak kullanmaz.

| Yöntem | Sıcaklık MAE (°C) | Nem MAE (yüzde puan) | Yakalanan artış | Karşılıksız | Kaçan | Eksik pencere | Ortanca ön süre (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7.3 | 0,13237 | 0,14738 | 14/15 | 7 | 1 | 0 | 2,5 |
| V7.5 | 0,11592 | 0,14738 | 15/15 | 0 | 0 | 0 | 2,0 |
| Son ölçüm | 0,12694 | 0,18322 | — | — | — | — | — |

## Ne değişti?

- [Sıcaklık tahmini](../../src/iklim7/sicak75.py) son üç örneğin ortalamasını önceki iki üçlü blokla karşılaştırır. Son ölçüme iki farkın 0,90 ve 0,35 ağırlıklı toplamını ekler. 93 örnek birikince 90 saniye önceki üçlüye göre farkın onda birini çıkarır. Düzeltme ±0,20 °C ile sınırlıdır. Bu, kısa vadeli bir eğilim hesabıdır. Katsayılar eski seri üzerinde incelenerek seçildi. Nem tahmini ve görüntü ağı değişmedi.
- Önceki yöntemde birikimli sapma veya çevrim tahmini tek başına uyarı üretebiliyordu. Yeni kural 10 saniye önceki beşli medyanı referans alır. Son üç örnek azalmıyorsa, sondan ikinci örnek referansın en az 0,03 °C ve son örnek en az 0,07 °C üzerindeyse uyarı verir. Üçü de en az 0,08 °C yukarıdaysa küçük geri çekilmeleri kabul eder. Yeni uyarı için son uyarıdan 30, son artıştan 28 saniyeden fazla geçmesi gerekir. İki saniye, beşli medyanın merkez gecikmesidir.
- [Artış etiketi ve eşleştirme](../../src/iklim7/dongu.py) sabit. Ardışık 1 Hz akışta son beş ölçümün medyanı on saniye önceki medyana göre en az 0,08 °C yükselirse, 30 saniyelik bekleme kuralıyla artış kaydedilir. Her uyarı sonraki 1–30 saniyede en fazla bir artışla eşleşir. Gözlem süresi yetmeyen pencere ayrı kalır. Uyarı, yükseliş başladıktan sonra ve medyan bunu doğrulamadan hemen önce gelebilir. Bu süre sıcaklık tahmininin 30 saniyelik ufku değildir.
- 42 °C sanal fan açma ve 40 °C kapatma eşikleri değişmedi. Yeni kural fiziksel cihaz yönetmez. Hızlı veya tek örneklik değişimlerde ön uyarı kaçabilir. [Panel](../../src/ida.py) hem eski tahmini (`pred72`) hem V7.5 tahminini (`pred75`) taşır. Yeni ve eski uyarılar `warning` ile `warning73` alanlarıdır.

## Tekrar

Takım klasöründe yerel bağımlılıklarla çalıştırın.

```bash
python3 -B training/kanit75.py
python3 -B -m unittest discover -s tests
```

O1 üzerinde HDC2010 ve kart ortamı hazırken, yeni bir 10 dakikalık kayıt için boş bir çıktı adı seçin.

```bash
sudo bash -c 'source /opt/t3-edgeai-env && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B training/kayit75.py yeni.jsonl'
PYTHONPATH=training python3 -B -c "from kanit75 import *; print(score(read(Path('yeni.jsonl')),True))"
```

Önceki deneylerin girdi özetleri değişmedi. Eski doğrulama betikleri V7.3 dönemindeki [ida.py kopyasını](../v74/kaynak/ida.py) kendi dosya özetiyle doğrular. Yeni sürümün kontrolleri güncel kaynakları kullanır.
