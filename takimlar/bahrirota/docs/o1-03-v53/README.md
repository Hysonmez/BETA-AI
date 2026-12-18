# AQUA V5.3 · Renkli gölgede seviye okuması

T3 Gemstone O1-03 · 18 Aralık 2026 · [V5.2 karşılaştırması](../o1-03-v52/README.md)

Aynı 128 yapay renkli gölge karesinde TIDL8 ile **49 → 14**, CPU ile **52 → 15** hatalı seviye okuması oluştu. Bunlar izleyiciye girmeden önceki tek kare sonuçlarıdır. Her okuma bir alarm anlamına gelmez.

## Yöntem

[Standart mod](../../src/renk.py) V5.2’nin kabul ettiği çizgiyi denetler. Görüntüdeki on dikey şeridi çizginin yakınındaki maskelenmemiş ağ tepelerine göre hizalar. En az beş kullanılabilir şerit gerekir. Her şeritte 23 satırlık bir pencerede üst ve alt bölgenin parlaklık ve renk farkını hesaplar. Kenara çok yakın çizgilerde yeterli alan yoksa önceki karar korunur.

Parlaklık düşerken renk değişimi geniş bir alana yayılıyorsa ve belirgin parlama yoksa gölge olasılığı artar. Renk değişiminin hem iki hem altı satırda ne kadarının gerçekleştiğine bakmak hafif bulanık su çizgilerini korumaya yardımcı olur. Kullanılabilir şeritlerin yarısından fazlası gölgeye işaret ederse ölçüm verilmez. Bu kontrol tek başına bir su seviyesi üretemez. Boş kap ve benekli fon yolları ayrı çalışır.

## Kartta iki sürümün karşılaştırması

Her motor ve sürüm için 1.088 yapay kare işlendi. Görünür su için ±0,5 cm içinde kalan ölçümler isabet sayıldı. Okunamayan görünür kareler paydaya dahildir. Kuru karelerde her sayısal okuma hata sayıldı. Girdi özetleri her iki motorda karşılaştırıldı. [CPU](renk-cpu.json) · [TIDL8](renk-tidl8.json) · [Üretici ve ölçüm kodu](../../training/renk_kiyas.py)

| Grup | Kare | Ölçüt | CPU 5.2 → 5.3 | TIDL8 5.2 → 5.3 |
|---|---:|---|---:|---:|
| 1 · ince_iz | 64 | Hatalı okuma | 2 → 2 | 2 → 2 |
| 1 · golge_kenari | 64 | Hatalı okuma | 2 → 0 | 2 → 0 |
| 1 · renkli_golge | 64 | Hatalı okuma | 20 → 11 | 20 → 11 |
| 1 · parlama | 64 | İsabet | 61 → 61 | 61 → 61 |
| 1 · parlama_ve_iz | 64 | İsabet | 58 → 58 | 57 → 57 |
| 1 · dusuk_kontrast | 64 | İsabet | 57 → 57 | 57 → 57 |
| 2 · golge | 64 | Hatalı okuma | 12 → 3 | 10 → 3 |
| 2 · yansima | 64 | İsabet | 60 → 60 | 60 → 60 |
| 2 · normal | 64 | İsabet | 64 → 64 | 64 → 64 |
| 2 · renkli_golge | 64 | Hatalı okuma | 32 → 4 | 29 → 3 |
| 3 · sicak_golge | 64 | Hatalı okuma | 63 → 10 | 63 → 10 |
| 3 · soguk_golge | 64 | Hatalı okuma | 64 → 12 | 64 → 12 |
| 3 · bulanik_su | 64 | İsabet | 48 → 46 | 47 → 45 |
| 3 · parlak_su | 64 | İsabet | 64 → 63 | 64 → 63 |
| 4 · es_golge | 96 | Hatalı okuma | 40 → 13 | 37 → 12 |
| 4 · es_su | 96 | İsabet | 67 → 67 | 65 → 65 |

1. İlk 384 kare farklı ışık, eğim ve kontrast koşullarından oluşuyor.
2. Sonraki 256 kare V5.2 sonrasında oluşturuldu. İki grup da artık geliştirme verisi. Her iki grupta V5.2 çıktıları önceki kart raporuyla karşılaştırıldı.
3. Sıcak ve soğuk gölgeler ile bulanık ve parlak su içeren 256 kare ilk taslağın bulanık suyu da elediğini gösterdi. Bu sonuçla filtreyi değiştirdik. Son sürümde TIDL8 bulanık su isabeti 47/64’ten 45/64’e, parlak su isabeti 64/64’ten 63/64’e geldi. Özellikle yayvan su sınırları hâlâ elenebilir.
4. Ayarlar sabitlendikten sonra 96 çift oluşturduk. Her çiftte renk, gürültü, eğim ve koyu iz aynı, geçiş genişliği farklı. TIDL8’de gölgede hatalı okuma 37 → 12, suda isabet 65 → 65. Deney tek bir optik varsayımı sınar. Gerçek sahada keskin gölge ve bulanık sıvı aynı görünebilir.

## Yarışma betiği

O1-03’te [resmî betik](durum.json) 500 yapay kareyi işledi. [TIDL8](sonuc.json) ortalaması 12,79 ms, p95 gecikmesi 13,70 ms, [CPU](cpu.json) ortalaması 24,75 ms. TIDL8’de 500 donanım çağrısı doğrulandı. CPU’ya dönüş olmadı. Her iki motorda 430/430 görünür isabet, 60 kuru ve 10 kapalı karede sıfır sahte ölçüm, iki geçişte iki erken uyarı ve sıfır yanlış alarm görüldü. Bu yedi dizi geliştirmede kullanıldı.

[Ölçülen adayın dosyaları](aday.sha256) · [TIDL8 ortamı](ortam.json) · [CPU ortamı](cpu-ortam.json). Adaya sonuç belgeleri ve bunların doğrulama kodu sonradan eklendi. Model ve değerlendirme kodu aynı kaldı.

## Gerçek kayıtların sınırı

Mac CPU’da [standart mod](mac-standart.json) kuru A1’de 273 karede 20 → 16 ham, 8 → 5 takip sonrası hatalı okuma üretti. İki sürümde de ön uyarı ve alarm sıfır. Dolumlarda takip sonrası ölçüm sayısı değişmedi. A2’de 19/511, A3’te 0/456, B1’de 14/313, B2’de 9/198. Bu düzenekte standart mod gerçek dolumu güvenilir şekilde izleyecek kapsama ulaşmıyor. Renkli gölge performansı için etiketlenmiş gerçek örnek yok.

Düzenek için [boş kap](mac-kuru.json) veya [kısmi başlangıç](mac-kismi.json) kullanılmalı. Bu yollarda beş dosyadan gelen 1.695 kararın izleri önceki kart CPU sonuçlarıyla eşleşti. Beş dosya dört fiziksel çekimden geliyor. Kayıtlar geliştirmede kullanıldı. Ham kayıtlar pakete dahil edilmedi.

## Yazılım kontrolleri

Mac üzerinde 101 testten 99’u geçti. V3’ten kalan iki beklenen başarısızlık (T1 ve T5) dalgalı ve kesintili yükselişte ön uyarı zamanlamasıyla ilgilidir. Beş yeni [renk testi](../../tests/test_renk.py) Mac ve O1-03 CPU üzerinde geçti. Renk karşılaştırmasında V5.2 ve V5.3 aynı ağ ağırlıklarını kullanır.

## Tekrar çalıştırma

Takım dizininde uygun kart ortamı açıkken aşağıdaki komutlar sonuçların tutarlılığını kontrol eder ve sentetik karşılaştırmaları tekrarlar.

```bash
python3 -B training/rapor_dogrula.py
python3 -B -m unittest discover -s tests -p 'test_renk.py'
python3 -B training/renk_kiyas.py /tmp/renk-cpu.json
python3 -B training/renk_kiyas.py /tmp/renk-ti.json --motor tidl8
```
