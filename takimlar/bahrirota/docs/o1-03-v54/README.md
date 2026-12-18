# AQUA V5.4 · Renkli gölgeler ve bulanık su

T3 Gemstone O1-03 · 18 Aralık 2026 · [Önceki rapor](../o1-03-v53/README.md)

Aynı 128 yapay renkli gölgede V5.3 → V5.4 hatalı seviye sayısı **TIDL8 ile 14 → 0**, CPU ile **15 → 0**. V5.3’ün kaybettiği iki bulanık ve bir parlak su isabeti TIDL8’de aynı karelerde geri geldi. Hatalı seviye, tek karede üretilen sayısal değerdir. Alarm için zaman içindeki takip de gerekir.

## Karar nasıl değişti?

1. [Yeni denetim](../../src/sinir.py) eğik yüzeyi izleyen şeritlerde 33 satırlık bir alan inceler. Koyu bir bandın renk değişimine göre konumunu ölçer. Güvenilir bir ışık yansıması ya da kararmadan ayrılan bir yüzey çizgisi varsa eski filtrenin elediği adayı yeniden değerlendirir.
2. Gölgede parlaklık ve yerel kontrast birlikte azalabilir. Bu nedenle çizginin iki yanındaki yatay parlaklık değişimlerini karşılaştırır. Yalnızca şüpheli koyu bantlarda [iki farklı ışık geçişini](../../src/golge.py) görüntüye uydurur. İlkinde karanlık şerit ile yarı gölge aynı merkezdedir. İkincisinde yumuşak bir yüzey geçişi koyu şeritten bağımsız konumlanabilir. Yakın hatalarda renk kanallarındaki kontrast kaybı ek kanıt sağlar.
3. Karar yalnız o anki RGB alanına ve aynı ağın çıkışına dayanır. Yetersiz alan veya zayıf renk farkında V5.3 kararı korunur. V5.2’nin hiç bulamadığı su çizgilerini ekleyemez. Referanslı modlar ve ağ ağırlıkları korunur.

## Birebir karşılaştırma

Sütun sırası **V5.2 → V5.3 → V5.4**. Her motorda 1.664 yapay kare için ağ bir kez çalıştı. Aynı çıktı üç farklı çizgi seçimine verildi. İlk dört grubun görüntü özetleri ve eski karar sayıları V5.3 arşiviyle doğrulandı. Görünür su için tolerans ±0,5 cm. Okunamayan kareler de paydaya dahil.

| Grup | Kare | Ölçüt | CPU | TIDL8 |
|---|---:|---|---|---|
| 1 · ince_iz | 64 | Hatalı okuma | 2 → 2 → 2 | 2 → 2 → 2 |
| 1 · golge_kenari | 64 | Hatalı okuma | 2 → 0 → 0 | 2 → 0 → 0 |
| 1 · renkli_golge | 64 | Hatalı okuma | 20 → 11 → 0 | 20 → 11 → 0 |
| 1 · parlama | 64 | İsabet | 61 → 61 → 61 | 61 → 61 → 61 |
| 1 · parlama_ve_iz | 64 | İsabet | 58 → 58 → 58 | 57 → 57 → 57 |
| 1 · dusuk_kontrast | 64 | İsabet | 57 → 57 → 57 | 57 → 57 → 57 |
| 2 · golge | 64 | Hatalı okuma | 12 → 3 → 3 | 10 → 3 → 3 |
| 2 · yansima | 64 | İsabet | 60 → 60 → 60 | 60 → 60 → 60 |
| 2 · normal | 64 | İsabet | 64 → 64 → 64 | 64 → 64 → 64 |
| 2 · renkli_golge | 64 | Hatalı okuma | 32 → 4 → 0 | 29 → 3 → 0 |
| 3 · sicak_golge | 64 | Hatalı okuma | 63 → 10 → 8 | 63 → 10 → 8 |
| 3 · soguk_golge | 64 | Hatalı okuma | 64 → 12 → 12 | 64 → 12 → 11 |
| 3 · bulanik_su | 64 | İsabet | 48 → 46 → 48 | 47 → 45 → 47 |
| 3 · parlak_su | 64 | İsabet | 64 → 63 → 64 | 64 → 63 → 64 |
| 4 · es_golge | 96 | Hatalı okuma | 40 → 13 → 13 | 37 → 12 → 12 |
| 4 · es_su | 96 | İsabet | 67 → 67 → 67 | 65 → 65 → 65 |
| 5 · golge | 96 | Hatalı okuma | 63 → 16 → 11 | 62 → 17 → 10 |
| 5 · bulanik | 96 | İsabet | 62 → 62 → 62 | 62 → 62 → 62 |
| 5 · parlak | 96 | İsabet | 84 → 84 → 84 | 81 → 81 → 81 |
| 6 · golge | 96 | Hatalı okuma | 60 → 25 → 19 | 60 → 23 → 20 |
| 6 · bulanik | 96 | İsabet | 61 → 61 → 60 | 59 → 59 → 59 |
| 6 · parlak | 96 | İsabet | 86 → 86 → 86 | 86 → 86 → 86 |

İlk dört grup eski testlerdir. Beşinci grupta ışık, gürültü, ton eğrisi, eğim ve bulanıklık değişti. İlk taslak burada dokuz bulanık su isabeti kaybetti. Bu grubu da geliştirmede kullandık. Son ayarlardan sonra aynı dağılımdan yeni rastgele örneklenen altıncı grupta TIDL8’in 96 gölgedeki hata sayısı 23 → 20, 96 bulanık sudaki isabeti 59 → 59, 96 parlak sudaki isabeti 86 → 86 oldu. Bu yeni grup da yapay. Sert gölge ile bulanık su hâlâ karışabiliyor.

### TIDL8’de değişen kareler

Grup içindeki ilk kare 1 olarak numaralandırıldı.

- İlk renkli gölge grubunda elenen hatalı okumalar — 9, 10, 13, 24, 33, 37, 42, 48, 53, 57, 59
- İkinci grupta elenen hatalı okumalar — 4, 21, 43
- Yeniden doğru okunan bulanık su kareleri — 21, 43
- Yeniden doğru okunan parlak su kareleri — 1

[Kare kararları · TIDL8](sinir-tidl8.json) · [CPU](sinir-cpu.json) · [Betik](../../training/sinir_kiyas.py). Her üçlü sırasıyla V5.2, V5.3 ve V5.4 kararlarını içerir. 0 ölçüm yok, 1 isabet, 2 kuru karede okuma, 3 tolerans dışı seviye anlamına gelir.

## Süre ve doğrulama

[Resmî betik](durum.json) yedi yapay diziyi işledi. [TIDL8](sonuc.json) ortalama 15,08 ms ve p95 17,52 ms, [CPU](cpu.json) ortalama 26,96 ms. 500 TIDL8 çağrısı donanım sayacıyla doğrulandı. İki motorda da 430 görünür karede 430 isabet, 60 kuru ve 10 kapalı karede sıfır hatalı okuma, iki geçişte iki erken uyarı ve sıfır yanlış alarm görüldü. Bu sonuçlar bilinen geliştirme dizilerine aittir.

Aşağıdaki süreler 1.664 ek karede V5.4 görüntü hazırlama, ağ ve çizgi seçim adımlarını kapsar. Eski kararlar ve izleme hariçtir. Karmaşık gölgelerde ek hesaplama gerekebilir.

| Motor | Altı gruptaki en yüksek p95 (ms) | En uzun kare (ms) | 200 ms üzeri kare |
|---|---:|---:|---:|
| CPU | 135,32 | 195,03 | 0 |
| TIDL8 | 123,99 | 137,68 | 0 |

[Aday dosyaları](aday.sha256) · [TIDL8 ortamı](ortam.json) · [CPU ortamı](cpu-ortam.json). Ölçüm sonrasında rapor ve sonuç doğrulayıcısı eklendi.

## Gerçek düzenek

Mac’te [standart mod](mac-standart.json) kuru A1 kaydında 273 karede 16 → 15 ham hata, takip sonrası 5 → 5 hatalı ölçüm verdi. İki sürümde de alarm yoktu. Dolumlarda okunan kare sayısı aynı kaldı ve çok düşüktü. A2’de 19/511, A3’te 0/456, B1’de 14/313 ve B2’de 9/198. Etiketlenmiş gerçek renkli gölge testi bulunmuyor.

Düzenekte [boş kap](mac-kuru.json) veya [benekli kısmi](mac-kismi.json) başlangıç kullanılmalı. Bu modlar için 1.695 karar önceki kart CPU izleriyle eşleşti. Beş dosya dört fiziksel çekimi temsil ediyor. Yeni filtre bu modlara uygulanmıyor.

Mac’teki 106 testten 104’ü geçti. Önceki sürümlerden T1 ve T5 zamanlama testleri beklenen başarısızlık olarak kaldı. Takım klasöründe tekrar çalıştırmak için uygun motor ortamını açın.

```bash
python3 -B training/rapor_dogrula.py
python3 -B -m unittest discover -s tests -p 'test_sinir.py'
python3 -B training/sinir_kiyas.py /tmp/cpu54.json
python3 -B training/sinir_kiyas.py /tmp/ti54.json --motor tidl8
```
