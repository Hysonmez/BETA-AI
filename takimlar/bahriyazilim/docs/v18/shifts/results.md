# Ani hareket değişimleri · Ölçülen sonuçlar

**28 yapay geçiş.** İki başlangıç bölümünde 60 ve sonraki bölümlerde 900 istek var. Aynı istekler üç yöntemle tekrarlandı. Sonuçlar önceden incelenmiş gerçek kayıtlardan oluşturulan iki yapay sıraya aittir. [Deney tasarımı](README.md) · [Tüm satırlar](trace.csv)

Aynı hedefe ilişkin görüş ayrılığı denetimi bu eski görev sonuçları görüldükten sonra eklendi. Aşağıdaki sayılar bu denetimi içerir. [İlk sonuçlar](pre_veto.csv) korunmuştur.

## Hareket ile öneri kalitesi

| Kapsam | Yöntem | İstek | Hareket azalması | Ek bekleme, ms | Zamanında doğru | Hatalı | Geç | Başka model |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A geçişleri | V1.7 | 680 | %9,918 | 344,120 | 317 | 0 | 0 | 0 |
| A geçişleri | V1.8 sıfırlı | 680 | %11,124 | 350,885 | 318 | 0 | 0 | 163 |
| A geçişleri | V1.8 sürekli | 680 | %10,751 | 332,649 | 318 | 0 | 0 | 131 |
| B geçişleri | V1.7 | 220 | %21,872 | 388,864 | 120 | 0 | 0 | 0 |
| B geçişleri | V1.8 sıfırlı | 220 | %21,858 | 388,409 | 119 | 0 | 0 | 11 |
| B geçişleri | V1.8 sürekli | 220 | %21,872 | 388,864 | 120 | 0 | 0 | 0 |
| Tüm geçişler | V1.7 | 900 | %14,715 | 355,057 | 437 | 0 | 0 | 0 |
| Tüm geçişler | V1.8 sıfırlı | 900 | %15,432 | 360,057 | 437 | 0 | 0 | 174 |
| Tüm geçişler | V1.8 sürekli | 900 | %15,214 | 346,391 | 438 | 0 | 0 | 131 |
| Başlangıç dahil | V1.7 | 960 | %15,058 | 360,371 | 477 | 0 | 0 | 0 |
| Başlangıç dahil | V1.8 sıfırlı | 960 | %15,717 | 365,058 | 477 | 0 | 0 | 176 |
| Başlangıç dahil | V1.8 sürekli | 960 | %15,515 | 352,246 | 478 | 0 | 0 | 133 |

Hareket azalması, ilk fırsattaki RMS toplamına göre seçilen hedefteki RMS toplamının ne kadar düştüğünü gösterir. Bu hesaba çekimser seçimler de dahildir. Doğru öneri için hareket en çok 1,50 °/s ve ek bekleme en çok 900 ms olmalıdır. Hatalı ve geç sayıları yalnız olumlu önerilerdir. Son sütun V1.7 dışında bir model kullanılan istek sayısıdır.

## Geçişten sonra tepki

Her hücrede iki değer var. İlk değer hareket azalması, ikincisi V1.7 dışında bir model kullanılan istek sayısıdır. Aynı sıranın aynı yöndeki geçişlerini birlikte saydık. İlk 10 istekte sıfırlı yönlendiricinin geçmişi değişim için yetersiz kalabilir.

| Sıra | Yeni koşul | Bölümdeki istek | Toplam | V1.7 | V1.8 sıfırlı | V1.8 sürekli |
|---|---|---|---:|---:|---:|---:|
| A | Hareketli | 1-5 | 45 | %8,191 / 0 | %8,191 / 0 | %9,542 / 6 |
| A | Hareketli | 6-10 | 45 | %6,972 / 0 | %6,972 / 0 | %14,030 / 10 |
| A | Hareketli | 11-20 | 90 | %11,152 / 0 | %13,170 / 43 | %11,701 / 27 |
| A | Hareketli | 21-40 | 180 | %10,476 / 0 | %12,250 / 120 | %10,247 / 77 |
| A | Sakin | 1-5 | 40 | %6,369 / 0 | %6,369 / 0 | %6,369 / 1 |
| A | Sakin | 6-10 | 40 | %11,779 / 0 | %11,779 / 0 | %12,204 / 5 |
| A | Sakin | 11-20 | 80 | %13,112 / 0 | %13,112 / 0 | %12,305 / 5 |
| A | Sakin | 21-40 | 160 | %8,268 / 0 | %8,268 / 0 | %8,268 / 0 |
| B | Hareketli | 1-5 | 25 | %26,598 / 0 | %26,598 / 0 | %26,598 / 0 |
| B | Hareketli | 6-10 | 25 | %7,221 / 0 | %7,221 / 0 | %7,221 / 0 |
| B | Hareketli | 11-20 | 50 | %27,029 / 0 | %27,029 / 4 | %27,029 / 0 |
| B | Sakin | 1-5 | 30 | %14,924 / 0 | %14,924 / 0 | %14,924 / 0 |
| B | Sakin | 6-10 | 30 | %13,362 / 0 | %13,362 / 0 | %13,362 / 0 |
| B | Sakin | 11-20 | 60 | %11,936 / 0 | %11,580 / 7 | %11,936 / 0 |

## Aynı hedefe ilişkin görüş ayrılığı

V1.7 ve seçilen alternatif aynı adımda aynı hedefi seçtiğinde, V1.7 çekimserse alternatifin olumlu önerisi de durdurulur. Karar süresi uzamaz. Daha sonraki bir seçim dikkate alınmaz.

| Sıra / bölüm / konum | Kaynak ve istek | Yöntem | Model | Adım | Gerçek °/s | Durdurulan öneri |
|---|---|---|---|---:|---:|---|
| A / 1 / 16 | zenodo18390431 / 769 | V1.8 sıfırlı | v14cap8 | 0 | 0,863 | Doğru |
| A / 1 / 18 | zenodo18390431 / 869 | V1.8 sıfırlı | v14cap8 | 0 | 1,221 | Doğru |
| A / 1 / 28 | zenodo18390431 / 1369 | V1.8 sıfırlı | v14cap8 | 8 | 1,739 | Hatalı veya geç |
| A / 1 / 28 | zenodo18390431 / 1369 | V1.8 sürekli | v14cap8 | 8 | 1,739 | Hatalı veya geç |

## Sınırı aşan olumlu öneriler

0 farklı istekte toplam 0 sınır aşımı var. Aynı istek iki yöntemle sınırı aşmışsa aşağıda ayrı satırlarda görünür. Adım sıfır, izin verilen ilk hedeftir.


Bu sınama tek başına teknenin gerçek hareket rejiminin ne zaman değiştiğini belirleyebildiğimizi veya farklı bir teknede hata olasılığını azalttığımızı göstermez.
