# test-seti/

Nesne tespiti biçiminde 500 görüntü: `siniflar.txt` (0 = duman, 1 = ates), `goruntuler/*.jpg`, `etiketler/*.txt` (YOLO biçimi, normalize koordinatlar; yangın içermeyen görüntünün etiket dosyası boş).

| | Sayı |
|---|---|
| Görüntü | 500 |
| Yangın/duman içermeyen | 246 |
| Duman veya ateş içeren | 254 |
| Duman kutusu / ateş kutusu | 256 / 275 |

## Kaynak ve eğitimden ayrılık

- Görüntüler **D-Fire** veri setinin ayrı **test** bölümünden (4.306 görüntü) alındı. Model yalnızca D-Fire **train** bölümüyle eğitildi ve doğrulandı; test bölümü eğitimin hiçbir aşamasında kullanılmadı.
- Seçim `training/hazirla_test_seti.py` ile sabit tohumla (seed 0) rastgele yapıldı; aynı komutla aynı küme yeniden üretilebilir (bkz. `training/README.md`).
- Dosya adları şablon kuralına göre küçük harfe çevrildi; geçersiz kutular (görüntü dışında ya da çok küçük) temizlendi.

## Kişisel veri (şartname md. 8)

Seçilen 500 görüntü küçük resim ızgaralarıyla (`training/kontak_sayfasi.py`) tek tek gözden geçirildi. Yakın planda insan (itfaiyeci, yaya, sürücü) ya da plakası okunabilecek kadar yakın araç görülen 25 görüntü ihtiyaten çıkarıldı ve yerlerine aynı rastgele sıradaki sonraki görüntüler alındı. Liste ve gerekçe: `training/test_seti_haric.txt`.

## Lisans

D-Fire görüntüleri kamu malıdır, derleme CC0 1.0 ile paylaşılmaktadır (github.com/gaiasd/DFireDataset).
