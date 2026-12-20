# Fiziksel test planı

Bu plan gerçek kamera kaydı içindir. Görüntü çekilmeden beklenen etiket doldurulmaz. Üretim reçetesi bu planla doğrulanmış sayılmaz.

Kayıt komutları yerel arayüzdendir: kamerayı aç, oturumu başlat, videoyu kaydet, oturumu bitir. Dosyalar `kayitlar/fiziksel/<oturum>/` altına yazılır. `physical_data_collected` otomatik açılmaz.

## Ortak kanıt

Her senaryo için:

- `frames/` altında sıralı kareler
- `olaylar/` altında operatör olayı
- `etiket/` altında insandan bağımsız etiket
- `expected.sablon.json` insan tarafından doldurulmuş hata kodları
- `gerceklesen.json` karar motorunun yazdığı kodlar
- Varsa `oturum.avi`

İnsan etiketi model çıktısından kopyalanmaz. `expected.json` ancak etiket onaylandıktan sonra ayrıca yazılır.

## Senaryolar

| Senaryo | Nasıl kaydedilir | Gerekli kanıt |
|---|---|---|
| Doğru montaj | Mil, rulman, pul, segman ve kapak sırayla takılır. Her parça en az iki karede görünür. | Beş parçanın görünür kutusu, boş hata etiketi, kapanış karesi |
| Eksik pul | Pul takılmadan sonraki parçalar görünür kabul edilmez. | Pulun görünür bölgede iki kez kutusu olmaması, insan E01 etiketi |
| Eksik segman | Segman takılmaz, kapak açık kalır. | Segmanın görünür yokluğu, insan E01 etiketi |
| Yanlış montaj sırası | Rulman yokken sonraki parça takılır. | Öncülün yokluğu ve sonraki parçanın görünürlüğü, insan E03 etiketi |
| Tolerans dışı rulman | Rulman oturur, kumpas boşluğu ölçülür. | Ölçülen milimetre, alet kaydı, kalibrasyon kanıtı. Tolerans forma yazılmadan E02 beklenmez |
| Erken kapatma | Önkoşul parçalar tam değilken kapak kapatılır ve CLOSE olayı verilir. | CLOSE olayı, eksik öncül, insan E04 etiketi |
| Düzeltme sonrası yeniden kontrol | Hata giderilir, ardından Yeniden kontrol iki kez basılır. | Hata karesi, düzeltme kareleri, iki yeniden kontrol karesi, eski ve yeni karar |

## Ayrım

Sentetik oturum, tek görüntü YOLO ölçümü ve O1 kart ölçümü bu kayıtlara karışmaz. Bu fiziksel oturum hattı kartta henüz çalıştırılmamıştır. O1 üzerinde yalnız V19 jüri kutu değerlendirmesi çalıştı (`docs/O1_CPU_KAYITLARI.md`).
