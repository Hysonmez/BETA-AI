# Fiziksel çekim senaryoları

Bu liste kamera çekimi içindir. Görüntü çekilmeden etiket ve `expected.json` yazılmaz. Sentetik oturum bu listenin yerine geçmez. `physical_data_collected` çekim bitmeden false kalır.

Ortak kayıt: `kayitlar/fiziksel/<oturum>/frames/`, olay kaydı, insan etiketi. Model tahmini etiket değildir.

| Senaryo | Çekim | Beklenen insan kanıtı |
| --- | --- | --- |
| Doğru montaj | Beş parça sırayla takılır. Her parça en az iki kare görünür. Kapak en sonda kapanır. | Parçalar var, hata kodu yok |
| Eksik pul | Rulman sonrası pul takılmaz. Segman ve kapak bu karelerde yok veya pul yuvası görünür kalır. | Pul yok, iki tutarlı kare, E01 |
| Eksik segman | Pul takılı, segman yok, kapak açık. | Segman yok, iki tutarlı kare, E01 |
| Yanlış parça | Yuvaya ait olmayan parça konur. Bu düzenekte ayrı yanlış parça yoksa çekim yapılmaz. | Yanlış parçanın görünür kaydı, uydurma sınıf yok |
| Yanlış konum | Pul yuvada değil, mil üzerinde kaymış durur. | Konum farkı görünür, E02 ancak mm ölçümü varsa |
| Yanlış sıra | Segman, pul yokken takılır. | Sonraki parça görünür, öncül görünür biçimde yok, E03 |
| Kanıtsız kapatma | Pul veya segman eksikken kapak kapatılır ve CLOSE olayı kaydedilir. | CLOSE olayı, eksik önkoşul, E04 |
| Başarılı düzeltme | Eksik parça takılır, ardından iki yeniden kontrol karesi alınır. | Düzeltme sonrası parçanın görünür varlığı |
| Başarısız düzeltme | Düzeltme denenir, parça hâlâ yoktur, iki yeniden kontrol karesi alınır. | Eksiklik sürer |

Her senaryo ayrı oturumdur. Aynı oturumun kareleri eğitim ve teste bölünmez. E02 için kumpas ölçümü ve mm/px kalibrasyonu forma yazılmadan tolerans beklenmez.
