# Model karşılaştırması

Bu belge üç ayrı metriği ayırır. YOLO kutu F1, segman F1 ve karar Micro F1 aynı sayı değildir. Aksi yazılmadıkça satırlar O1 kart ölçümü değildir. Eğitim donanımı ve eğitim süresi bu karşılaştırmaya girmez. Ayrıntı `docs/EGITIM_VE_KART.md` içindedir.

## Metrik ayrımı

| Metrik | Ne ölçer | Bu teslimdeki durum |
| --- | --- | --- |
| YOLO kutu F1 | Kutu ile etiket örtüşmesi, IoU 0,50, güven 0,50 | V19 için 0,99884. Aynı değer 20 Aralık O1 jüri koşusunda ARM CPU üzerinde ölçüldü (`docs/O1_CPU_KAYITLARI.md`). V21 için bu teslimde yeni kutu F1 ölçülmedi |
| Segman F1 | Segmanın dolu görülmesi | Aşağıdaki sentetik tablolar |
| Karar Micro F1 | Karar noktasında E01–E04 | Resmî ölçüm yok. `expected.json` taşıyan bağımsız oturum yok |

## Ağırlıklar

| Sürüm | Dosya | SHA256 öneki | Rol |
| --- | --- | --- | --- |
| V19 | `model/v19_best.onnx` | `a83b130f5a8a6d92` | Jüri modeli. Eğitim kaydı CPU |
| V20 | `gelistirme/v20/v20_cpu/v20_best.onnx` | `9027b27b68c531c2` | Pul demonstrasyonu. Eğitim kaydı CPU |
| V21 | `gelistirme/v21/kosu/v21_best.onnx` | `9153252f988aff39` | Aktif geliştirme modeli. Eğitim kaydı CPU |
| V22 | `gelistirme/v22/kosu/v22_best.onnx` | `e5421661f9c0cf63` | Aday, ürün değil. Eğitim kaydı CPU |
| V22 hedef | `gelistirme/v22-hedef/kosu/v22_hedef_best.onnx` | `d01337da6d1de496` | Aday, ürün değil. Eğitim kaydı RTX 5070 Ti Laptop GPU |
| V23 | `gelistirme/v23/kosu/v23_best.onnx` | `2244b8aff57d9ed5` | Aday, ürün değil. Eğitim kaydı CPU |

V24 eğitimi başlatılmadı. Deneysel OpenCV yöntemi `gelistirme/v24` içindedir ve ürün görüntü modülüne alınmadı.

## Segman F1, sentetik

200 kare geliştirme karşılaştırması, önceki bağımsız sette yeniden puanlandı:

| Yöntem | Segman F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: |
| V21 kutu | 0,2177 | 16 | 7 | 108 |
| V21 + OpenCV | 0,5574 | 51 | 8 | 73 |

130 karelik uzun oturum, dolu segman tespiti:

| Yöntem | Segman F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: |
| V21 karar FULL | 0,0000 | 0 | 0 | 90 |
| V21 + OpenCV iki gözlem | 0,9091 | 75 | 0 | 15 |

0,9091 dolu parça tespitidir. Eksik parça kararı değildir. Aynı oturumlarda eksik karar F1 0,0000 kaldı: 40 eksik karenin 40'ı UNKNOWN.

## Karar Micro F1

Resmî karar Micro F1 ölçülmedi. Sentetik oturum resmî skora girmez.

## Kart çıkarımı

Bu karşılaştırmadaki sayılar geliştirme çıkarımıdır. Kart FPS, TIDL katman yerleşimi ve O1 gecikmesi ölçülmedi. Eğitim GPU’su hızlandırıcı başarısı değildir.
