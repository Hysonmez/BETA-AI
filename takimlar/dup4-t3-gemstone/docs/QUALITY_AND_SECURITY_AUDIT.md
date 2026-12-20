# Kod kalitesi ve güvenlik denetimi

Denetim `feature/full-integration` ucundaki izlenen `src/` ve `edge/` koduna bakar. Dört bulgu yol bağlama, hata türü ve temsilî kayıt işaretinde giderildi. Çalışma ağacındaki izlenmeyen dosyalar ve `olcum/kontrol.py` değişikliği ürün kodu olarak alınmadı. 20 Aralık 2026'da Yüksek tablosundaki jüri yolu satırları `main` teslim ağacına göre güncellendi.

## Kritik

Kritik bulgu yoktur. İzlenen kod erişim anahtarı, kişisel e-posta veya `expected.json` sızıntısı taşımaz.

## Yüksek

| Konu | Kanıt | Sonuç |
| --- | --- | --- |
| Eski denemenin jüri betiği sanılması | 20 Aralık itibarıyla izlenen `degerlendir.sh` V19 kutu F1 için `src/degerlendir.py` çağırır. Eski deneme ve V1.3 karar çalıştırıcısı (`degerlendir_v13.sh`) jüri girişi değildir | Jüri sonucu kutu F1'dir, karar noktası Micro F1 değildir |
| Yerel sürenin kart sonucu sanılması | `src/vision/runtime.py` süre basarsa `yerel_ozet` kayda `o1_olcumu: false` ve `olcum_yeri: yerel` ekler | Sayılar durur. O1 sonucu değildir. Kenar kapısı oturum açmaz ve FPS yazmaz |
| Resmî skorun erken okunması | `model/v19_best.onnx` ve V19 kutu `test-seti/` izlenir. Karar noktası için bağımsız sıralı oturum yoktur | `src/evaluation` karar çalıştırıcısı bu halde `sonuc.json` bırakmaz. Jüri `sonuc.json` kutu F1'dir. Eski veya sentetik sayı skor değildir |

## Orta

| Konu | Kanıt | Sonuç |
| --- | --- | --- |
| Geniş istisna | `src/edge/inference.py` oturum meta okumasını `ImportError` ve bilinen ONNX Runtime hata türleriyle sınırlar | Eksik paket `onnxruntime_yok`, bozuk dosya `model_acilmadi` olur. Çıkarım başlamaz |
| Göreli model yolu | `edge.init.guvenli_yol` göreli yolu takım köküne bağlar. Kök dışına çıkan göreli yol `model_erisilemedi` verir | Çalışma dizini yolu değiştirmez. Mutlak geçici dosya kenar testinde durur. Depoda bu ONNX yoktur |
| Eksik görüntü paketleri | `requirements.txt` boştur. OpenCV ve ONNX Runtime yalnız `requirements-vision.txt` içindedir | Jüri kurulumu bu paketleri kurmaz. Görüntü modülü içe aktarılmazsa kapı durur. O1 üzerine pip ONNX Runtime kurulmaz |
| Temsilî kaydın üretim sanılması | Temsilî kayıt `kayit_turu.json` içine `temsil: true` ve `uretim: false` yazar. Ekran bu işareti üretim saymaz | Kaynak `camera` olsa da temsilî oturum üretim kaydı değildir. Üretim modu eksik kapıda mesaj uydurmaz |

## Düşük

| Konu | Kanıt | Sonuç |
| --- | --- | --- |
| Sözleşme paketi | `jsonschema` jüri dosyasında yoktur | Yerel testler onu ayrıca ister. Kart kurulumu onu kurmaz |
| Ekran günlüğü | `src/ui_server.py` istek günlüğünü yazmaz | Sunucu yalnız `127.0.0.1` dinler. Başka adres 403 alır. `expected.json` yolu 404 olur |

## Tutarlı kalan kontroller

- Dört mesaj `src/core/contracts.py` üzerinden şemaya gider.
- `src/core/storage.py` `expected.json` yazmaz.
- Değerlendirme cevabı yalnız `src/evaluation/runner.py` içinde okunur. Karar paketine `error_codes` veya `expected` girerse `gercek_cevap_sizintisi` durdurur.
- Üretim hattı model, kamera veya karar motoru yokken durur.
- `edge/o1_probe.py` `tidl_dogrulandi` değerini false bırakır ve metrik yazmaz.
- İzlenen kaynakta erişim anahtarı veya e-posta bulunmadı.
- Uygulama kodu çalışırken model indirmez.
