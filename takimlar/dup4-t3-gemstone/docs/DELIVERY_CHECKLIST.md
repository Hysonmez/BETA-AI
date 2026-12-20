# Teslim paketi

19 Aralık 2026 güncellemesi: insan doğrulaması biten 13 kare geliştirme ölçümüdür. Sentetik oldukları, hata pozitifi içermedikleri ve daha önce geliştirmede kullanıldıkları için resmî bağımsız Micro F1 yerine geçmez. k03 T01 ve T02 etiket çelişkisi yeniden insan incelemesindedir. Fiziksel çekim listesi `docs/FIZIKSEL_CEKIM_SENARYOLARI.md` içindedir. Kart `sonuc.json` değeri ve O1 FPS/P95/RAM 20 Aralık jüri koşusunda ölçüldü. Kalan teslim işi fiziksel sıralı oturum, kamera düzeneği ve demo videosudur.

Bu liste izlenen `main` teslim ağacına bakar. Eski kare/daire denemesi teslim kanıtı değildir. V19 jüri kutu değerlendirmesi 20 Aralık 2026'da O1 üzerinde ARM CPU ile çalıştı (`docs/O1_CPU_KAYITLARI.md`). Kamera ile fiziksel montaj sonucu yoktur.

## Zorunlu teslim dosyaları ve klasörleri

| Konu | Mevcut durum | Eksik gereklilik | Doğrulama |
| --- | --- | --- | --- |
| `README.md` | Türkçe ve şablon başlıkları duruyor. Kaptan ve üye GitHub adları yazıldı | Demo videosu bağlantısı | Başlıklar `sablon/README.md` ile karşılaştırılır |
| `LICENSE` | MIT gövdesi duruyor | Yok. Türev ağırlıklar AGPL-3.0 kapsamındadır ve `licenses/AGPL-3.0.txt` ile birlikte durur | `docs/LICENSE_AND_DEPENDENCIES.md` |
| `src/` | Uygulama, kenar, kurtarma, değerlendirme ve görüntü uyarlaması var | Karar motoru bağlanmadı | `py -3 tests/test_app.py` |
| `requirements.txt`, `apt.txt` | `requirements.txt` NumPy, OpenCV headless, jsonschema ve ONNX Runtime satırlarını sabit sürümle taşır; `apt.txt` boş | Yok | `olcum/kontrol.py` bağımlılık kuralı |
| `docs/` | Mimari, algoritma, O1, lisans ve test planı var | Düzenek fotoğrafı yok | Dosya listesi |
| `degerlendir.sh` | V19 kutu F1 için `src/degerlendir.py` çağırır. O1 jüri koşusu `basarili` | Yok | `olcum/calistir.py` |
| `model/` | `model/v19_best.onnx` ve `model/v19_best.pt` izlenir | Yok | `kontrol.py` model kuralı |
| `test-seti/` | V19 test bölümünün 301 görüntüsü ve etiketleri | Karar noktası Micro F1 için eğitimde kullanılmamış sıralı oturum | `manifest.json` ve `expected.json` yalnız puanlama içindir |
| `training/` | V19 eğitim ve ölçüm betikleri `training/v19/` içindedir. Görüntüler depoda yoktur | Yok | `training/v19/OKU.md` |

## O1 kartına aktarılacak dosyalar

| Konu | Mevcut durum | Eksik gereklilik | Doğrulama |
| --- | --- | --- | --- |
| Takım ağacı | `src/`, `configs/`, `edge/o1_probe.py`, O1 belgeleri ve kenar testleri kopyalanabilir | Kamera ile kart oturumu yok | `docs/O1_TEST.md` |
| Kurulum | `requirements.txt` sabit sürümlü; aarch64 üzerinde NumPy ve `onnxruntime` satırları atlanır | TI ortamına pip `onnxruntime` kurulmaz | Kartta `source /opt/t3-edgeai-env` |
| Ağırlık | `model/v19_best.onnx` depoda | Yok. 1×3×320×320 ONNX, beş sınıf sırası | `src/edge/inference.py` dosya yokken `model_yok` verir |

## Model ve bağımsız test seti

| Konu | Mevcut durum | Eksik gereklilik | Doğrulama |
| --- | --- | --- | --- |
| Model | V19 ONNX ve `.pt` `model/` altında | Yok | SHA256 değerleri `model/README.md` içindedir |
| Test seti | V19 kutu test seti var. Karar noktası için bağımsız sıralı oturum yok | `frames/`, `expected.json`, `manifest.json`. Eğitim görüntüsü bu kümeye girmez | `src/evaluation/` resmi kapısı `bagimsiz_test_yok` ile durur |
| Metrik | Jüri `sonuc.json` kutu F1 yazar. Ürün hedefi karar noktası Micro F1'dir | Karar noktası Micro F1 ölçülmedi | Payda sıfırsa gövde yazılmaz |

## `degerlendir.sh` geçiş koşulları

Betik ancak şu kapılar birlikte hazırsa jüri adına bağlanır:

- İzlenen `degerlendir.sh` V1.3 çalıştırıcısını çağırır. Eski deneme betiği bağlanmaz.
- Bağımsız manifest eğitim görüntüsü içermez.
- V1.3 ONNX girdi boyutu 1×3×320×320 olur.
- Karar motoru `karar_motoru_yok` üretmez.
- Üretim reçetesi doğrulanır.
- A–D aynı karar noktalarında hesaplanır. `sonuc.json` gövdesi D deneyinin Micro F1 değeridir.
- Betik çıkış 0 yalnız geçerli `sonuc.json` yazılırsa kullanılır.

Bugün `degerlendir_v13.sh` hazırlıktır ve bu koşullar yokken resmi sonuç bırakmaz.

## Eski denemenin arşivlenmesi

| Konu | Mevcut durum | Eksik gereklilik | Doğrulama |
| --- | --- | --- | --- |
| Eski dosyalar | Çalışma ağacında izlenmeyen kare/daire denemesi duruyor | V1.3 modeli ve bağımsız set yokken arşiv uygulanmaz | `docs/ARSIV_PLANI.md` |
| Kanıt | Eski deneme uygunluk kanıtı değildir | Arşiv, jüri yollarını boşaltmadan önce yedekler | Arşivden sonra `degerlendir.sh` hâlâ V1.3 hattını çağırır |

## Lisans ve bağımlılık

| Konu | Mevcut durum | Eksik gereklilik | Doğrulama |
| --- | --- | --- | --- |
| Takım lisansı | MIT gövdesi duruyor | Ağırlık lisansı MIT metne girmez | `LICENSE` ile `sablon/LICENSE` gövdesi |
| Üçüncü taraf | NumPy, OpenCV, ONNX Runtime ve Ultralytics adları yazıldı | Türev ağırlıklar AGPL-3.0 metniyle birlikte dağıtılır. Uyumluluk iddiası yoktur | `docs/LICENSE_AND_DEPENDENCIES.md` |
| O1 | Pip ONNX Runtime TI derlemesini bozabilir | `requirements-vision.txt` karta kurulmaz | Kart sağlayıcı listesi hızlandırma kanıtı değildir |

## Nihai GitHub paylaşımı ve başvuru

| Konu | Mevcut durum | Eksik gereklilik | Doğrulama |
| --- | --- | --- | --- |
| Dal | Teslim dalı fork'un `main` dalıdır | Yok | Uzak dal ucu |
| Başvuru | Form ve video teslim edilmedi | Fork bağlantısı ve 30–90 saniyelik video | Referans README madde 5. Tarih 20 Aralık 2026 23.59 olarak yazılır. Şartname çelişirse şartname geçerlidir |
| Demo | Çekilmedi | `docs/DEMO_SCENARIO.md` akışı kartta uygulanır | Video bağlantısı README demo başlığına yazılır |
