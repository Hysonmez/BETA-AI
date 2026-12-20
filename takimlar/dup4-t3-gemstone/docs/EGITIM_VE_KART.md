# Eğitim ortamı ve kart çıkarımı

Tarih: 19 Aralık 2026.

Şartname model eğitimini ve ince ayarı kişisel bilgisayar, GPU veya bulut ortamında serbest bırakır. Çıkarım ise yalnız T3 Gemstone O1 üzerinde yapılır. Bu iki ölçüm ayrı tutulur. Eğitim süresi, eğitim GPU’su ve geliştirme bilgisayarındaki CPU süresi kart FPS, TIDL veya O1 başarısı değildir.

Kaynaklar: [Görev Tanımı](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/task), [Genel Bakış](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/overview), `sablon/README.md` Model başlığı, `sablon/training/README.md`.

## İki ayrı değerlendirme

| Konu | İzin verilen yer | Bu teslimdeki durum |
| --- | --- | --- |
| Eğitim ve ince ayar | Kişisel bilgisayar, GPU, bulut | Koşu kayıtları aşağıdadır. Bu denetimde yeni eğitim başlatılmadı |
| Kart çıkarımı | Yalnız T3-GEM-O1, kurulumdan sonra internetsiz | 20 Aralık jüri koşusu `o1-02` kartında ARM CPU üzerinde `basarili` verdi: kutu F1 0,99884, FPS 2,27, gecikme p95 759,9 ms. Kayıt `docs/O1_CPU_KAYITLARI.md` içindedir |
| Hızlandırıcı | Karttaki TIDL. Harici hızlandırıcı, uzak sunucu ve bulut çıkarımı yasaktır | TIDL derlemesi yok. `TIDLExecutionProvider` bu makinede listelenmedi |
| Yerel çıkarım | Geliştirme kontrolü | CPU ve ONNX Runtime. Sağlayıcılar AzureExecutionProvider ve CPUExecutionProvider |

Jüri modeli `model/v19_best.onnx` dosyasıdır. Aktif geliştirme modeli V21’dir. İkisi birbirinin yerine geçmez. Ayrıntı `README.md` Model başlığındadır.

## Bu denetimde ölçülen geliştirme makinesi

Bu makine çıkarım ve belge kontrolü içindir. Geçmiş eğitim koşularının CPU modeli koşu kaydında yazmadığı için her koşuya bu makine adı yazılmaz.

| Madde | Ölçülen değer |
| --- | --- |
| İşletim sistemi | Windows 11 Pro, 10.0.26300, 64 bit |
| CPU | 13th Gen Intel Core i9-13900HX, 24 çekirdek, 32 mantıksal işlemci |
| RAM | 34049220608 bayt |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227 MiB, sürücü 572.90 |
| Tümleşik görüntü | Intel UHD Graphics |
| Denetim Python | 3.14.6 |
| Denetim PyTorch | 2.13.0+cpu. `cuda` kapalı |
| Denetim ONNX Runtime | 1.32.0. Sağlayıcılar AzureExecutionProvider, CPUExecutionProvider |
| TIDL | `tidl_listelendi` false, `tidl_aktif` false, neden `tidl_kullanici_alani_yok` |

Bugünkü PyTorch CPU derlemesi, V22 hedef koşusunun kayıtlı CUDA ortamının yerine geçmez. O koşu ayrı venv kullanmıştır.

## Kayıtlı eğitim koşuları

Süre, Ultralytics `results.csv` son satırındaki birikimli saniyedir. Doğrulama mAP bu tabloda kutu F1 veya karar Micro F1 değildir.

| Koşu | Rol | Ortam kaydı | Donanım kaydı | Ana parametreler | Süre | Çıktı |
| --- | --- | --- | --- | --- | --- | --- |
| V19 | Jüri modeli | `training/v19/egit.py` `device='cpu'`. Yeniden eğitim tarifi torch 2.7.1+cpu | CPU modeli koşu dosyasında yok | 2 epoch, imgsz 320, batch 16, freeze 15, AdamW, lr0 0.000055, seed 719, amp kapalı | 190,573 s | `model/v19_best.onnx` ilk turun çıktısıdır. İkinci tur `v19.pt` üretir |
| V20 CPU | Pul demonstrasyonu | `gelistirme/v20/v20_cpu/v20/args.yaml` `device: cpu` | CPU modeli kayıtta yok | Başlangıç `v19_best.pt`. 30 epoch, batch 16, imgsz 320, freeze 10, patience 10, AdamW, lr0 0.0005, seed 42, workers 0 | 2666,87 s | `v20_best.onnx` SHA256 `9027b27b68c531c20fd871dc2c35c9cae3e50bd9b227b87354a3f3fee33939af` |
| V20 Colab ağırlığı | Ürüne alınmadı | Defter GPU ve T4 ister. Bu depo kopyasında hücre çıktısı yok | GPU adı sonuç dosyasında yok | Defter planı: 20 epoch, imgsz 320, batch 16, freeze 15, lr0 5.5e-5 | Koşu süresi kayıtta yok | `v20_colab_best.pt` SHA256 `8a283a985aca8c6c2dc59e6ee369a32e15f7525396d39764e451cb195ce854e4`. `colab_kullanilmadi` true |
| V21 CPU | Aktif geliştirme modeli | `gelistirme/v21/kosu/v21/args.yaml` `device: cpu`, `resume` açık | CPU modeli kayıtta yok | 30 epoch, batch 16, imgsz 320, freeze 5, patience 8, AdamW, lr0 0.0003, seed 42, workers 0, amp kapalı | 6422,54 s | `v21_best.onnx` SHA256 `9153252f988aff397ee9b1b6d08577b6678e0f353d5b2778858f14fab0c32fbd` |
| V21 Colab | Ürün modeli değil | `gelistirme/v21/colab-sonuc/` ve 50 epoch `results.csv` | GPU adı sonuç dosyasında yok | Defter planı: eğitim imgsz 640, 50 epoch, freeze 0, patience 12, seed 21. ONNX dışa aktarım 320 | 574,385 s | ONNX SHA256 `039a9b1a72279ea096fd36ca1245bdf11165d716cc5458ce7245f163bbd66f8d`. V21 ürün özetinden farklıdır |
| V22 | Aday, ürün değil | `gelistirme/v22/kosu/v22/args.yaml` `device: cpu` | CPU modeli kayıtta yok | Başlangıç V21 `best.pt`. 10 epoch, batch 16, imgsz 320, freeze 5, patience 10, AdamW, lr0 0.0003, seed 22 | 356,394 s | ONNX SHA256 `e5421661f9c0cf63516c0c147133425cf9be92bab3691ecb113d0154ef52ff90` |
| V22 hedef | Aday, ürün değil | `gelistirme/v22-hedef/kosu/egitim.json` `cihaz: cuda` | NVIDIA GeForce RTX 5070 Ti Laptop GPU. torch 2.11.0+cu128. venv `v20-pilot` | 20 epoch, batch 16, imgsz 320, freeze 5, patience 8, AdamW, lr0 0.0003, seed 22, amp açık, workers 2 | 90,8552 s | ONNX SHA256 `d01337da6d1de4963cc30f0af840fbb62ab8fd45bb59365666cab8e30dc496d1`. `o1_olcumu` false |
| V23 tam | Aday, ürün değil | `gelistirme/v23/kosu/tam/args.yaml` `device: cpu` | CPU modeli kayıtta yok | 20 epoch, batch 16, imgsz 320, freeze 10, patience 7, AdamW, lr0 0.0002, seed 23 | 26034,6 s | ONNX SHA256 `2244b8aff57d9ed5ea90bf43f7857efced2973515b4944114130be176cacc393` |

10 Aralık 2026 Colab ortam notunda görülen Tesla T4, o oturumun anlık kaydıdır. Tamamlanmış bir V20 veya V21 Colab koşusunun GPU adı olarak yazılmaz.

Eğitim yığını PyTorch ve Ultralytics’tir. Kart çalışma zamanı bu yığını kurmaz. Eğitim paketleri `requirements-egitim.txt` ve `training/v19/requirements.txt` içindedir. Jüri `requirements.txt` dosyasını kurar.

V19 eğitim verisi `training/v19/OKU.md` içindedir: 2.026 eğitim ve 172 doğrulama görüntüsü. Sonraki V20–V23 koşuları geliştirme klasöründeki sentetik montaj verisini kullanır. Sentetik eğitim karesi fiziksel montaj başarısı değildir. Bu denetimde incelenen harici setler eğitime alınmadı.

## Kart üzerindeki çıkarım ve hızlandırıcı

Kart bu makinede yoktur. Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0’dır. Kart AM67A tabanlıdır. Resmî özet dört Cortex-A53, 4 GB LPDDR4 ve kart hızlandırıcısıdır. Bu sayılar burada ölçülmedi.

Planlanan ayrım: YOLO çıkarımı TIDL üzerinde, geometri, karar, MCRA ve doğrulama ARM CPU üzerinde kalır. Ayrım kartta ölçülmedi. Hangi katmanın hızlandırıcıda, hangisinin CPU’da kaldığı derleme ve kart koşusu olmadan yazılmaz.

| Kart maddesi | Durum |
| --- | --- |
| O1 oturumu | 20 Aralık 2026, `o1-02`, `t3-gem-o1-edgeai` 11.0 |
| Kamera | bağlanmadı |
| TIDL derlemesi | yapılmadı |
| TIDL katman yerleşimi | ölçülmedi |
| Kart FPS, P95, RAM (V19, ARM CPU) | 2,27 FPS, 759,9 ms, 117,9 MiB |
| Kartta `degerlendir.sh` ve `sonuc.json` | `olcum/calistir.py` ile `basarili`, kutu F1 0,99884 |
| Yerel CPU süresi | O1 süresi değildir |

Yerel V19 kaydı, ayrı bir Ubuntu 22.04 kopyasında kutu F1 0,99884 verdi. Bu koşu O1 veya TIDL ölçümü değildir. V20 pul demonstrasyonunun 4,40 FPS ve 319,99 ms P95 değeri bu bilgisayarın CPU kaydıdır. V22 hedefin 90,9 saniyelik eğitim süresi çıkarım gecikmesi değildir.

Kartta beklenen ölçüm sırası `docs/O1_TEST.md` ve `O1_TEST_RAPORU.md` içindedir. Hızlandırıcı kullanılmadıkça TIDL `NOT_TESTED` kalır.

## Şartname sınırları

- Eğitim kişisel bilgisayar, GPU veya bulutta yapılabilir. Eğitilmiş model kartta barınır ve çıkarım kartta çalışır.
- Çıkarım sırasında harici hızlandırıcı, uzak sunucu, bulut veya başka bilgisayar kullanılmaz.
- Kurulumdan sonra uygulama internetsiz çalışır.
- Model repo dışında duracaksa kaynak HuggingFace veya Kaggle olur.
- Önceden eğitilmiş model Ultralytics YOLO11n’dir. Lisans AGPL-3.0’dır. Takım kodunun MIT metni bu ağırlığın lisansını değiştirmez.
- Kutu F1, segman F1 ve karar Micro F1 ayrı tutulur.
- Üretim reçetesi `UNVERIFIED` kalır. V19, V20 ve V21 ağırlıkları bu belgede değiştirilmedi.
- V25 eğitimi başlatılmadı.
