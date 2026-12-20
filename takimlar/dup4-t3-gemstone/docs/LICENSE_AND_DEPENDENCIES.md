# Lisans ve bağımlılık denetimi

Bu not `main` teslim ağacındaki dosyaları okur. Yeni paket kurulmadı. Tekerleklerin içindeki lisans dosyaları yeniden okunmadı. Uyumluluk iddiası yoktur.

## Takım yazılımı

`LICENSE` MIT License metnidir. Telif satırı `Copyright (c) 2026 DUP4 T3 GEMSTONE` şeklindedir. Bu metin, bu klasördeki takım yazılımını kapsar. Üçüncü taraf paketini veya model ağırlığını MIT yapmaz.

Depoda Ultralytics, OpenCV, NumPy veya ONNX Runtime kaynak ağacı yoktur. `src/vision/runtime.py`, `capture.py`, `calibrate.py` ve `events.py` takım pilotundan uyarlanmıştır. Başlıkları kaynak dalı ve paket lisans adlarını taşır. Bu dosyalar üçüncü taraf kütüphanenin kopyası değildir.

## Paket lisansları

| Parça | Lisans adı | Bu depoda |
| --- | --- | --- |
| Python | PSF License Agreement | Jüri ve kart yorumlayıcısı. Metin bu depoya konmadı |
| NumPy | BSD-3-Clause | `requirements.txt` içinde `numpy==2.2.6` |
| OpenCV | Apache-2.0 | `requirements.txt` içinde `opencv-python-headless==4.10.0.84`. Tekerlek içi ek bileşenler taranmadı |
| ONNX Runtime pip paketi | MIT | `requirements.txt` içinde `onnxruntime==1.19.2`, aarch64 üzerinde kurulmaz. Karttaki TI derlemesi bu paket değildir |
| jsonschema | MIT | `requirements.txt` içinde `jsonschema==4.23.0`. Karar ve doğrulama şema denetimi bunu kullanır |
| Ultralytics YOLO paketi ve yayınladığı başlangıç ağırlıkları | AGPL-3.0 | Paket ve başlangıç ağırlığı `yolo11n.pt` depoda yoktur. Türev ağırlıklar depodadır; Ağırlıklar başlığına bakın |

PyTorch, Colab not defterinde adıyla geçer. Bu denetim sabit bir PyTorch sürümünün lisans dosyasını okumadı.

## Ağırlıklar

Yazılım lisansı ile ağırlık lisansı ayrıdır. MIT `LICENSE`, bir ONNX veya `.pt` dosyasının lisansını değiştirmez. Ultralytics YOLO11n başlangıç ağırlığı kullanıldı. V19, V20 CPU ve V21 ONNX dosyaları bu ağırlıktan türemiştir ve AGPL-3.0 kapsamında kalır. `pilot.onnx` bu notun konusu değildir.

AGPL-3.0 güçlü copyleft lisansıdır. Takımın MIT metni onun yerine geçmez. Depodaki türev ağırlıklar `model/v19_best.onnx`, `model/v19_best.pt`, `gelistirme/v20/v20_cpu/v20_best.onnx` ve `gelistirme/v21/kosu/v21_best.onnx` dosyalarıdır. Bu dosyalar AGPL-3.0 metniyle (`licenses/AGPL-3.0.txt`) birlikte dağıtılır; V19 eğitim betikleri `training/v19/` içindedir.

## Kurulum dosyaları

`requirements.txt` sabit sürümlü çalışma zamanı paketlerini taşır. Jüri `pip install -r requirements.txt` çalıştırır. Eğitim paketleri `training/v19/requirements.txt` ve `requirements-egitim.txt` içindedir.

`apt.txt` boştur. Kurulacak sistem paketi yazılmaz.

`requirements-vision.txt` geliştirme aralıklarını ayrıca tutar. Jüri bu dosyayı kurmaz. O1 kurulumu da kurmaz.

## O1

Karttaki TI ONNX Runtime üzerine pip `onnxruntime` kurulursa TI derlemesinin yerini pip paketi alabilir. Bu, belgedeki bilinen bozma yoludur. `opencv-python` ve `numpy` aralıkları da TI imajına karşı denenmedi. Güvenli diye yazılmaz. `jsonschema` kart çıkarımı için gerekmez.

O1 testi, `source /opt/t3-edgeai-env` sonrası kartın kendi çalışma ortamını kullanır. `requirements-vision.txt` o ortamda kurulmaz.

## Ağ

Ağ isteyen işler şunlardır:

- `pip install -r requirements-vision.txt`
- Colab oturumunda PyTorch veya Ultralytics kurulumu
- Ultralytics başlangıç ağırlığının ilk indirilmesi
- Kartta bir kez `sudo apt install t3-gem-o1-edgeai git`

Jüri kurulumu `requirements.txt` paketlerini takıma özel sanal ortama kurar. aarch64 üzerinde pip `onnxruntime` satırı atlanır. Uygulama kodu çalışırken model indirmez. Çıkarım, kurulum bittikten sonra internetsiz ve yalnız O1 üzerinde yapılır. Jüri kutu değerlendirmesi 20 Aralık 2026'da O1 üzerinde bu koşulla çalıştı; kayıt `docs/O1_CPU_KAYITLARI.md` içindedir.
