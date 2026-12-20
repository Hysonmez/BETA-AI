# training/

Modelin eğitimi ve hızlandırıcı için derlenmesi iki adımdır: eğitim Google Colab'da (GPU), TIDL derlemesi
bir Linux bilgisayarda yapılır. Kart üzerinde eğitim ya da derleme yapılmaz; kart yalnızca derlenmiş
dosyaları (`model/`) kullanır.

| Dosya | İçerik |
|---|---|
| `yolox_tiny_lite_qr_egitim.ipynb` | Colab defteri: ortam kurulumu, veri dönüştürme ve denetimi, ince ayar, COCO mAP, ONNX + prototxt dışa aktarma, onnxruntime denemesi |
| `config/yolox_tiny_lite_qr.py` | Eğitimde kullanılan edgeai-mmdetection config'i (defterin ürettiği haliyle; Drive yolları `<DRIVE_ROOT>` ile değiştirildi) |
| `config/deploy_cfg_opset11.py` | ONNX dışa aktarma ayarı (opset 11) |
| `tidl_derle.py` | `model.onnx` + `model.prototxt`'i TIDL ile INT8 derleyip `model/artifacts/`'a yazar |

## 1. Eğitim (Colab)

- **Kod tabanı:** TI [edgeai-tensorlab](https://github.com/TexasInstruments/edgeai-tensorlab) `r11.0`
  (sabit commit `3f9aabcea8703af7a133042cc760d9496618efae`), edgeai-mmdetection, Python 3.10 (micromamba ortamı).
- **Başlangıç ağırlıkları:** TI model zoo'daki COCO ile eğitilmiş `yolox_tiny_lite_416x416_20220217`.
  "Lite" sürümde SiLU yerine ReLU vardır; T3 Gemstone O1'in C7x/MMA hızlandırıcısında tamamı çalışır.
- **Ayarlar:** 1 sınıf (QR), giriş 416×416, BGR 0–255, en-boy korunarak yeniden boyutlandırma ve sağ/alt 114 dolgu;
  80 epoch, batch 16, lr 0,002, 3 epoch ısınma, son 10 epoch artırmasız (TI modelmaker planı).
- **Çıktı:** `model.onnx` (opset 11; kutu çözümü ve NMS modelin içinde) ve TIDL için `model.prototxt`.

Defteri çalıştırmak için hücre 1.2'deki `ZIP_PATH` (Roboflow COCO JSON dışa aktarımı) ve `DRIVE_ROOT`
değerlerini kendi Drive yollarınızla değiştirin ve hücreleri sırayla çalıştırın.

## 2. TIDL derlemesi (Linux bilgisayar)

TI [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) `11_00_06_00` Docker ortamında:

```bash
export SOC=am67a && source ./setup.sh
python3 training/tidl_derle.py --kalibrasyon <egitim_goruntuleri_klasoru>
```

- INT8 nicemleme; kalibrasyon eğitim setinden 50 görüntü × 2 tur (test seti kullanılmaz).
- `object_detection:meta_arch_type 6`: YOLOX başının kutu çözümü ve NMS'i de hızlandırıcıda, `model.prototxt`'teki
  eşiklerle (güven 0,3, NMS IoU 0,45) yapılır.
- İlk konvolüsyon ve 3 ölçeğin baş konvolüsyon çıkışları 16 bit, geri kalan katmanlar 8 bit
  (TI'ın yolox_tiny_lite ayarının bu modeldeki karşılığı).
- Sonuç: 269 düğümün tamamı tek alt grafik olarak C7x/MMA'da; CPU'da kalan katman yok.

Kalibrasyon görüntüleri karıştırılıp seçildiği için yeniden derleme bire bir aynı `.bin` dosyalarını üretmez; doğruluk
aynı kalır. `model/artifacts/` ile bu betikle yeniden derlenmiş dosyalar, doğrulama setinin 100 görüntüsünde
(TIDL'in PC'deki benzetimi, `src/degerlendir.py`): mAP@0.5 0,9996 / 0,9898, mAP@0.5:0.95 0,676 / 0,680.
