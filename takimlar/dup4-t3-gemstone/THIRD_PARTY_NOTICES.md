# Üçüncü taraf bildirimleri

Bu liste kullanılan veya belgede adı geçen üçüncü taraf parçaları toplar. Takım `LICENSE` dosyası MIT olarak kalır. Bu bildirim o metni değiştirmez. Uyumluluk iddiası yoktur.

## Ultralytics YOLO11n

- Kaynak: Ultralytics YOLO11, `yolo11n.pt`
- Belgeler: `https://docs.ultralytics.com/models/yolo11/`, `https://www.ultralytics.com/license`, `https://huggingface.co/Ultralytics/YOLO11`
- Lisans: AGPL-3.0. Metin `licenses/AGPL-3.0.txt` içindedir.
- Türevler: V19, V20 CPU ve V21. Depoda `model/v19_best.onnx` (jüri), `model/v19_best.pt` (V19 eğitim ağırlığı), `gelistirme/v20/v20_cpu/v20_best.onnx` (pul demonstrasyonu) ve `gelistirme/v21/kosu/v21_best.onnx` (operatör ekranı) vardır; hepsi AGPL-3.0 kapsamındadır. `training/` ve `gelistirme/` altındaki `.pt` ağırlıkları depoya konmaz.
- Atıf, YOLO11 belgesindeki biçimledir:

```
@software{yolo11_ultralytics,
  author = {Glenn Jocher and Jing Qiu},
  title = {Ultralytics YOLO11},
  version = {11.0.0},
  year = {2024},
  url = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}
```

Ultralytics, AGPL yolunda tüm projenin AGPL-3.0 ile açılmasını veya Enterprise License alınmasını ister. Enterprise License bu depoda yoktur.

## Çalışma zamanı kütüphaneleri

| Parça | Lisans | Not |
| --- | --- | --- |
| Python | PSF License Agreement | Kart ve jüri yorumlayıcısı |
| NumPy | BSD-3-Clause | Referans ortamın sağladığı varsayılan; kartta yeniden ölçülmedi |
| OpenCV | Apache-2.0 | Aynı sınır |
| ONNX Runtime pip paketi | MIT | Yalnız geliştirme makinesi |
| TI ONNX Runtime | Bu not TI lisans dosyasını okumadı | O1 Edge AI 11.0 ortamı |
| jsonschema | MIT | Yerel şema testi |
| ONNX | Apache-2.0 | Model dışa aktarımı ve grafik incelemesi |
| PyTorch | BSD tarzı lisans (`https://github.com/pytorch/pytorch/blob/main/LICENSE`) | Eğitim; depoda yoktur |

## Texas Instruments Edge AI araçları

| Parça | Kaynak | Lisans | Kullanım |
| --- | --- | --- | --- |
| TIDL araçları (`tidl_tools` 11_00_00_00 ve 11_00_06_00) | `https://github.com/TexasInstruments/edgeai-tidl-tools` | Texas Instruments Text File License (depodaki `LICENSE`) | V19 ONNX'in PC'de C7x için derlenmesi ve x86 emülasyonu. Araç ve üretilen artefaktlar depoda yoktur |
| TIDL belgeleri | Aynı depo, `docs/` | Aynı lisans | `o1-sonuclar/2026-12-20-1640-c7x-tidl-cozum/analiz/ti_belgeler/` altındaki kopyalar kök neden analizinde başvuru içindir; içerik değiştirilmedi |
| TI model zoo YOLOX nano lite 416 | `https://github.com/TexasInstruments/edgeai-tensorlab` (model zoo) | Bileşene göre değişir; her modelin lisansı model zoo içinde belirtilir | Yalnız kartta C7x sağlık testi için çalıştırıldı. Ürün yolunda kullanılmaz, depoda yoktur |
| T3 Gemstone OS Minimal v2026.1, `t3-gem-o1-edgeai` 11.0, `t3-onnxruntime` 1.15.0, `arm-tidl-j722s` 11.0 | T3 Vakfı paket deposu (`https://docs.t3gemstone.org`) | Paketlerin kendi lisansları; bu not okumadı | Referans ortam ve kart çıkarımı; depoda yoktur |

## Eğitim ortamları

Eğitim Google Colab ve takım üyelerinin kişisel bilgisayarlarında yapıldı. Bu ortamlar çıkarımda kullanılmaz. Ayrıntı `docs/EGITIM_VE_KART.md` içindedir.

Jüri `requirements.txt` NumPy, OpenCV headless, jsonschema ve ONNX Runtime satırlarını sabit sürümle taşır. O1 (aarch64) üzerine pip NumPy ve `onnxruntime` kurulmaz; kartın TI paketleri kullanılır. `apt.txt` kurulacak satır içermez.

## Görseller

V19 eğitim, doğrulama ve test görüntülerinin video paylaşım izinleri `training/v19/OKU.md` içinde doğrulanmamış olarak yazılıdır. Eğitim ve doğrulama görüntüleri depoda yoktur. `test-seti/` içindeki 301 test görüntüsü yayımlanmıştır; izin kaydı bulunamadı.

Yardımcı Wikimedia kaynakları `training/v19/KAYNAKLAR.txt` içindedir. Eğitim klasöründe duran kopyalar bu aşamada yayımlanmaz.

| Konu | Dosya | Kaynak | Lisans |
| --- | --- | --- | --- |
| Dış segman | Seger_outside.jpg | Rrudzik, Wikimedia Commons | CC0 |
| Dış segman | Sécherungsrank_w.jpg | Cornischong, Wikimedia Commons | CC BY-SA 1.0 |
| İç segman takma | Si-ri-zange-arbeit.jpg | Oxensepp, Wikimedia Commons | CC BY-SA 2.0/de |
| Pense ve iç segman | Si-ri-zange-ring.jpg | Oxensepp, Wikimedia Commons | CC BY-SA 2.0/de |
| Rulman | Bearing_(49325506203).jpg | Daniel Garcia, Wikimedia Commons | CC BY-SA 2.0 |
| Cıvata üzerinde pul | Bolt_with_washer.jpg | 在原ヶ谷戸, Wikimedia Commons | CC BY-SA 3.0 |
| Sökülmüş diferansiyel | Differential_with_gears_and_bearings.jpg | BiH, Wikimedia Commons | Kamu malı |