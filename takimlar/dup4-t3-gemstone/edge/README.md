# O1 denetimi

Bu klasör kartta çıkarım başlatmaz. `o1_probe.py` resmî ortam izlerini arar ve bulunmayanları eksik diye yazar.

Aranan izler, görev tanımındaki referans kurulumdandır:

- `/opt/t3-edgeai-env`
- `/boot/uEnv.txt` içinde `k3-am67a-t3-gem-o1-edgeai-apps.dtbo`
- Ubuntu 22.04 kaydı
- Canlı kökte `aarch64`

`tidl_dogrulandi` bu betikte hep false kalır. `onnxruntime` içe aktarılmaz ve `TIDLExecutionProvider` listesi üretilmez. FPS, gecikme ve Micro F1 yazılmaz.

Dosya kökü elle verilirse sonuç kart doğrulaması sayılmaz. Geliştirme makinesinde `o1_uzerinde` false olmalıdır.

ONNX Runtime, kamera, model ve kalibrasyon kapıları `src/edge/` altındadır. Bu dosyadaki denetim oradan çağrılır; aynı iz ikinci kez taranmaz.

Takım klasöründen:

```bash
py -3 tests/test_o1_probe.py
```
