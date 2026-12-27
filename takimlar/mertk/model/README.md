# Model ve TIDL Artifacts Dizini

Bu klasor asagidaki dosyalari barindirir:
- `yolox_fod.onnx`: Statik `batch=1`, Opset 11 `YOLOX-Nano-Lite` (416x416, 6 FOD sinifi) modeli.
- `artifacts/`: x86_64 Ubuntu 22.04 uzerinde `edgeai-tidl-tools` `11_00_06_00` (`export SOC=am67a`, `c7x_firmware_version="11_00_00_00"`) ile derlenmis TI AM67A INT8 NPU artefaktlari.

Toplam boyut 50 MB altinda kaldigi icin dogrudan repo icinde yer alir.
