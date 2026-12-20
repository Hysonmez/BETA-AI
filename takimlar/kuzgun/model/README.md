# model/

- `sismonet.onnx`: SismoNet-Lite. Opset 11; giriş `ivme` [1,3,1,3000], çıkış `logit` [1,3,1,375].
  Grafta yalnızca Conv, Relu ve Add düğümleri vardır.
- `artifacts/`: `training/tidl_derle.py` ile edgeai-tidl-tools `11_00_06_00` kullanılarak üretilen TIDL
  dosyaları:
  - `*_tidl_net.bin`, `*_tidl_io_1.bin`, `allowedNode.txt`,
  - `derleme_secenekleri.json`, `derleme_raporu.json`.

Eğitim (RunPod, 18.12.2026):

- 30 dönem × 1200 adım × 256 pencere; geliştirme kümesinde en iyi P F1, dönem 24'te.
- Ağırlıklar: STEAD train bölümü (60 000 kayıt, 54 582 olay) + kart gürültüsü oturum A'nın ilk %80'i, faz karıştırmalı.
- Ayrıntılar `training/README.md`'de; test sonuçları ana README'nin "Sonuçlar" bölümünde.
