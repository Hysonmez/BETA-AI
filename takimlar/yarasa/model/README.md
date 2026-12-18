# model/

Teslim edilen Faz3 CNN modeli ve TIDL artefaktları. Ayrı indirme gerekmez.

| Dosya | İçerik |
|---|---|
| `model.onnx` | Opset 17, IR 8; girdi `girdi: 1×1×64×128` log-mel, çıktı `skor: 1×4` logit; 241.124 parametre (Faz3 CNN) |
| `siniflar.txt` | Sınıf sırası: `arka-plan`, `drone`, `helikopter`, `ucak` |
| `artifacts/` | TIDL 11_00_06_00 çıktısı; tek alt grafik, 15/15 düğüm, toplam 1.752.965 B |
| `egitim_raporu.json` | Eğitim/doğrulama geçmişi, pencere sayıları ve karışıklık matrisi |
| `indir.txt.ornek` | Model repo dışında barındırılırsa kullanılacak `indir.txt` örneği; bu teslimde gerekmez |

`src/model.py` sınıf adlarını `siniflar.txt`'den, TIDL seçeneklerini ise `model.onnx`'in
yanındaki `artifacts/` dizininden okur; iki dosya aynı klasörde kalmalıdır. Softmax
modelde yoktur, CPU'da hesaplanır (TIDL `[1,4]` softmax'ı CPU'ya düşürür).

Model ve artefakt SHA256:

```
a0e2ae77491ee5d2e4fc8304778bbf5c2cc4df6e21f66dca72e325ea4f49b29d  model.onnx
5170aa22cbe844647bd43345bedf5eaea83a6931999d6b1ad178ca88cf9a84eb  artifacts/allowedNode.txt
0833ee1b3d503e292958631d22bcd9d4cb743738640d43495dceaa62ec5fabfa  artifacts/onnxrtMetaData.txt
29e0fac4859acc8a3a73419e99e2c87d29542710d143a8a831d9fc85cbb4c0ad  artifacts/subgraph_0_tidl_io_1.bin
c1f70bc382609475f3dd9333b556b89de548684eb2a54ca41b613a5a54ab3b18  artifacts/subgraph_0_tidl_net.bin
```
