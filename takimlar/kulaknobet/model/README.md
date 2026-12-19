# model/

Dosyalar `training/model_kur.py` tarafından yazılır; elle değiştirmeyin.

- `model.onnx`: derlenen ONNX grafiğinin kendisi (opset 13, giriş `giris` 1×1×96×64, çıkış `logit` 2)
- `tidl_artifacts/`: TIDL INT8 artefaktları — edgeai-tidl-tools 11_00_06_00, SOC=am67a
- `SHA256SUMS`: bütünlük özetleri (`sha256sum -c SHA256SUMS`)

| | |
|---|---|
| model_kimligi | `kn-20261219125238-s1234-a2` |
| Alt grafik / aktarılan düğüm | 1 / 23 of 23 |
| F1 FP32 / INT8 (host emülasyonu, test, n=501) | 0.9826 / 0.9797 (fark 0.30 puan) |
| Logit kosinüs | 0.9993 |
| Toplam boyut | 7.39 MB |
