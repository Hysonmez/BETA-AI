# model/

| Yol | İçerik |
|---|---|
| `model.onnx` | DeepLabV3+ (MobileNetV2 omurga), opset 17, IR 9, harici veri dosyası olmadan tek dosya, 15,1 MB. Giriş `1×3×512×512` float32 (RGB, /255, ImageNet ortalaması ve standart sapması); çıkış ham logit `1×2×512×512` (0 arka plan, 1 boru) |
| `artifacts/` | TIDL derleme çıktısı: `subgraph_0_tidl_net.bin` (C7x kodu ve INT8 ağırlıklar, 5,3 MB), `subgraph_0_tidl_io_*.bin`, `allowedNode.txt`, `onnxrtMetaData.txt` |

Derleme: TI edgeai-tidl-tools 11_00_06_00, x86 Linux, SOC `am67a`, C7x firmware 11_00_00_00, `tensor_bits` 8, `accuracy_level` 1, eğitim bölümünden eşit aralıklı 20 kalibrasyon karesi, `add_data_convert_ops` 3. Sonuç: tek subgraph, 128 düğümün 128'i C7x'te.

- Artifacts Edge AI SDK 11.0'a ve C7x firmware sürümüne bağlıdır; başka bir SDK sürümünde yeniden derlenmeleri gerekir.
- `model.onnx` ile `artifacts/` birlikte kullanılır. ONNX dosyası, derlemede kullanılan IR 9 dosyasının aynısıdır; TI'nin ONNX Runtime sürümü IR 9'dan yenisini açmaz.
- Derleme sırasındaki `tempDir/` ara dosyalardır ve repoya konmaz.

Yeniden üretmek için: [training/README.md](../training/README.md).
