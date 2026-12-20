# model/

Jüri çıkarımı `v19_best.onnx` kullanır. Eğitim ağırlığı `v19_best.pt` dosyasındadır. V20 CPU ve V21 adayları bu klasörde değildir. Pul demonstrasyonu V20 CPU dosyasına sabitlenir. V21 bu jüri dosyasının yerine geçmez.

| Dosya | SHA256 |
| --- | --- |
| `v19_best.onnx` | `a83b130f5a8a6d924443677f83c9f02dcc7f1b1151b33be21776d7303e35229d` |
| `v19_best.pt` | `54365719df9cd14a13e45b69814a0748f3272067207f0dfa3837712be6821013` |

Giriş `1×3×320×320`, çıkış `1×9×2100`. Sınıf sırası mil, rulman, pul, segman, kapaktır. Ultralytics ağırlıkları AGPL-3.0 kapsamındadır.

`agirliklar.json` önceki kare/daire denemesine aittir. Jüri betiği onu kullanmaz.
