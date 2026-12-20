# training/

Gallipoli Fine-Tune modelinin eğitim ve derleme adımları.

## İnce ayar

1. FastDepth ONNX modeli (PINTO_model_zoo #146) sadeleştirildi ve `onnx2torch` ile PyTorch'a çevrildi
   (çeviri farkı yaklaşık 1×10⁻³).
2. Görüntüler ortadan 4:3 kırpılıp 224×224'e küçültüldü; RGB, 0-1 aralığı.
3. Kayıp: D435i'nin geçerli derinlik pikselleri üzerinde |log(tahmin) − log(gerçek)| ortalaması. Adam, AMP.
4. 1. aşama: OpenLORIS-Scene, 16 dizi, 12.267 kare, öğrenme oranı 1×10⁻⁴.
5. 2. aşama: kendi laboratuvar kayıtlarımız, 1.466 kare, öğrenme oranı 5×10⁻⁵, 10 epoch
   (RTX 3050'de epoch başına yaklaşık 7 saniye).
6. Model opset 11 ile ONNX'e aktarıldı: `model/fastdepth_gallipoli_ft.onnx`.

## TIDL derlemesi

TI edgeai-tidl-tools 11_00_06_00, x86 bilgisayarda (Ubuntu 22.04, WSL), `TIDLCompilationProvider` ile 16 bit.
20 kalibrasyon karesi kullanıldı. 84/84 düğüm tek alt grafikte hızlandırıcıya alındı
(`model/tidl_artifacts/allowedNode.txt`). Derleyicinin hata ayıklama çıktıları (`tempDir/`) repoya konmadı.
