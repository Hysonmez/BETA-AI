# training/

Teslim modeli Faz3 CNN'i hazırlayan, eğiten ve sınayan betikler. Eğitim kartta yapılmaz;
iş istasyonunda PyTorch ile çalışır. Ham veri ve genişletilmiş veri kümelerinin tam
manifesti lisanslar ve boyut nedeniyle repoda tutulmaz; lisanslar ana README'dedir.

| Betik | Görev |
|---|---|
| `veri_hazirla.py` | RW-DAD / DDT / ESC-50 / DroneNoise dosyalarını tek manifeste toplar |
| `aerosonic_manifest.py` | AeroSonic YPAD-0523 meta verisinden uçak/arka-plan manifesti üretir |
| `veri_bol.py` | Manifesti eğitim/test olarak ayırır; test dosyaları eğitime girmez |
| `ozellik_cikar.py` | 1.5 s pencerelerden 64×128 log-mel `.npz` parçaları üretir |
| `egit.py` | MelCNN (Faz3 CNN) eğitimi, artırma, grup bazlı doğrulama, ONNX (opset 17 / IR 8) |
| `dizi_benzet.py`, `sentetik_uret.py` | Dört kanallı sentetik dizi kaydı (azimut yolu haritası için) |
| `seti_olustur.py` | Test manifestinden 3 s'lik, 16 kHz mono test klipleri üretir |
| `test_akis.py`, `test_canli.py`, `test_dizi.py` | Sözleşme, canlı yumuşatma ve dizi duman testleri |

Teslim modeli `model/model.onnx` (Faz3 CNN, 241.124 parametre) olarak repodadır.
Eğitim 27 epoch sürdü; en iyi doğrulama makro-F1 değeri 0.8354'tür (epoch 15).
Eğitim/doğrulama pencereleri, geçmiş ve karışıklık matrisi
`model/egitim_raporu.json` içindedir.

## Eğitim komutu

```bash
uv run --with torch --with numpy --with onnx python training/egit.py \
  --ozellik /yol/ozellik --model /yol/model
```

`--ozellik` altında `siniflar.txt` ve `ozellik_*.npz` parçaları bulunmalıdır. Teslim
modelinin eğitiminde RW-DAD, DroneDetectionThesis, ESC-50, AeroSonic YPAD-0523,
MUSAN, UrbanSound8K ve FSD50K verileri kullanıldı; ek veri kümelerinin hazırlık
betikleri ve ham manifesti repoda yoktur. Test seti `test-seti/` olarak ayrıca
repodadır ve bu verilerle çakışmaz.

TIDL derlemesi ayrı bir x86 ortamında yapılır; adımlar
[../docs/tidl-derleme.md](../docs/tidl-derleme.md) içinde.
