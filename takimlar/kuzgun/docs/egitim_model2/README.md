# Teslimdeki modelin (model 2) eğitim kayıtları

`training/egit.py` çıktıları, RunPod, 18.12.2026. Bu eğitimden çıkan `sismonet.onnx`'in SHA-256'sı
`cbb5019dae688f9e22d9f185cce54a03e63b15a52c4b8bb877ecdcd52ac37f10`; repodaki `model/sismonet.onnx` ile aynı.

| Dosya | İçerik |
|---|---|
| `gunluk.csv` | 30 dönemin her biri için eğitim kaybı ve geliştirme kümesi metrikleri |
| `ozet.json` | en iyi dönem (24) ve eşik 0.5'teki geliştirme metrikleri |
| `esik_taramasi.csv` | geliştirme kümesinde eşik taraması |
| `tidl_dogruluk.json` | 600 pencerelik A tabanlı geliştirme kümesinde CPU (float) ile TIDL 8 bit (`artifacts`) ve 16 bit (`artifacts16`) karşılaştırması (`training/tidl_dogruluk.py`). İki derleme de **önceki kalibrasyonla** (genliğe göre katmanlı kareler) yapıldı. Teslimdeki derlemenin değerleri (P 0.8241 / S 0.9007, olasılık farkı %99 0.0337) `model/artifacts/derleme_raporu.json` → `kart_c7x_gelistirme_600` içinde |

- Eğitim komutu `training/README.md`'deki "Eğitim akışı" bölümünde (`--donem 30 --adim 1200`).
- `ozet.json` ve `gunluk.csv`'deki geliştirme kümesi, `egit.py`'nin kendi kümesidir (STEAD geliştirme olayları + oturum A'nın son %20'si).
  `tidl_dogruluk.json`'daki 600 pencerelik küme ayrıdır; model kabul ölçütleri (`training/README.md`) bu kümeye göre yazıldı.
- Test seti bu eğitimde hiç kullanılmadı.
