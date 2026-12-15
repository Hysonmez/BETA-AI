# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1 üzerinde yapılır; internet gerekmez.

| Dosya | Görev |
|---|---|
| `model.py` | Ön işleme (kare kırp + 256×256), ONNX Runtime oturumu (TIDL → gerekirse CPU), son işleme (kantil normalizasyonu, skor) |
| `degerlendir.py` | `test-seti/` → AUROC, F1, FPS, gecikme, CPU, RAM → `sonuc.json` (`degerlendir.sh` çağırır) |
| `demo.py` | Video / kamera / klasörden gerçek zamanlı denetim, ısı haritası ve canlı ölçümler (OpenCV gerekir) |
| `profil.py` | Kart performans profili: TIDL INT8 / karma 16-bit / CPU karşılaştırması → `docs/profil.json`, `docs/profil.md` |
| `auroc.py` | numpy ile AUROC, AP, eşik metrikleri (scikit-learn gerekmez) |
| `sistem.py` | `/proc` ve `/sys` üzerinden CPU, RAM, sıcaklık ve kart bilgisi (ek paket gerekmez) |
