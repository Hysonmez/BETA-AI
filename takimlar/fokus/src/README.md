# src/

T3 Gemstone O1 (`T3-GEM-O1`) üzerinde internet ve GPS olmadan çalışan çıkarım, eşleştirme ve canlı konumlandırma kaynak kodları:

- `cikarim.py`: `TIDLExecutionProvider` (16-bit NPU) / `CPUExecutionProvider` ONNX Runtime sarmalayıcısı.
- `on_isleme.py`: 224×224 ön işleme ve ImageNet normalizasyonu.
- `eslestirme.py`: Çevrimdışı float16 `.npz` harita indeksi yükleme ve Galeri PCA Beyazlatmalı (`eps=0.003`) kosinüs eşleştirme.
- `zamansal_filtre.py`: Yörünge değerlendirmesi için Bayesci HMM filtresi ve canlı USB kamera akışı için Çift Hipotezli + yönlü optik akış destekli takipçi (`CiftHipotezliTakipci`).
- `harita_indeksle.py`: Referans uydu haritasından sık örtüşmeli (`stride = 64 px`) çevrimdışı vektör indeksi üretimi.
- `degerlendir.py`: `test-seti/` üzerinde `Recall@1`, `Recall@5`, piksel hatası, yörünge başarımı, FPS ve gecikme ölçümü (`sonuc.json` üretici).
- `canli_demo.py`: Logitech C270 USB kamera (V4L2 50 Hz / otomatik AWB kilidi) + yerleşik yerel Web izleme arayüzü (`--web`) ve kamerasız simülasyon/interaktif rota modu.
- `interaktif_ucus.py`: Harita üzerinde özel rota çizip çevrimdışı takip testi yapma aracı.
