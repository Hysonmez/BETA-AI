# src/

Kart üzerinde çalışan kod (T3-GEM-O1; kurulumdan sonra internetsiz çalışır, ek paket gerekmez).

| Dosya | Görev | Nerede çalışır |
|---|---|---|
| `tespit.py` | YOLOX-s-lite dedektörü: kareyi 320×320 parçalara bölüp arar | C7x/MMA (TIDL); hazırlık A53 |
| `takipci.py` | VitTrack takipçisi (OpenCV `TrackerVit`'in onnxruntime aktarımı) | A53 |
| `kurtarma.py` | Doğrulama, 18 ölçü, seçici (numpy ağaçlar), karar | A53 |
| `degerlendir.py` | `test-seti/` üzerinde ölçüm → `sonuc.json` (degerlendir.sh çağırır) | kart |
| `canli.py` | Canlı gösterim: kamera/video → tarayıcıya MJPEG yayın | kart |
