# src/

| Dosya | İş |
|---|---|
| `ph_ortak.py` | Ortak kod (yalnız numpy): pencere okuma, ön işleme (1000 örneğe yeniden örnekleme, ortalama çıkarma, gaz kanalı), metrikler. Eğitim de aynı dosyayı kullanır. |
| `degerlendir.py` | `test-seti/` üzerinde modeli çalıştırır, `sonuc.json`, `tahminler.csv` ve `yol.txt` yazar. TIDL dosyaları varsa C7x/MMA, yoksa CPU. |
| `canli.py` | Kart üstü IMU'dan canlı izleme ya da bir kaydı gerçek zaman hızında oynatma; her saniye karar ve gecikme basar. |
| `kayit/` | Kayıt araçları (C): IMU kaydı, ESC sürme, oturum betiği. |
