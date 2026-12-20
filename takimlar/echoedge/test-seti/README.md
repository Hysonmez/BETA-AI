# test-seti/

Bu klasör, Jüri Heyeti'nin `degerlendir.sh` betiği aracılığıyla modeli internetsiz ortamda test ettiği verileri içerir.

- `etiketler.csv`: `dosya,kanal,etiket` sütunlarıyla test örneklerini listeler.
- `imu/`: Gerçek açık titreşim verilerinden (Zenodo 6813857 darbe çekici + CWRU Bearing motor/rulman arka plan titreşimi) eğitim ve doğrulama konumlarından tamamen ayrılmış (sıfır veri sızıntısı) `80` adet 225 Hz 3 eksenli `.npz` test kaydı.
- `ses/`: `ses/<sinif_adi>/` alt klasörlerinde sınıf başına 10, toplam `80` adet 16 kHz mono `.wav` (8 sınıf). Kayıtların tamamı sentetiktir (metinden konuşma sentezi + prosedürel gürültü); eğitim ve doğrulamada kullanılmayan 6 sanal konuşmacı ve 10 ortam kaynağından gelir. `degerlendir.py` bu klasörleri otomatik tarar.
