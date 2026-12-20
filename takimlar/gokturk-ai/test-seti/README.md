# test-seti/

Jüri Heyeti'nin modelleri test edeceği veri. Buradaki hiçbir örnek eğitimde kullanılmadı (şartname md. 5).
Kişisel veri ya da kişiyi tanımlayabilecek bilgi içermez (şartname md. 8).

| Dosya / klasör | Model | İçerik |
|---|---|---|
| `optik.csv` | Optik kanal sağlığı (**ana metrik**) | Masaüstü optik düzenekte kaydedilen 2 oturum, 414 saniyelik rapor |
| `rf_baglanti.csv` | RF bağlantı sağlığı | RF kanal simülasyonunun 66 test koşusu, 17.802 karar anı |
| `goruntuler/`, `etiketler/`, `siniflar.txt` | YOLOv8n İHA tespiti | 3B dünyanın 8 test koşusundan 288 kare (640×360 JPEG), YOLO etiketleri |

## optik.csv

Her satır alıcı STM32'nin 1 saniyelik raporudur.

| Sütun | Anlamı |
|---|---|
| `session_id`, `experiment_family`, `timestamp_ns` | Kayıt oturumu, deney türü (`distance`: mesafe, `partial`: kısmi engel), zaman damgası |
| `signal_mean`, `signal_std`, `signal_amplitude` | Fotodiyot ADC ortalaması, standart sapması, tepe-tepe genliği (ADC sayımı) |
| `ambient_lux` | BH1750 ortam ışığı (lux) |
| `saturation_ratio` | ADC örneklerinin doygun (≤5 ya da ≥4090) olanlarının oranı |
| `gercek_sinif` | 0 SAĞLIKLI, 1 BOZULMUŞ, 2 KOPUK. O saniyedeki paket teslim oranından (PDR) otomatik: > %80, %30–80, < %30 |

Ayrılan oturumlar: `20261210_145158_388434` (mesafe deneyinin 2. oturumu, 357 rapor) ve `20261210_162958_090690` (kısmi engel deneyinin 2. oturumu, 57 rapor). Sınıf dağılımı: 237 / 69 / 108. Model kalan 8 oturumla eğitildi (`training/optik/egit_optik.py`).

## rf_baglanti.csv

`sinif` (0 sağlıklı, 1 bozulmuş, 2 kullanılamaz) ve modelin 9 özniteliği: `aoi_s`, `since_last_rx_s`, `loss_rate_w`, `loss_rate_short`, `lat_mean_w_s`, `lat_p95_w_s`, `lat_mean_short_s`, `jitter_w_s`, `max_seq_gap_w` (tanımlar: `model/rf_ozellik_tanimi.json`). `run_id`, `senaryo`, `link`, `t_karar_s` bilgi amaçlıdır. Koşular eğitim ve doğrulama koşularından ayrıdır.

## goruntuler/ ve etiketler/

Her `goruntuler/<ad>.jpg` için `etiketler/<ad>.txt` vardır. Satır biçimi: `sinif x_merkez y_merkez genislik yukseklik` (0–1 arası, görüntü boyutuna göre). Boş etiket dosyası, karede İHA olmadığı anlamına gelir (72 kare). Sınıf listesi `siniflar.txt` içindedir (tek sınıf: `iha`). Kareler 3B dünyadan sentetik olarak üretildi; eğitim koşularından farklı bölgelerdendir.

## Sonuçların kapsamı

Optik test kümesi 357 mesafe ve 57 kısmi engel kaydı içerir. Ortam ışığına özgü ayrı bir test oturumu yoktur. Skorlar ham model tahminlerini ölçer. Canlı paket denetimi bu skorlara dahil değildir.
