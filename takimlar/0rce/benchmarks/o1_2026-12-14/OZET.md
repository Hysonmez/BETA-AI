# Kart oturumu ölçümleri (2026-12-14)

Bu klasördeki dosyalar `scripts/board_session.sh` ile üretildi. Kartın kimliği ve Edge AI sürümleri
her alt klasörün kendi kaydındadır (`resmi_calistir_temiz/ozet.json` → `ortam`, `tidl_perf/tidl_perf.json` → `ortam`;
kartın ana makine adı ve mutlak yollar arşivlenmeden önce kaldırılır).

| Adım | Durum |
|---|---|
| temiz klonda resmî kontrol.py + calistir.py (ilk çalıştırma, 18:35) | tamam |
| FIFO okuma modu dayanıklılık testi (240 s) | tamam |
| hızlandırıcı ölçümü (tidl_perf.py) | tamam |

## Temiz resmî çalıştırma (`resmi_calistir_temiz/`)

- durum: **basarili**, macro_f1 = 0.949904, tidl_aktif = 1.0
- klon commit: `ea64bcf0b120ac9b1fefe7841a57147c0c24fcf7`; calistir.py commit: `ea64bcf0b120ac9b1fefe7841a57147c0c24fcf7`; commit_disi_degisiklik: False
- `0rce/cikti/` (`tahminler.csv`, `sonuc.json`, `sonuc_meta.json`; `.gitignore` kapsamında olduğu için önce commit edilmemişti) 2026-12-16'da değiştirilmeden arşive eklendi: ADR-0032 karşılaştırıcısının sabitlenmiş TIDL referansıdır.

## FIFO okuma modu dayanıklılık testi (`dayaniklilik_fifo/`)

| | FIFO (bu oturum) | poll (2026-12-11) |
|---|---|---|
| Pencere | 2812 | 10546 |
| Geçersiz pencere | 0 | 255 |
| Geçersiz oran | 0.0000 | 0.0242 |
| Etkin örnekleme (Hz) | 376.6 | 372.0 |
| Geçerli pencerede alarm etiketi (yanlış alarm) | 0 | 0 |
| ANOMALY durumuna geçiş | 0 | 0 |
| Çıkarım ort. (ms) | 1.825 | 1.740 |
| Çıkarım p99 (ms) | 2.990 | 2.075 |
| Tepe bellek (MB) | 59.4 | 59.8 |
| Süre (s) | 239.2 | 907.5 |

FIFO modu kayıtta doğrulandı (konsol satırı): True

Not: İki sütun da ham kayıtlardan bu betikle aynı yöntemle yeniden hesaplandı: süre = summary kaydındaki elapsed_s, p99 = pencere latency_ms değerlerinin numpy yüzdeliği. Bu yüzden poll (2026-12-11) sütunu, o klasördeki ozet.json/README ile son basamakta farklı olabilir (ör. süre 907,5 / 907,2 s); bu bir çelişki değil, hesap yöntemi farkıdır.

## Hızlandırıcı ölçümü (`tidl_perf/tidl_perf.json`)

| Arka uç | Koşul | p50 (ms) | p99 (ms) | std (ms) | süreç CPU / çağrı (ms) |
|---|---|---|---|---|---|
| TIDL | boşta | 1.201 | 3.229 | 0.473 | 0.856 |
| TIDL | meşgul çekirdekler | 1.266 | 1.564 | 0.181 | 0.728 |
| CPU | boşta | 0.887 | 1.147 | 0.075 | 0.911 |
| CPU | meşgul çekirdekler | 1.051 | 6.242 | 1.144 | 1.111 |

O1 TIDL ölçümü: True


## Demo videosu çekimi (`demo_cekim/`)

Uzaktan erişim kartında `scripts/demo_remote.sh --show --auto-stimulus` ile tek çekim (kesintisiz, kurgusuz;
uyarım = ICM-20948 öz-testi, simüle). Ekran kaydı repoda değil; buradaki çekim günlüğü videodaki akışın kaynağıdır.

| Kontrol (çekim günlüğünden) | Sonuç |
|---|---|
| Arka uç | tidl |
| Kaynak | icm20948-spi+selftest |
| Uyarım sırası | off → square:8Hz → off → square:3Hz → off |
| 8 Hz uyarımda cihaz anomalisi | 0.87 s sonra |
| 8 Hz kapanınca normale dönüş | 0.67 s sonra |
| 3 Hz uyarımda cihaz anomalisi | 1.02 s sonra |
| 3 Hz kapanınca normale dönüş | 1.02 s sonra |
| Dinlenmede cihaz alarmı | yok |
| Video süresi | 67 s (kural 30–90 s) |

Not: bu ilk çekim `poll` kipindedir (o tarihte öz-test uyarımı yalnızca `poll` kipinde çalışıyordu); 609 pencerenin
236'sı "sensör geçersiz" (örnek aralığı) olarak işaretlendi. Çekim günlüğü: `take_183342.*`.

### Son çekim: FIFO + öz-test (`take_193452.*`) — yayımlanan video bu çekimdir

Aynı oturumda (ikinci randevu, kart yeniden kuruldu) öz-test uyarımı FIFO kipinde ilk kez kartta çalıştırıldı
(`TINY_AERO_IMU_READ_MODE=fifo`; öz-test oranı ivme 478,5 / jiroskop 1709,9 → kip `selftest`, `selftest_192852.json`,
öğrenilen normal `baseline_192934.json`).

| Kontrol (çekim günlüğünden) | Sonuç |
|---|---|
| Arka uç | tidl |
| Kaynak / okuma kipi | icm20948-spi+selftest / fifo |
| Uyarım sırası | off → square:8Hz → off → square:3Hz → off |
| Geçersiz pencere | **0 / 609** (ilk çekimde 236 / 609) |
| 8 Hz uyarımda cihaz anomalisi | 0.29 s sonra |
| 3 Hz uyarımda cihaz anomalisi | 0.28 s sonra |
| Uyarım kapanınca normale dönüş | iki uyarımda da evet |
| Dinlenmede cihaz alarmı | yok |
| Video süresi | 64 s (kural 30–90 s), 2880×1620 |

Aynı kipte bir ara çekim (`take_193007`, konsolda eski "henüz doğrulanmadı" satırıyla) de 0 geçersiz pencere verdi;
repoya yalnızca yayımlanan çekim eklendi. Ekran kaydı repoda değildir; anlatım sesi kayda sonradan ses kanalı olarak
eklendi, görüntü verisi değiştirilmedi (video akışı MD5'i ham kayıtla aynı).
