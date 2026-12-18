# O1 kart oturumu (2026-12-18)

Gerçek T3 Gemstone O1, uzaktan erişim; kart masada hareketsiz. Repo `7898ee5` (ADR-0034: varsayılan IMU okuma kipi
`fifo`). Kurulum `scripts/remote_session.sh --setup` ile yeniden başlatmasız `HAZIR` oldu
(`bekleyen/kurulum_konsol.txt`). Bu klasör ham sonuçları içerir.

| Adım | Sonuç | Klasör |
|---|---|---|
| Resmî jüri betiği (`olcum/calistir.py`, TIDL) | **basarili**, macro F1 0,949904 | `resmi_calistir/` |
| Sonuç karşılaştırıcı (ADR-0032) | **AYNI** (çıkış 0): 480/480 aynı tahmin, ΔF1 +0,000000, model SHA'ları eşleşiyor | `resmi_calistir/karsilastirma.txt` |
| ADR-0034 kart kabul protokolü (`scripts/board_fifo_default_check.sh`) | **KALDI** (A KALDI, B GEÇTİ) | `fifo_varsayilan/` |
| — A: ADR-0029 sensör arızası kapısı, FIFO ile yeni koşu | **KALDI** (yalnızca K3 "sonra": 1 tampon sıfırlaması) | `fifo_varsayilan/sensor_ariza/` |
| — B: dinlenmede öğren-izle, 60 s + 1800 s, FIFO | **GEÇTİ**: 0 geçersiz / 21.093 pencere, 0 anomali | `fifo_varsayilan/dinlenme/` |

Resmî jüri betiği bu oturumda iki kez koşuldu (`~/jr` ve `/tmp/tiny-aero-calistir.1218` klasörlerinde); operatör
iki koşuda da karşılaştırıcının AYNI dediğini bildirdi. Arşivde yalnızca birinin çıktısı (`resmi_calistir/`, `~/jr`
koşusu) ve bir karşılaştırma çıktısı (`karsilastirma.txt`) vardır; ikinci koşunun ham dosyaları alınmadı.

## ADR-0034: KALDI

Kural `docs/adr/0034-fifo-default-read-mode.md` (ön kayıtlı); karar `fifo_default_score.py` ile, değiştirilmeden.

**A (ADR-0029 K1–K4 değişmeden, okuma kipi `fifo`): KALDI.**

- K1, K2, K4 geçti: yazılımda enjekte edilen (SİMÜLASYON) dört arızanın (donma, veri kaybı, doyma, jiroskop
  kayması) dördü de yakalandı, her birinden sonra 1 pencerede normale dönüldü.
- K3 "önce" (120 s, 1.408 pencere) geçti: geçersiz pencere 0, `SENSOR_INVALID` 0, tampon sıfırlama 0.
- K3 "sonra" (120 s, 1.405 pencere) **kaldı**: geçersiz pencere 0, `SENSOR_INVALID` 0, ama **1 tampon sıfırlaması**
  (`window_reset`, t_mono 2883,36; "sonra" fazının ≈ 10,6. saniyesi). ADR-0029 K3 her `window_reset` kaydını sensör
  alarmı sayar. Koşunun sürücü sayaçları: FIFO sıfırlama 1, kayıp 16, geç 1, okuma hatası 0, hız arızası 0,
  yinelenen 0. Koşudaki öteki `window_reset` (t_mono 2711,08) veri kaybı enjeksiyonunun başladığı andır, K3
  fazlarının dışındadır. Yani K3'ü kaldıran, tek bir FIFO sıfırlamasının pencereleyici tamponunu sıfırlamasıdır;
  kullanıcıya görünen bir geçersiz pencere ya da sensör alarmı oluşmadı. Kural gevşetilmez, karar KALDI'dır.
- Bu, ADR-0034 Bağlam risk 3'te önceden yazılan durumdur (240 s'de en az bir sıfırlama olasılığı ≈ %44–%51).

**B (dinlenmede öğren ve izle, FIFO): GEÇTİ.**

- 60 s öğrenme (`--ignore-idle-gate`, 702 pencere), ardından 1.798,5 s `live --baseline`.
- D1 geçti (`summary.error` null), D2 geçti (geçersiz pencere **0 / 21.093**, sınır %0,5), D3 geçti
  (`SUSPECTED_ANOMALY`/`ANOMALY` geçişi 0, `DEVICE_ANOMALY` 0).
- Rapor (karara girmez): etkin hız 375,60 Hz; `SENSOR_INVALID` 0; FIFO sıfırlama 4 (100 s'de 0,22), tampon
  sıfırlama 4; kayıp 64, geç 1, okuma hatası 0, hız arızası 0, yinelenen 0; `NOVEL_PATTERN` 0; sağlık indeksi 100;
  çıkarım p99 1,96 ms (TIDL), uçtan uca p99 38,2 ms, en yüksek RSS 60,4 MB.
- Bu 30 dk'lık FIFO dinlenme koşusu, kartta şimdiye kadarki en güçlü dinlenme kanıtıdır: 0 geçersiz pencere, 0
  sensör alarmı, 0 anomali alarmı. Karşılaştırma için 2026-12-17'deki 45,9 dk'lık yoklama (`poll`) koşusunda
  geçersiz pencere %4,0 ve 318 `SENSOR_INVALID` olayı vardı (`benchmarks/o1_2026-12-17/yanlis_alarm/`).

**Ön kayıtlı sonuç (ADR-0034 "Sonuca göre ne olur"):** KALDI olduğu için varsayılan okuma kipi ayrı ve gerekçeli bir
commit'le `poll`'a geri alındı; `fifo` isteğe bağlı kip olarak kalır (`--imu-read-mode fifo` /
`TINY_AERO_IMU_READ_MODE=fifo`). ADR-0034 Ek not 3 gereği açıkça: geri dönülen `poll` kipi aynı protokolü kayıtlı
kanıtla daha geniş farkla geçemez (2026-12-17: ADR-0029 K3'te 141 / 27 geçersiz pencere; dinlenme öğren-izlede %4,0
geçersiz pencere, D2 sınırı %0,5). Bu sonuç yoklama kipinin daha iyi olduğu anlamına gelmez; yalnızca FIFO için
ön kayıtlı kabul koşulunun sağlanmadığı anlamına gelir.

## Dosyalar

- `fifo_varsayilan/`: protokolün kendi çıktısı (`OZET.md`, `karar.json`, `ortam.txt`, `sensor_ariza_konsol.txt`,
  `sensor_ariza/` = A, `dinlenme/` = B). Kartta üretilen `.tar.gz` paketleri aynı içeriğin kopyası olduğundan
  arşive alınmadı.
- `resmi_calistir/`: `olcum/calistir.py` çıktısı (`ozet.json`, `ozet.csv`, `0rce/`) ve `karsilastirma.txt`
  (`scripts/sonuc_karsilastir.py`).
- `bekleyen/kurulum_konsol.txt`: `remote_session.sh --setup` konsolu; `bekleyen/fifo_default_konsol.txt`: protokol
  betiğinin konsolu.

Gizlilik: önceki arşivlerle aynı kural uygulandı. `resmi_calistir/ozet.json` içindeki `ortam.makine` alanı (kartın
ana makine adı) `<kaldirildi>` yapıldı; kart üzerindeki mutlak yollar depo köküne göre (`takimlar/0rce/...`) ya da
`~` ile yazıldı. Ölçüm değerleri, skorlar ve öteki alanlar olduğu gibidir. Günlüklerdeki `host_id` ana makine adının
kısaltılmış SHA-256 özetidir (adın kendisi değil; önceki arşivlerde de vardır).

## Demo videosu v2 çekimi (2026-12-18)

`demo_cekim/`: yayınlanacak v2 çekiminin kart kayıtları (`take_171352.*`, kanıt paneli `kanit_171331.txt`, öz-test
`selftest_171226.json`, cihaz tabanı `baseline_171307.json`; kart saati UTC). Çekim `sudo TINY_AERO_IMU_READ_MODE=fifo
bash scripts/demo_remote.sh --prepare` ve `--show --auto-stimulus --kanit` ile yapıldı (FIFO açıkça seçildi; ADR-0034
KALDI sonrası varsayılan `poll`). Kanıt paneli `denetim: TAMAM`; dinlenmede geçersiz pencere 0; uyarım ICM-20948
öz-testi (SİMÜLE, ekranda ve anlatımda belirtildi); öz-test açıldıktan 0,28 s sonra cihaz anomalisi alarmı, kapanınca
normale dönüş. Prova çekimleri yayınlanmadı ve arşivlenmedi. Video dosyası ve anlatım sesi depoda değildir.

Yayımlanan video (teslim videosu, v2): <https://youtu.be/hIH9HSZU5as> (YouTube, liste dışı). Uzaktan erişim
oturumunun ekran kaydıdır; kart fiziksel olarak görüntüde görünmez. Tek kesintisiz çekim; yalnızca anlatım bittikten
sonraki sessiz kuyruk sondan kırpıldı, aradaki görüntü kurgulanmadı; Türkçe anlatım sesi ve (açılıp kapatılabilen)
altyazı sonradan eklendi. Önceki video (2026-12-14, 64 s, yayından kaldırıldı) yalnızca tarihçedir
(`benchmarks/o1_2026-12-14/OZET.md`).

| Ölçü (v2 çekimi, `take_171352.*`) | Değer |
|---|---|
| Video süresi | 75 s (74.6 s; kural 30–90 s), 2880×1620 |
| Sıra | kanıt paneli → canlı izleme (FIFO, dinlenme) → öz-test uyarımı (SİMÜLE) → cihaz anomalisi → uyarım kapalı, normale dönüş |
| Kanıt paneli (`kanit_171331.txt`) | kart T3 Gemstone O1 (device-tree), Edge AI 11.0, model SHA = manifest, TIDL 4/4 dosya, "Offloaded Nodes - 14, Total Nodes - 14", `calistir.py` basarili macro_f1=0.9499 n=480 tidl_aktif=1 (bu kartta, 2026-12-18), test uçuşları eğitim/doğrulama uçuşlarından ayrık, `denetim: TAMAM` |
| Pencere | 562 pencere, geçersiz 0 (562 pencere kaydının hepsinde kaynak `icm20948-spi+selftest`; okuma kipi `fifo`, günlüğün kimlik kaydı) |
| Uyarım | tek uyarım: öz-test square 8 Hz, 12 s |
| Cihaz anomalisi | uyarım açıldıktan 0.28 s sonra; uyarım kapanınca bitti; dinlenmede cihaz alarmı yok |
| Ortalama çıkarım (TIDL) | 1.75 ms (ekranda çoğunlukla 1,7–1,8 ms) |
