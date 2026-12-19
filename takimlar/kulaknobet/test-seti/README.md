# test-seti/

KulakNöbet test verisi (ses; resmî biçimlerden "Diğer" kapsamında, biçim burada açıklanır).

- `siniflar.txt`: modelin çıktı sırası (0 `arka_plan`, 1 `drone`).
- `ornekler/<sinif>/*.wav`: 0,96 s (15.360 örnek), 16 kHz, mono, 16 bit PCM pencereler; birbiriyle örtüşmez.
- `surekli/*.wav` + `surekli/etiketler.csv` (`dosya_adi,baslangic_s,bitis_s,sinif`): olay düzeyi değerlendirme
  (alarm mantığı, saat başı yanlış alarm, tespit gecikmesi). `ornekler/` ile aynı kaynak grubunu paylaşmaz.
- `kaynaklar.csv`: her dosyanın kaynağı, lisansı ve özgün dosyadaki konumu. `atif.md`: atıflar.

Bütün veri eğitimde ve doğrulamada KULLANILMAYAN bölümlerden gelir (ITU ARIS `split_interval_disjoint.json`
test bölümü; DJI Flip kayıt bazında ayrılmış test kayıtları, kayıt başına tek mikrofon kanalı; kendi açık hava
oturumumuz `acikhava`: 18.12.2026, DJI Mini 5 Pro, DJI kablosuz mikrofon + iPhone 14 Pro; eğitimde ve eşik
seçiminde hiç kullanılmadı; iki cihaz aynı anları kaydettiği için DJI çift, iPhone tek sıradaki 0,96 s yuvalarından
seçildi). Konuşma/insan sesi içermez. FSD50K kullanılmaz.

| Kaynak | drone | arka_plan |
|---|---|---|
| ITU ARIS (`itu_aris`) | 90 | 100 |
| DJI Flip (`dji_flip`) | 80 | 80 |
| Açık hava, DJI mikrofon (`acikhava_dji`) | 35 | 35 |
| Açık hava, iPhone (`acikhava_iphone`) | 35 | 35 |
| **Toplam** | 240 | 250 |

Sürekli klipler: 3 (ITU ARIS).
