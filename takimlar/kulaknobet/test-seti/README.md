# test-seti/

KulakNöbet test verisi (ses; resmî biçimlerden "Diğer" kapsamında, biçim burada açıklanır).

- `siniflar.txt`: modelin çıktı sırası (0 `arka_plan`, 1 `drone`).
- `ornekler/<sinif>/*.wav`: 0,96 s (15.360 örnek), 16 kHz, mono, 16 bit PCM pencereler; birbiriyle örtüşmez.
- `surekli/*.wav` + `surekli/etiketler.csv` (`dosya_adi,baslangic_s,bitis_s,sinif`): olay düzeyi değerlendirme
  (alarm mantığı, saat başı yanlış alarm, tespit gecikmesi). `ornekler/` ile aynı kaynak grubunu paylaşmaz.
- `kaynaklar.csv`: her dosyanın kaynağı, lisansı ve özgün dosyadaki konumu. `atif.md`: atıflar.

Bütün veri eğitimde ve doğrulamada KULLANILMAYAN bölümlerden gelir: şu anki sürümde yalnızca ITU ARIS
`split_interval_disjoint.json` test bölümü (190 pencere: 90 drone, 100 arka plan). DJI Flip test kayıtları ve kendi
salon kayıtlarımız henüz eklenmedi. Konuşma/insan sesi içermez. FSD50K kullanılmaz.

**Geçici sürüm:** kendi kayıtlarımız eklenene kadar yalnızca kamuya açık veriler; `surekli/` klipleri kurgulanmıştır (bkz. `atif.md`).

