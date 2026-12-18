# Teslim kontrol listesi

Son güncelleme: 2026-12-15. **Son teslim: 20 Aralık 2026, 23.59 TSİ** (başvuru formu + resmî repoya PR; sonra
kabul edilmez; organizatör açıklaması, katılımcı WhatsApp grubu, 2026-12-15: başvuru T3 KYS formuyla yapılır, proje fork'tan resmî repoya (t3gemstone/challenge-01) PR açılarak teslim edilir). Her madde [`COMPETITION_COMPLIANCE.md`](COMPETITION_COMPLIANCE.md) satır numarasına (No)
bağlıdır; kabul testi oradadır. Sahip: **Kaptan** = Takım Kaptanı (hesap, form, GitHub ayarları);
**Yazılım** = yazılım ekibi. Engeller: [`BLOCKERS.md`](BLOCKERS.md).

## A. Model ve test seti

- [x] (Yazılım) ADR-0006/0007 kuralıyla final aday seçildi; seçim tablosu yazıldı — No 15
- [x] (Yazılım) `training.package_model` → `model/manifest.json` + `model/tinymotionnet.onnx` — No 15, 16
- [x] (Yazılım) `manifest.sample_rate_hz` = `test-seti/etiketler.csv` `ornekleme_hz` (375) — No 30
- [x] (Yazılım) Test seti seçimden ve model dondurulduktan sonra değerlendirildi (aynı model, iki backend), sonuç ne olursa olsun raporlandı; önceki tek erişim EXPERIMENTS.md erişim kaydında — No 29, ADR-0006
- [x] (Yazılım) `test-seti/` 480 örnek + `etiketler.csv` + `siniflar.txt` + `kaynak_bilgisi.json` commit'te — No 25–28
- [x] (Yazılım) `find takimlar/0rce -size +50M` boş — No 22

## B. TIDL

- [x] (Yazılım) Final ONNX, `11_00_06_00` + `c7x_firmware_version=11_00_00_00` ile derlendi — No 7
- [x] (Yazılım) `emulate_report.json` incelendi; Gemm C7x'te bırakıldı (`--deny-op` yok) — No 8
- [x] (Yazılım) Artefaktlar `model/tidl/`'de; `compile_report.json` → `onnx_sha256` = manifest — No 8, 15
- [x] (Yazılım) [`GEMSTONE_DEPLOYMENT.md`](GEMSTONE_DEPLOYMENT.md) §5 katman dağılımı tablosu rapordan dolduruldu ve README "Model" başlığına işlendi — No 8

## C. Gerçek O1 üzerinde (oturumlar 2026-12-11 ve 2026-12-14; kanıt [`../benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md), [`../benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md))

- [x] (Kaptan) Uzaktan erişim sağlandı; ilk oturum 2026-12-11 (Edge AI paketi oturumda kuruldu, 1 yeniden başlatma) — B1
- [x] (Yazılım) Referans ortam doğrulandı: `TIDLExecutionProvider` listede, numpy 1.26.4 — No 6, B4
- [x] (Yazılım) `sudo python3 olcum/calistir.py --takim 0rce` → `basarili`; `tidl_aktif == 1`;
      `calistirma_sn` 8,81 < 1800 — No 1, 3, 33, 36
- [x] (Yazılım) `live --backend tidl` → kaynak `icm20948-spi`, 374,8 Hz, alarm 0 (25 s); 15 dk testte %2,4
      pencere zaman boşluğu (B11) — No 2, 9, 34, B3
- [x] (Yazılım) `benchmark --backend tidl/cpu` ve `calistir.py` sonuçları README "Sonuçlar" tablosuna, kaynak dosya
      yoluyla yazıldı (ARM64/emülasyon sayıları kart sonucu olarak yazılmadı) — No 9
- [x] (Yazılım) Donanım FIFO okuma kipi uygulandı; isteğe bağlı (`--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE=fifo`), varsayılan `poll` (ADR-0034 KALDI ile geri alındı) — B11
- [x] (Kart) ADR-0034 FIFO varsayılanı kabul protokolü koşuldu (2026-12-18): **KALDI** (A: ADR-0029 kapısı FIFO ile, K3 "sonra" 1 tampon sıfırlaması; B: 30 dk dinlenme GEÇTİ, 0 / 21.093 geçersiz pencere); varsayılan `poll`'a geri alındı (`benchmarks/o1_2026-12-18/`)
- [x] (Yazılım) FIFO kipi kartta doğrulandı (2026-12-14): 240 s TIDL testinde geçersiz pencere 0 (`poll`: %2,4), etkin hız 376,6 Hz; isteğe bağlı kalır; FIFO + öz-test demo çekimlerinde kartta çalıştı, 2026-12-14'te 609, 2026-12-18'de 562 pencerede geçersiz 0 (`benchmarks/o1_2026-12-14/dayaniklilik_fifo/`, `demo_cekim/take_193452.*`, `benchmarks/o1_2026-12-18/demo_cekim/take_171352.*`) — B11
- [x] (Yazılım) Temiz yeniden sertifikalama (2026-12-14): `main`'in temiz klonundan (`ea64bcf`) `calistir.py` → `basarili`, macro F1 0,949904, `tidl_aktif` 1, `commit_disi_degisiklik` false (`benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json`) — No 1, 36

## D. Repo ve dokümantasyon

- [x] (Yazılım) README şablon başlıklarının tamamı Türkçe dolduruldu; yer tutucu kalmadı — No 14, 17–20, 28, 31, 48
- [x] `LICENSE` Copyright satırına takım adı (kişi adı değil) yazıldı — No 13 ("0rce")
- [x] (Yazılım) README'de üçüncü taraf lisans özeti ve [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) bağlantısı — No 14
- [x] (Yazılım) Kişisel veri, ana makine adı, kullanıcı adı, IP taraması temiz (`scripts/arm64/` dahil) — No 37
- [x] (Yazılım) `python3 olcum/kontrol.py --takim 0rce; echo $?` → `0` — No 35
- [x] (Yazılım) `python -m pytest tests -q` geçti (güncel sayı [`TESTING.md`](TESTING.md))
- [x] (Yazılım) Test verisine her erişim [`EXPERIMENTS.md`](EXPERIMENTS.md) erişim kaydında; ham kanıt dizini [`../benchmarks/README.md`](../benchmarks/README.md)
- [x] (Yazılım) README "Değerlendirme ölçütlerine göre kanıt" tablosu: her sayı aynı satırdaki kaynak dosyada birebir geçer (`python3 scripts/check_evidence_map.py` → 0 sorun; `tests/test_evidence_map.py`)
- [x] (Yazılım) Üçüncü taraf veri setleri (UAV-FD, DronePropA; CC BY 4.0) README, [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) ve rapor Kaynakça'sında

## E. Demo videosu (teslim videosu v2: 2026-12-18'de çekildi ve YouTube'a yüklendi; önceki video 2026-12-14 tarihçe)

- [x] (Kaptan) Uzaktan demo kuralı için ek soru gönderildi (2026-12-11); takım kararı: demo uzaktan erişim kartında, videoda açıkça belirtilerek ([`BLOCKERS.md`](BLOCKERS.md) B9)
- [ ] (Kaptan) Forum /t/1049 cevabının tarihli ekran görüntüsü ya da PDF'i `docs/forum_t1049_<tarih>.pdf` olarak eklendi (B9 ve uyum tablosu No 42'deki alıntının repodaki kanıtı; şu an yok)
- [x] (Yazılım) Ekranda uyarımın simüle olduğu yazılı ("öz-test, simüle; kart hareket etmiyor"; kanıt panelinde "SİMÜLE uyarım"; anlatımda da söylenir; `benchmarks/o1_2026-12-18/demo_cekim/take_171352.txt`, `kanit_171331.txt`); organizatör kuralı 2026-12-14: uzaktan erişim kartlarında simüle olduğu belirtilen veri kullanılabilir — B9
- [ ] (Kaptan) Video açıklamasına: "Organizatörün uzaktan erişim kartında çekildi (/t/1049); uyarım sensör öz-testidir (simüle), mekanik arıza değildir"
- [x] (Yazılım) Uzaktan kartta `scripts/board_day.sh` çalıştı; `selftest.json` öz-test tepkisi gürültünün yüzlerce
      katı (ivme ~437–533 mg), yedek gerekmedi; TIDL + öz-test provası geçti — [`DEMO_GUIDE.md`](DEMO_GUIDE.md) §0
- [x] (Yazılım) v2: tek kesintisiz çekim, 75 s (74,6 s), gerçek O1 (uzaktan erişim kartı, ekran kaydı; kart fiziksel olarak görünmez),
      `sudo TINY_AERO_IMU_READ_MODE=fifo bash scripts/demo_remote.sh --prepare` + `--show --auto-stimulus --kanit`; kanıt paneli
      `denetim: TAMAM`, arka uç TIDL, kaynak `icm20948-spi+selftest`, okuma kipi `fifo`, 562 pencerede geçersiz 0, cihaz anomalisi
      öz-test açıldıktan 0,28 s sonra (2026-12-18, `take_171352.*`; `benchmarks/o1_2026-12-18/demo_cekim/`); yalnızca anlatımdan
      sonraki sessiz kuyruk kırpıldı, anlatım ve altyazı sonradan eklendi — No 42, 43
- [x] (Kaptan) v2 YouTube'a liste dışı yüklendi (https://youtu.be/hIH9HSZU5as); bağlantı README "Demo videosu" başlığında — No 42.
      Önceki video (2026-12-14, 64 s, yayından kaldırıldı; `take_193452.*`) yalnızca tarihçe

## F. GitHub ve teslim

- [ ] (Yazılım) `tiny-aero/dev` → `main` birleştirildi; `git ls-remote origin main` = teslim commit'i — No 24, B7 (2026-12-13: `main` = `tiny-aero/dev` = `dd5a7b9`; son gün yeniden kontrol)
- [x] (Kaptan) Fork'ta **Actions** etkinleştirildi (2026-12-13: etkin) ve son push'ta "Takım klasörü kontrolü" yeşil: 2026-12-15'te `main` ve `tiny-aero/dev` push'larında `completed success` (commit `c687313`; `gh run list`). Sonraki her push'ta yeniden bakılır — No 23, B8
- [x] (Kaptan) Fork **public**: `gh repo view --json visibility -q .visibility` → `PUBLIC` (2026-12-13) — No 12
- [ ] (Kaptan) Değişiklikler yalnızca `takimlar/0rce/` altında — No 11
- [x] (Kaptan) Tüm üyeler T3 Gemstone Forum üyesi; profil bağlantıları hazır: tek üye olan kaptanın profili https://community.t3gemstone.org/u/sametyilmaztemel/ , başvuru formunda verildi (kaptan beyanı) — No 45
- [x] (Kaptan) Takım yapısı, kaptan, gerekiyorsa veli onayı / danışman: bireysel takım, kaptan ve tek üye sametyilmaztemel; kaptan 18 yaşından büyük, lise takımı değil, veli onayı ve danışman gerekmez (kaptan beyanı) — No 46, 47
- [x] (Kaptan) **Başvuru formu** (T3 KYS: takım, proje başlığı, kaptan GitHub adresi, onaylar) gönderildi — No 44, B6
- [ ] (Kaptan) **Fork'tan `t3gemstone/challenge-01` `main`'ine PR** açıldı (yalnızca `takimlar/0rce/`; PR açıklamasında video bağlantısı); PR'daki "Takım klasörü kontrolü" yeşil; **20 Aralık 2026 23.59 TSİ'den önce** — No 44
