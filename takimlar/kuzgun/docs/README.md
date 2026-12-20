# docs/

Ölçüm ve deneylerin ham kanıtları. Ana README'deki her sayının kaynağı buradadır.

| Dosya | İçerik |
|---|---|
| `kart_olcumu_20261219/` | **referans ölçüm** (README'deki hız tablosu): o1-10, paket kurulu referans ortam, commit `e134d7f`. Ayrıca ortam ve paket sürümleri, `sudo su` biçiminin sonucu, IMU ve C7x denemeleri, canlı demoda A53 yükü |
| `son_deneme_20261220/` | **teslimden önceki son deneme**: o1-10, şartnamedeki adımlarla kurulan boş kart, README'deki komutlarla yeni klon, commit `17209db`; resmî aracın çıktısı ve ortam |
| `cekim_20261219/` | demo videosunun çekimi (o1-03, paket kurulu, commit `54c4e36`): çekimden hemen önceki resmî ölçüm (videonun kapanış özetindeki), ortam, `demo.sh` provası (ekran ve zamanlama) ve çekim koşusunun adım günlüğü |
| `kart_olcumu_20261218/` | önceki resmî ölçüm (o1-03, kullanıcı alanı kopyası, `b7c0177`): `sonuc.json`, `durum.json`, `calistirma.log`, `kurulum.log`, `tahminler.csv`, `ozet.csv` |
| `kayitlar/` | kartın gürültü kayıtları (A, C, D, E) ve SHA-256 özetleri; B, `test-seti/surekli/` altında |
| `egitim_model2/` | teslimdeki modelin (model 2) eğitim günlüğü, eşik taraması ve önceki kalibrasyonun TIDL karşılaştırması |
| `kor_olcum_20261218.json` | C ve D kör kayıtlarının taraması (CPU, sabit 0.5 s ızgara) |
| `kor_sinama_E_20261218.json` | E kör kaydının taraması |
| `kor_tidl_20261219/` | C, D, E kör kayıtlarının C7x'te (`--saglayici tidl`) yeniden taranması, o1-10 referans ortamı |
| `zamanlama_duyarliligi_20261218.json` | adım ızgarasının 10 başlangıcıyla tarama |
| `canli_zamanlama_20261218.json` | canlı demonun eski adım zamanlamasının taklidi |
| `akis_uyari_20261218.json` | canlı akışta uyarı süresi (240 deprem) |
| `hn_sinama_20261218.json` | gerçek ivmeölçer (INSTANCE HN) sınaması |
| `surekli_model2_A.json`, `tutarlilik_model2_dev.json` | kaydırma deneyi için model 2 tabanı (A kaydı, geliştirme bölümü) |
| `kaydirma_deneyi_20261218/` | kaydırmaya dayanıklı iki adayın tüm ölçüt sonuçları (reddedildi) |
| `on_kayit_push_saatleri.json` | dala yapılan push'ların GitHub saatleri; ön kayıtların veriden önce gönderildiğini gösterir |
| `model1_test_sonuc.json` | ezberleyen ilk modelin test sonucu |
| `tidl_runtimes.svg` | TIDL derleyicisinin çizgesi: ağın 39 düğümünün tamamı tek alt grafta, yani C7x/MMA'da; CPU'ya düşen düğüm yok |

- `model1_test_sonuc.json` içindeki `sta_lta_*` alanları, `019eebc`'deki STA/LTA düzeltmesinden önceki kodla üretildi; karşılaştırmada kullanılmamalı. Geçerli STA/LTA sonucu ana README'de (P F1 0.561).
- Uzaktan erişim kartı kullanıldığı için düzenek fotoğrafı yoktur.
- Repoda kişisel veri ya da kişiyi tanımlayabilecek bilgi bulunmaz (şartname md. 8).
