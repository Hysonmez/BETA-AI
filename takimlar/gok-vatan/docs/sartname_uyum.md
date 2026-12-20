# Şartname maddeleri ve kanıtları

Yollar takım klasörüne (`takimlar/gok-vatan/`) göredir.

| Kural | Karşılığı | Nasıl doğrulanır |
|---|---|---|
| En az bir çevre birimi bağlanır | Raspberry Pi Camera Module 3 (IMX708), MIPI CSI-2; USB (UVC) kamera da desteklenir | `src/plakaoku/camera.py`; README "Donanım düzeneği"; demo videosu |
| Çıkarım tamamen kartta; harici hızlandırıcı, uzak sunucu, bulut yok | İki ağ da kartın C7x çekirdeklerinde (TIDL); kodda ağ üzerinden çıkarım çağrısı yok | `src/plakaoku/runtime.py` yalnız yerel TIDL ya da işlemci oturumu açar; `sonuc.json` → `ek_metrikler.hizlandirici_c7x = 1` |
| Kurulumdan sonra internetsiz çalışma | Bütün model dosyaları repoda; `model/indir.txt` yok | `olcum/calistir.py` `degerlendir.sh`'ı ağ kapalıyken çalıştırır; kartta `basarili` (README "Sonuçlar") |
| Fork + `takimlar/<takim-adi>/` + `sablon/` yapısı; değerlendirme için ana repoya PR (şartname v1.3, md. 4) | `takimlar/gok-vatan/`; fork'tan `t3gemstone/challenge-01`'e PR, değişiklik yalnız bu klasörde | `python3 olcum/kontrol.py --takim gok-vatan` → "uygun"; PR'da ana reponun `takim-kontrolu` iş akışı |
| Proje izinsiz izleme amacıyla tasarlanamaz (md. 8) | İzinli kullanım: operatör yalnız kendi aracının ya da izin aldığı bir aracın plakasını girer. Gizlilik kipinde hedef dışındaki her tespit bulanıklaştırılır, günlüğe ve arayüze yazılmaz. Uygulama görüntü ya da plaka kaydetmez; ham kare kaydı gizlilik kipinde reddedilir. Kip çalışırken arayüzdeki düğmeyle de açılır, yalnız yeniden başlatınca kapanır | README "Gizlilik ve kullanım sınırı"; `src/canli.py --gizli`; `src/tests/test_live.py` (gizlilik kipi testleri) |
| `degerlendir.sh` → `$CIKTI_DIZINI/sonuc.json` | `degerlendir.sh` → `src/degerlendir.py` | `metrik_adi`, `metrik_degeri` zorunlu alanları ve isteğe bağlı `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`, `ornek_sayisi` yazılır |
| Metrik ve gerekçesi README'de | Uçtan uca plaka okuma F1'i | README "Model" → "Başarım metriği ve gerekçesi" |
| Test verisi repoda, standart biçimde; eğitim verisi test setine konmaz | `test-seti/`: nesne tespiti biçimi (YOLO) + `metinler/`; 240 sentetik görüntü | `test-seti/README.md`; görüntüler sabit tohumla `training/test_seti/uret.py`'den bayt bayt yeniden üretilir, eğitimde kullanılmadı |
| Hızlandırıcıda ve işlemcide çalışan kısımlar belirtilir | Düğüm sayılarıyla: dedektör 157/157, okuyucu 305/305 C7x'te | README "Model"; `model/README.md`; `model/*/hazirlik.json` |
| Eğitim verisinin niteliği | Kaynaklar, sayılar, lisanslar | README "Model" → "Eğitim verisi"; README "Takım ve lisans" tablosu |
| Hazır model kullanıldıysa belirtilir | Okuyucu: fast-plate-ocr CCT-XS (MIT); dedektörün başlangıç ağırlığı: Apache-2.0 | README "Model" → "Hazır model kullanıldıysa" |
| Üçüncü taraf lisansları | Tablo | README "Takım ve lisans" |
| Sürümü sabit bağımlılıklar | `requirements.txt` iki paket, sürümler sabit; `apt.txt` boş | `kurulum.sh` model SHA-256 özetlerini `model/SHA256SUMS`'a göre doğrular |
| Kişisel veri yok (md. 8): gerçek plaka, yüz, ad soyad | Test seti ve görseller kurmaca. Arayüzdeki test videosu gerçek bir çekim: iki aracın plakası kare kare kurmaca plakayla değiştirildi, kurum adı bulanıklaştırıldı, kişi yok (`docs/test_videosu.txt`). Üyeler GitHub kullanıcı adıyla | `src/tests/test_repo.py`: yerel yol, e-posta, belirteç ve ikili dosya üst verisi taraması |
| Yapay zekâ araçlarının beyanı | README "Kullanılan yapay zekâ araçları" | — |
| Türkçe belge | README'ler, betik iletileri, kod içi kullanıcı iletileri Türkçe | — |
| Demo videosu: 30–90 sn, tek çekim, kurgusuz, YouTube | README "Demo videosu" | Bağlantı README'de |
| Tekrarlanabilirlik | Modeller hazırlık betiklerinden, test seti üreticisinden bayt bayt aynı çıkar; F1, `tahminler.json`'dan `src/guven_araligi.py` ile yeniden hesaplanır | `training/README.md`; `python src/guven_araligi.py <cikti>/tahminler.json` |

## Sonucu yeniden üretmek

```bash
sudo python3 olcum/calistir.py --takim gok-vatan                    # jüri koşulu: root, internetsiz, C7x
python3 takimlar/gok-vatan/src/guven_araligi.py sonuclar/<tarih-saat>/gok-vatan/cikti/tahminler.json   # F1 ve %95 güven aralığı
```

`hatalar.json` her kaçan ya da yanlış okunan plakayı türüyle (kaçan, okunmadı, reddedildi, yanlış okuma) ve genişliğiyle listeler; `test-seti/kosullar.csv` ile eşleştirilerek hangi koşulda ne olduğu görülebilir.
