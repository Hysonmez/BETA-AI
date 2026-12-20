# Entegrasyon hazırlığı

Bu not kaptan tarafındaki mevcut hattı, ekip çıktısı gelmeden duran işi ve çıktılar geldikten sonraki bağlantıyı ayırır. Fiziksel entegrasyon yapılmadı.

## Tamamlanan kaptan işleri

- Dört mesaj sözleşmesi, sınıf eşlemesi ve sözleşme testleri
- Montaj reçetesi, durum grafiği, MCRA, Recover ve Verify
- Oturum veri denetimi
- O1 ve kenar kapıları. Kart başarısı yazılmaz
- A–D metrikleri ve resmi sonucu kapalı tutan çalıştırıcı
- Merkezi uygulama, temsilî ve üretim ayrımı, canlı operatör ekranı
- Görüntü satırını Observation şemasına çeviren uyarlama
- O1 test listesi, mimari, algoritma sınırı, lisans, uygunluk, teslim ve demo belgeleri

Bu işler kod ve belge olarak durur. V19 jüri kutu değerlendirmesi 20 Aralık 2026'da O1 üzerinde ARM CPU ile çalıştı (`docs/O1_CPU_KAYITLARI.md`). Kamera ile kart ölçümü ve demo videosu yoktur.

## Ekip çıktısından bağımsız hazırlık

- Üretim modu eksik model, kamera, görüntü modülü, karar motoru veya doğrulanmamış reçetede durur.
- `KararBaglanti` ve `GorselBaglanti` boşken kendi hata kodlarını verir.
- `expected.json` karar paketine ve ekrana girmez.
- `degerlendir_v13.sh` kapılar tamamlanmadan resmi sonuç bırakmaz.
- Jüri `requirements.txt` sabit sürümlü çalışma zamanı paketlerini taşır; aarch64 üzerinde NumPy ve `onnxruntime` satırları atlanır. `apt.txt` kurulacak satır içermez.
- Eski kare/daire denemesi arşivlenmez ve V1.3 kanıtı sayılmaz.

## Ekip çıktısı geldikten sonra

- Karar motoru `KararBaglanti.karar` üzerinden bağlanır. DAMA ve ADG bu bağlantının dışında yeniden yazılmaz.
- Görüntü modeli `model/` altına veya SHA256 içeren `indir.txt` satırına konur. Girdi 1×3×320×320 ve beş sınıf sırası ayrıca doğrulanır.
- Gözlem modülü `GorselBaglanti` ile uyarlamaya bağlanır. Kalibrasyon yokken `gap_mm` null kalır.
- Bağımsız sıralı oturum `test-seti/` içine, eğitim görüntüsünden ayrı konur.
- Kapılar geçince `degerlendir.sh` V1.3 çalıştırıcısını çağırır. `sonuc.json` gövdesi D deneyinin Micro F1 değeridir.
- O1 üzerinde TI ortamı açılır, pip ONNX Runtime kurulmaz, ağ kapatılarak aynı kapılar tekrarlanır.
- Demo `docs/DEMO_SCENARIO.md` sırasıyla çekilir. Ölçülmemiş sayı yazılmaz.

## Gerçek engeller

- İzlenen `degerlendir.sh` V19 kutu F1 yazar; V1.3 karar noktası Micro F1 çalıştırıcısına bağlı değildir. `test-seti/` karar noktası için sıralı oturum içermez.
- Karar motoru bağlı değildir. Üretim çağrısı `karar_motoru_yok` ile durur.
- TIDL derlemesi yoktur. O1 jüri koşusu ARM CPU üzerindedir.
- Üretim reçetesi doğrulanmamıştır. E02 toleransı null'dur.
- Bağımsız fiziksel oturum yoktur. Karar noktası Micro F1 ölçülmemiştir. O1 FPS, P95 ve RAM yalnız V19 kutu değerlendirmesi için ölçüldü. Yerel süre satırı `o1_olcumu: 0` taşır ve kart sonucu değildir.
- Demo videosu ve başvuru formu teslim edilmemiştir.
- Ultralytics türev ağırlıkları AGPL-3.0 kapsamındadır; takımın MIT metni bu dosyalara uygulanmaz (`docs/LICENSE_AND_DEPENDENCIES.md`).
- Çalışma ağacında izlenmeyen eski deneme ve kaydedilmemiş dosyalar vardır. Teslim commit'ine alınmazlar.
