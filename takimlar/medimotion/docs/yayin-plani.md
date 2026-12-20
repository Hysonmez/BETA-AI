# Yayın ve demo planı — uygulanmadı

## Yayımlanacak içerik

- Yalnız `takimlar/medimotion/` kapsamındaki seçilen kaynak kod, yeni ONNX/checkpoint/TIDL artifacts ve SHA256 listesi.
- Değişmeyen sekiz görüntülük pilot ve etiketleri; özgün kaynak/lisans atıfları.
- README, eğitim/derleme kayıtları ve betikleri, sınıf bazlı karşılaştırma, ham tahmin/etiket/zaman kayıtları, veri örtüşmesi ve sınırlamalar.
- Örnek yol klibi girdidir; yayımlanan demo kaydı yerine geçmez. Büyük ham eğitim arşivleri, SSH erişim bilgileri, bu makinenin .git dizini ve kurulu ortamlar pakete eklenmez.

## Kullanıcının yayın sırasında yapacağı sıra

1. Model/veri hakları ve kişisel veri kontrollerini; forum/üyelik ve gerekiyorsa danışman/onay koşullarını tamamlayın.
2. Ubuntu 22.04 Minimal v2026.1 / EdgeAI 11.0 referans O1'de temiz kopyayı resmî yürütücüyle deneyin; sonuç ve ortam kaydını ekleyin. Bu oturum bunun yerine geçmez.
3. Seçilen sürümle 30–90 saniyelik kesintisiz, kurgusuz canlı kayıt çekin. Kayıtlı yol girdisi, O1 üzerinde canlı TIDL çıkarımı ve SENTETİK IMU ayrımını görünür tutun. Mevcut 3 FPS kaynak, kaynak hızına göre zamanlanan tam kare gösterimini de en fazla 3 FPS ile sınırlar; yüksek FPS kaynakta uçtan uca hız ölçülmediğini belirtin. Gerçek sürüş veya canlı sensör ölçümü yapılmış gibi anlatmayın. Kare ilerleyişini, model kutularını ve gerçek kart çıktısını gösterin; sabit ekran görüntüsü yeterli kanıt değildir.
4. YouTube bağlantısını, seçilen sürüm ve çekim tarihiyle README'ye işleyin. Bu inceleme mevcut videoyu güncel sürüm kanıtı olarak onaylamadı.
5. Hazırlanan yerel commit ve remote'a göre bütün outgoing commit/dosyaları inceleyin; yayımlanacak kapsam yalnız takım klasörünüzdür. Yayın öncesi bu aşamada yalnız yerel commit hazırlanır; push yapılmaz. Outgoing geçmiş yalnız son belge commit'inden ibaret değildir.
6. Şartname v1.3 s.3 uyarınca referans ana repoya PR açın veya mevcut PR'ı kontrol edin; aşağıdaki taslak içerik kullanılabilir. Salt okunur API kontrolünde Emirsw:main için PR bulunmadı. Bu oturum PR açmadı.
7. Fork ve demo bağlantılarını başvuru formuna, resmî son teslim 20 Aralık 2026 23.59 TSİ koşuluyla iletin. Form gönderilmedi.

## PR taslağı

Başlık: `MediMotion: O1 üzerinde yol kusuru tespiti ve açık etiketli IMU demosu`

MediMotion takım klasörünü, üç sınıflı YOLOX Nano Lite AM67A/TIDL modeli, yerel değerlendirme verisi ve çalıştırma belgeleriyle teslim ediyoruz. Ana metrik çukur ve kasis için mAP@0.5'tir. Yeni kasis sürümü aynı kartta ana sürümle karşılaştırıldı; hız kaybı, 666 testindeki kasis gerilemesi ve eğitim/test örtüşmesi raporda açıklanıyor.

Doğrulama: resmî şablon denetimi; mevcut Ubuntu 24.04 / EdgeAI 11.0 kartında ağ yalıtımlı ardışık iki tekrar; sabit pilot, 666 havuzu ve kaynak örtüşmesi azaltılmış 493 tanı alt kümesi. Referans Ubuntu 22.04 temiz kurulum kaydı ve güncel 30–90 saniyelik demo, tamamlandıktan sonra bu taslağa eklenmelidir; yapılmış gibi işaretlenmemelidir.

Bu metin yalnız taslaktır. Yeni PR, paylaşım, gönderim veya mesaj yapılmadı.
