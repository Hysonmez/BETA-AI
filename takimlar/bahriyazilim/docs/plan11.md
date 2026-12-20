# STABIL 1.1 · Doğrulama planı

20 Aralık 2026. Bağımsız zaman damgası yok. 12–13 dosyaları alınmadan önce değerlendirme kodunun ve modelin SHA-256 özetleri kaydedildi.

## Kapsam ve ölçütler

- DMIAN H2OmniX 06–09 eğitim ve TIDL kalibrasyonu, 10–11 geliştirme. 01–05 önceki çalışmada görüldü. 12–13 bu çalışmada hiç görülmemiş, aynı teknedeki iki farklı seyir. Veri sağlayıcının val bölümü ekip için ayrılmış son kontroldür. Başka bir tekneye genelleme iddiası yok.
- Her 5 saniyede, ilk IMU kaydından 2 saniye sonra başlayan 900 ms pencereler. Doğal hızda gelen DVL paketleri ve son 10 jiroskop örneği kullanılır. Zaman, konum ve referans verisi model girdisi olamaz. 1–16 paket, geçerli IMU ve karşılaştırılan tüm adaylara en fazla 200 ms aralıklı referans gerekir. Eksikler ayrıca sayılır. Önce seçim, ardından referans kontrolü.
- Birincil ölçü, seçilen gerçek DVL paketinin yatay hız vektörü ile aynı ana enterpole edilen referansın Öklid uzaklığıdır. Tüm ortak isteklerde ortalama hata ilk pakete göre azalsın, iki seyirde de işaret olumlu olsun. Hedef en az %10 birleşik azalma. Mümkünse 5 istekli dairesel bloklar, her seyir içinde 5.000 tekrar ile %95 aralık sıfırın üstünde olsun. İki seyrin dışına güven aralığı genişletilmez.
- Diğer kıyaslar son paket, en düşük jiroskop RMS, en düşük yatay hız, yatay medyana en yakın paket ve aynı girdilerle eğitilmiş doğrusal model. Basit yöntemlerin en iyisinden üstünlük ancak eşleşmiş sonuç desteklerse yazılır. Bekleme bedeli ve örnek yaşı ayrıca verilir.
- Sürekli IMU kaydı için ilk uygun tamamlanmış bloğu koru. 1,5 °/s, ilk uygun zaman penceresinin tamamlanmasından en fazla 900 ms, en fazla 10 blok. Eski GRU ön onaylarını ayrı tut. Saklanan örnekleri ikinci ve üçüncü IMU ile denetle. Birinci IMU ile seçilen örnek o sensörle tekrar sınanarak doğruluk iddiası üretilmez.
- CPU ana karşılaştırma. TIDL16 ilk aday, TIDL8 ek karşılaştırma. Ölçütler her pakette ham puan farkı, seçimin değişmesi ve hata. Hedef TIDL16 seçim farkı %1'den küçük, ortalama hata kötüleşmesi %1'in altında. Kart hızında aynı model, aynı giriş, aynı hazırlık ve bağımsız çağrıların karşılaştırması gereklidir. Emülatör süresi donanım sonucu sayılmaz.
- Son kontrol sonrası model veya eşik seçimi yapılmaz. DVL arşiv seçimi ile önceden verilen IMU tavsiyesi topluca tek bir yüzdeye dönüştürülmez. Gerçek cihazı tetikleyen komut yok.
