# STABIL 1.3 deney kararları

Bu, sonuçlarına daha önce bakılmış veride keşif çalışmasıdır. Harici zaman damgası yoktur. V1.0 modelini, resmî betiği ve 1,50 °/s sınırını sabit tutuyoruz. Hiçbir aday otomatik olarak canlı yola geçmez.

## Zaman seçimi

CANOE'nin son dört kesiti ve H2OmniX 01–11. Bir saniye arayla beş başlangıç. 12–13 daha önce görülmüş, ayrı ve en sona ayrılmış kontrol. Tek bir nominal hazırlık bloğu. Her adımda yalnız bitmiş 20 blok. On hedefin tümü kapanınca alternatif kuralların ilk kabulü ve sonucu geçmişe yazılabilir. Tamamlanmayan deneme, kopuk zaman ya da model hatası geçerli karar üretemez.

Mevcut GRU, mevcut pay ile ilk uygun an, karşı tekneden başlangıç alan geçmiş karar maliyeti ile ilk uygun an, aynı yöntemin soğuk başlangıcı ve son gyro vektörü normuna uygulanan basit eşik. İlk uygunda hiç kabul yoksa GRU'nun asıl seçimi yalnız teşhis için kaydedilir. Hazırlık iptali yok. Son 40 tamamlanan istekte pay çarpanları 0, 0,25, 0,50, 0,75, 1, 1,25, 1,5 ve 2. En az 10 onay içinden en fazla %3 yanlış veren en çok doğru öneri, eşitlikte daha büyük pay. Uygun aday yoksa mevcut payla ilk uygun. Hedef deney tercihidir. Güven garantisi yoktur. Karşı teknenin nominal başlangıçtaki tüm geliştirme istekleri yalnız başlangıç çarpanını seçer. Çevrimiçi geçmiş her seferde boş başlar. Öneri, hata, kaçan, gerçek hedef gecikmesi, ortalama hareket, eşit hazırlık için rastgele seyreltmenin beklenen hatası ayrı sayılır. Başlangıç kaymalarını toplu bağımsız kanıt sayma.

Her faz ve geliştirme grubunda hata veya geç onay sayısı artarsa, 06–11 normal başlangıçta doğru sayısı artmazsa ya da CANOE normal hareket azalması 0,5 yüzde puandan fazla gerilerse yeni kuralı reddet. Kısıtları gördükten sonra gevşetme.

## Doppler

Kendi zaman damgasında gerçek paket hatası. Mevcut 11 seyir dışarıda bırakma deneyi. Kıyaslar ilk, son, ortanca, en düşük yatay hız, jiroskop, doğrusal, ağ, aykırı hızı eleyen en yavaş (ortanca mutlak sapmanın 3 katı), hız + 0,5 m × dönüş hızı, düzgün rastgele seçimin beklenen hatası ve erişilemez en iyi seçim. Yatay hız aralığı en fazla 0,05 m/s olan pencereler ayrı. Referans değerleri yalnız değerlendirme içindir. Ağda ve basit kuralda p95, zaman yaşı, hata ve anlaşmazlıklara bak. Yeni sıralama deneyini 01–11 ile sınırla. Beş sabit tohum 1100–1104. Yatay hız bilgisini tamamen çıkaran kontrol. Hız kuralına karşı müdahale farklarını 0, 0,025, 0,05, 0,10 ve 0,20 eşiklerinde yalnız keşif olarak değerlendir. Varsayılanları değiştirme.

## Kart

Aynı derlenmiş ağın gerçek ONNX Runtime düğüm profili. Profilli süreleri performans sayma. ICM-20948 ile ilk ve son SPI çağrısından hazır karara, CPU süresine ve 100 ms aşımına ayrı bak. Sabit kart ve arşiv deneylerini ayır.
