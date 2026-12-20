# V1.8 dış tekne sınaması için önceden belirlenen işlem

Bu plan, ham dosya ve saat kontrolleri sonrasında, bu kayıtta hiçbir model çalıştırılmadan yazıldı.

- Tek grup `novel`, tek kayıt `valkyrie`. STREAM kaydından çatıdaki PC4 kullanılır. Aynı seferin diğer algılayıcıları yeni tekne veya bağımsız sefer sayılmaz.
- İlk örnekten itibaren kesintisiz 100 ms aralıklar kullanılır. Aralıklar soldan kapalı, sağdan açıktır. Son eksik aralık kullanılmaz. Zaman tabanı cihazın 10 kHz sayacıdır. Devir hızı rad/s biriminden °/s birimine çevrilir.
- Her blok, içindeki gerçek örneklerin üç eksende aritmetik ortalaması ve açısal hız normunun kareli ortalamasının kareköküyle özetlenir. Filtreleme, eksen dönüşü, yeniden örnekleme, ara değer üretimi ve tekneye özgü ayar yapılmaz.
- Başlangıçlar sıfırdan itibaren beş saniyede birdir. 31 tam blok gereklidir. Her görevde 20 blok geçmişle başlar, en çok 10 aday bakılır. Aday j için sadece j ile j+19 arasındaki giriş blokları kullanılabilir. Sonuç j+21 bloğuna aittir. Gecikme ilk adayın ve seçilen adayın hedef bloklarındaki son gerçek örnekler arasındaki farktır. Bloklar ancak bitiminde hazırdır. Bu hesap yazılım ve taşıma gecikmesini ölçmez.
- Yinelenen saat, beklenmeyen örnek aralığı, eksik blok, eksen doygunluğu veya uyuşmayan dışa aktarım tüm üretimi durdurur. Bölüm veya görev seçilmez. Durma, manevra ve seyir ayrımı yapılmaz.
- Bu veriyi eğitimde, eşik seçiminde veya rakipleri elemekte kullanmayın. Modeller, karar kuralları ve değerlendirme planı sonuçlara bakılmadan sabitlenmelidir. Aynı kayıttaki çok sayıda görevi bağımsız tekne saymayın.
