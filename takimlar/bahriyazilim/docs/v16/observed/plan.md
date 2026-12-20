# Kayıt kalitesi için ikinci kontrol

H2OmniX’te V1.6’nın uygun 10 seçimden 9’unu diğer iki IMU da doğruluyor. Sonuç bilindiği için deney keşifseldir. Ağ, seçim ve onaylar dondurulmuştur.

Sürekli kaydeden bir alıcıda, istek başına bir ölçüm bloğu saklanabilsin. Bu uygulama ilk uygun görünen hedefi erken onaylamak ile blok tamamlandığında gözlenen hareketi kayda işlemek arasındaki farkı sınar. Komut üretmek, harici bir sensörü tetiklemek veya geçmiş kararları değiştirmek yok. Hedef kapandıktan sonra bir kez gelen IMU1 RMS, seçimin ek bekleme süresi ve istek numarası kullanılabilir. Başka adaya geçiş yok. Gelen ölçümün RMS değeri 1,50 °/s ve bekleme 900 ms sınırlarını sağlıyorsa kayıt işaretlenir. Bağımsız sensör kanalları IMU2 ve IMU3 yalnız puanlamada kullanılır. İkisinin birden sınırı geçmemesi gerekir. Ayrı tekneler veya bağımsız deneyler sayılmazlar.

Aynı sınırlarla hemen al, V1.4 ve V1.6 karşılaştırılır. Kalan ek kontrolde ikinci bir model gerektirmeyen gecikmesiz seçimin gözlem etiketleri ile ön onayın birlikte kullanımı da gösterilir. Uygun kayıt, doğrulanamayan, kaçan, paket tam olarak aynı 100 ms hedefe denk gelen, paket öncesi hareketin de doğruladığı kayıt ve zaman raporlanır. İlk paketin ilk fırsata kıyasla en fazla 900 ms ek gecikmesi aranır. Ölçümün gerçekten doğru olduğu iddia edilmez.
