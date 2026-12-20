# Cihaz saati ile dört akışın birlikte oynatılması

Daha önce açılan dört CANOE kesiti, dondurulmuş V1.6 adayı, yeni koruma katmanı. Bu bir zamanlama deneyidir. Yeni eğitim veya bağımsız doğrulama yok. Girişler aynı dosyalardaki jiroskop bloklarıdır. Arada istek yokken de tüm gerçek bloklar akışa dahildir.

Aynı uygulama iş parçacığında her seyrin ayrı kalibrasyonu ve saati var. Kayıtların ilk blokları 0, 25, 50 ve 75 ms farkla başlar. Her kayıt içindeki gerçek zaman farkları ve zaman sırası korunur. Saat, girişin işleme alındığı ana göre geri çekilemez. Zamanı gelmeyen bloğa erişim yok. Her 50 blokta bir istek. Sıra bekleme, hesaplama ve uygulama devri dahil 900 ms sınırı, son bloktan itibaren 20 ms hazırlık denetimi. Kaçan kararlar yeniden çalıştırılmadan raporlanır.

Ana karşılaştırma, 1.032 dondurulmuş seçimle cihazın teslim ettiği seçimlerin zaman ve öneri bayraklarıdır. Bekleme, ulaştırma gecikmesi, iptal, kaçırılan geri bildirim ve sınır üstü öneriler ayrı sayılacak. İlk iki kayıt daha önce tamamlanır. Testin geri kalanında yalnız devam eden iki kayıt kalır. Bir cihazda dört tekneden canlı veri alındığı iddia edilmez.
