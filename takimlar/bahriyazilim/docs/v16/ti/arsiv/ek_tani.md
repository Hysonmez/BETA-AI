## Ek tanı · tekli nicemlemenin doyumu

Geliştirme üzerinde dondurulan ×2 tekli adayın 345 geçmişindeki en büyük ham fark emülatörde 6,722645 çıktı. İlk plandaki adaylar ve sonuçları aynen korunuyor. Yalnızca tekli grafikte önceden derlenmiş ×4 adayı ek tanı olarak incelenecek. Bu ek karşılaştırma 345 örnekteki sorun görüldükten sonra seçildi. Üstünlük veya kör doğrulama sonucu olarak kullanılamaz.

İkinci karar deneyi her isteğin kendi sırasını koruyarak tam CNN ve uyarlamalı CNN ile yürütülecek. Mevcut V1.4 hibrit yolu ayrıca denetlenir. Bir sonraki adımda yalnız o ana kadar gelen geçmiş kullanılır. Zaman seçimi, onay ve ikisinin aynı anda eşleştiği istekler ayrı ayrı sayılır. CPU ve TIDL16 kendi geçmiş kararlarının gözlemleriyle güncellenir. CPU ve TIDL16 tekli ×2 ve ×4 sonuçları birbirinden ayrı tutulur. Hiçbir karşılaştırma GRU karar yolunu devreden çıkarmaz.
