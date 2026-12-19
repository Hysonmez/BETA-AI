# V7.5 · Canlı ölçüm planı

Model ve eşikler sabitlendikten sonra aynı O1-11 üzerinde yeni 600 ardışık HDC2010 örneği alacağız. V7.3 ve V7.5 aynı 1 Hz akışı görecek. İlk 10 ölçümle başlayan tahminleri 30 örnek sonra değerlendireceğiz. Birincil ölçüt 561 aynı hedefte sıcaklık MAE farkı. Son ölçüm, nem, olaylar, karşılıksız uyarılar ve uyarı sürelerini de vereceğiz. Son 30 saniyede eksik kalan uyarı pencerelerini ayrıca sayacağız. Sonuçlara göre örnek veya koşu seçmeyeceğiz.

Geliştirme için önceki 1.800 ölçümü ve yedi hatayı inceledik. O kayıttaki değişim bağımsız sınama değildir. Olay tanımı sabit kaldı. Beş örneğin sıcaklık medyanı, 10 saniye önceki medyana göre en az 0,08 °C yükselirse ve son olayın üzerinden 30 saniyeden fazla geçmişse artış kaydedilir. Bu bir sıcaklık hareketidir, gerçek bir tehlike etiketi değildir. Ayrı demo kaydı bu testin parçası değildir.
