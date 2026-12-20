# test-seti/

Jüri Heyeti'nin modeli değerlendirmesi için hazırlanan test verisi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), semantik segmentasyon).

- `siniflar.txt`: 6 sınıf, maske değerleriyle aynı sırada (0 düz zemin ... 5 canlı/araç).
- `goruntuler/`: 30 görüntü (`test_001.jpg` ... `test_030.jpg`).
- `maskeler/`: aynı adlı tek kanallı 8-bit PNG maskeler; piksel değeri sınıf numarası, 255 yok sayılır.

Bu görüntüler eğitimde kullanılmamıştır ve TU Graz veri setinden değildir.

**Kaynak:** Görüntüler Aralık 2026'da toplanmıştır. 30 karenin 26'sı, takım üyeleri ve arkadaşları tarafından bina pencere ve balkonlarından tepeye yakın açıyla çekilen fotoğraflardır; gündüz, gece, kar ve hareket bulanıklığı koşullarını kapsar. Kalan 4 kare, bir takım arkadaşının çektiği ve izniyle kullanılan drone videolarından alınmıştır (eğik bakış açısı). Fotoğraflar mobil mesajlaşma uygulamaları üzerinden toplandığı için kayıplı sıkıştırma içerir. Yapay zekâ ile netleştirilmiş ya da iyileştirilmiş görüntü kullanılmamıştır.

**Seçim:** Toplanan yaklaşık 170 fotoğraf ve video karesi bulanıklık, kopya ve bakış açısı açısından elenmiştir. Kalan 135 kareden koşul çeşitliliğini kapsayacak biçimde 30 kare seçilmiş; modelin zorlandığı kareler de bilinçli olarak sete dahil edilmiştir.

**Etiketleme:** Modelin tahmin maskesi ön etiket olarak kullanılmış, ardından her kare piksel düzeyinde elle düzeltilmiştir. Sınıfı kesin olarak belirlenemeyen bölgeler 255 (yok sayılır) olarak bırakılmıştır.
