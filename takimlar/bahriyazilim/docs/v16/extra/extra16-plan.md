# STABIL V1.6 · Ek seyir hazırlama planı

20 Aralık 2026. Sonuç hesabı ve model denemesi öncesinde kaydedildi. Kayıt, daha önceki dört veri kümesinden ayrı bir yayın. Tamamen yeni bir tekne tasarımını belgelemek için kaynağın gövde bilgisi yetersiz.

- Kaynak seçimi gerçek yüzey seyri, açık lisans, ayrı üç eksenli jiroskop dosyası, açık birim ve örnekleme bilgisi ölçütlerine dayandı. [Zenodo 18390431](https://doi.org/10.5281/zenodo.18390431) kaydında yalnız yayın üst verisi, açıklama belgesi ve jiroskop dosyası kullanılacak.
- 40 Hz nominal örnekleme. Dört ardışık ölçüm bir 100 ms bloğu oluşturacak. Başlangıç ilk satır, istek aralığı 50 blok. Tamamlanmayan son kesit dışında hareket veya sonuç temelli eleme yapılmayacak. Kaynak, biçim veya sonluluk denetimi geçmezse üretim duracak.
- Her istekte 20 geçmiş bloğu, bir hazırlık bloğu ve 10 hedef var. Süreyi uzatma kararı verilirse geçmişe yeni bir tamamlanmış blok eklenecek. İstek başında henüz kullanılabilir olmayan dokuz blok ilk adımda modele verilemez.
- Üretim kodu yalnız biçim, süre düzeni ve kaynak bütünlüğünü doğrular. Hiçbir modele erişmez, hareket düzeyi veya uygunluk özeti çıkarmaz. İlk değerlendirmeden önce tahmincileri, karar kurallarını, karşılaştırma ölçütlerini ve sürümlerini ayrıca sabitleyin.
