# MITO ölçüm zinciri · deneme planı

20 Aralık 2026. Geriye dönük, yerel duyarlılık analizi. Kaynak hareket ve saat özetleri ile V1.4 sonuçları daha önce görüldü. Aşağıdaki karşılaştırmalar dönüşüm çalıştırılmadan önce belirlendi.

**Soru** — Aynı seyri MITO 31’in zaman damgaları ve iki ondalık basamaklı yönelim biçimiyle kaydetseydik STABIL’in önerileri nasıl değişirdi?

- Birincil kontrol, dört CANOE seyrindeki sonraki 859 istek. Ham jiroskop birimleri ve 10’lu örnek blokları V1.4 ile aynı. İkincil kontrol, H2OmniX 01–05’in hareketli 173 isteği. H2OmniX damgaları kümelendiği için burada örnekler nominal 10 ms arayla gelmiş varsayılacak. Bu sonuç fiziksel sensör doğrulaması için kullanılmayacak.
- Dönüşüm sırası, doğrudan jiroskop, MITO zamanlarında yönelimden türev, aynı işlemin 0,01°’ye yuvarlanmış yönelimle tekrarı. Tam çözünürlüklü 100 Hz çalışmada sıfıra yakın hatayı doğrula. Yönelimler Z–Y–X sıralı ve gövde dönüşleri ardışık olacak. Her türev yalnız sağ ucuna ulaşan örneklerden oluşacak.
- 535 geçerli MITO zaman penceresinin her birindeki aralıkları kullan. Seyir sırasına göre dolaş, herkese aynı pencereleri dayatma. İki ek duyarlılık koşulunda eşleştirmeyi yaklaşık üçte bir ve üçte iki havuz boyu kadar kaydır. İlk pencerede önceki jiroskop örneği yoksa tam sıfırdan başlayan bir saat dizisi kullan.
- V1.4 GRU, VesselMargin ve karar kuralları sabit. Her denemede model yalnız kendi girişini ve sonraki istekler için kendi gözlemlediği sonuçları kullanır. Zamanında isabet eşiği 1,50 °/s ve ilk fırsata göre 900 ms. Ana değerlendirme özgün jiroskop hedefleri ve özgün bekleme süreleri üzerinde. Ek kontrol, dönüştürülmüş hedefler üzerinde. İki sayımı karıştırma.
- O1-14’ün kayıtlı V1.4 GRU kararlarıyla ham yolları karşılaştır. Fırsatı bulunan istekleri yanlış an, yüksek ham tahmin, hata payı ve isabet olarak ayır. Değişen zaman ve öneri sayılarını, hareket azalmasını ve sınır ihlallerini seyir bazında ver. Gerçek MITO grubunu referans olarak ayrı göster.
- MITO’nun bilinmeyen üretici filtreleri, referans yönelim hatası ve zaman damgası ölçüm hatası bu denemede yeniden oluşturulmuyor. Birleştirilmiş doğruluk, bağımsız saha başarısı, veri kümeleri arasında kesin nedensellik veya yeni yapay zekâ kazancı iddiası yok. Bu sonuçla model ya da eşik seçilmeyecek.

## İkincil duyarlılık kontrolü

İlk CANOE sonuçları görüldükten sonra ayrı bir keşif sorusu ekledik. Gerçek MITO 31 akışında bir bloğa düşen açısal hızlara eşit ağırlık vermek yerine her örneğin kendi süresini ağırlık olarak kullanmak kararları ne kadar değiştiriyor? Burada da V1.4 GRU ve karar sınırları korunacak. Özgün MITO hedefleri ve zamanla ağırlıklı hedefler ayrı raporlanacak. Bu değerler doğrulanmış mutlak hareket ölçümleri sayılmayacak. Bu kontrolden model veya yöntem seçilmeyecek.
