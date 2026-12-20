# Ek inceleme protokolü

Bu çalışma V1.1 son kontrolünden sonra tasarlandı. Üretim modelini ve onay eşiğini değiştirmez. Sonuçları görülen kayıtlar üzerinde yapılan geriye dönük duyarlılık analizidir.

1. H2OmniX 01–11 üzerinde her defasında bir seyrin tamamını ayır. Diğer 10 seyirden 1 s aralıkla 900 ms eğitim pencereleri al. Ayrılan seyirde 5 s aralıkla seçim yap. 12 ve 13 numaralı seyirler hiçbir eğitimde kullanılamaz. Önceki ağ dosyasını ve 182 istekli kontrol sonucunu koru.
2. Her kat için ölçekleri, doğrusal modeli ve ağı sıfırdan hesapla. Aynı girdilerle aynı ağın jiroskop kanallarını sıfırlayarak yeniden eğit. Tohum 1100. Ağ yapısı, hedef, kayıp, örnek ağırlığı ve eğitim süresi V1.1 ile aynı. Öğrenilmiş parametreler takım modeline aktarılmayacak.
3. İlk paket, son paket, en düşük yatay hız, en düşük açısal hız, medyana en yakın, doğrusal, jiroskopsuz ağ ve tam ağ. Hedef yatay hızın paket anındaki ortalama referans hatası. Birincil karşılaştırma tam ağ ile en düşük yatay hız. İstek ağırlıklı ve her seyre eşit ağırlıklı sonuçları, seyir başına işareti ve farkları birlikte göster. 10.000 kez tüm seyirleri çiftler halinde yeniden örnekle. Örtüşen eğitim verileri ve tek platform nedeniyle aralıklar betimseldir.
4. Çalışma koşulunu yalnız ölçülen DVL ile belirle. Her pencerenin medyan yatay hızını eğitim pencerelerinin ortanca değerine göre ikiye ayır. Referans hız ile grup belirleme yok. Sonradan eşik veya yöntem değişikliği yok.
5. Sabitlenmiş V1.1 sonuçları ayrıca 12–13 seyirlerinde aynı karşılaştırmayla sunulur. Her kural için aynı gözlenmiş paketler kullanılır. Elde edilen farkların başka teknelere veya geçiş anındaki doğruluğa taşınabildiği ileri sürülmez.
