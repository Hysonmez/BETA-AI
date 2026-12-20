# Ortak hedefte farklı öneri

İlk geriye dönük denemede 85 km kaydında 20 doğru ve iki yanlış öneri çıktı. Yapay geçiş deneyinde yöntemler aynı anı seçtiği halde V1.7’nin yüksek hareket bekleyerek reddettiği bir hedefin eski ağ tarafından onaylandığını gördük. Kuralı bu gözlemden sonra ekliyoruz. Bu akışlar bağımsız sınama olarak yorumlanmamalı.

Üç aday aynı anda adım adım çalışır. İstek başındaki tercih değişmez. Seçilen alternatif mevcut hedefi önerdiği anda V1.7 de aynı hedefte karar vermiş ve çekimser kalmışsa onay vermeyiz. V1.7 daha ilerideki bir adımda karar verecekse onu beklemeyiz. Hedef seçimi aynı kalır. Bu yüzden hareket azalması değişmez. Seçicinin önceki modelleri değerlendirdiği hafızada her ağın özgün kararı kalır. Her iki seçeneğin dökümünü saklayıp aynı verideki fayda ve kayıpları raporla. Yeni tekneye henüz hiçbir tahmin uygulanmadı.
