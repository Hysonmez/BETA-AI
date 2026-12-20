# STABIL V1.6 · Ardışık CPU denetiminin planı

TIDL16 ×4 tekli grafiği ve V1.4'ün uyarlamalı CNN politikası sabit. İkinci ağ, etiket veya geçmişin gerçekleşmiş hareketi CPU'yu çağırma kararına giremez. Kontrol yalnızca eldeki TIDL çıktısı ile bu istekte henüz seçilebilen hedef sayısını alır. Gerçek politika her yöntem için kendi geçmiş seçimlerinin gözlemleriyle, özgün koduyla güncellenir.

## Gerekçe ve sabitler

Tekli ×2'de görülen doygunluk nedeniyle ×4 seçeneğini sınayacağız. Daha geniş dağılımdaki durum önceden görülmüş 3.286 istekte de raporlanacak. Bu bir keşif çalışması. [Önceki geliştirme karşılaştırmasının](../arsiv/kalibrasyon.csv) ×4 satırında 128 geçmiş için azami ham hareket farkı 0,00319624, logit farkı 0,00919342. Yalnız bu geliştirme farklarını yukarı yuvarlayıp 0,0032 ve 0,0092 kullanıyoruz. Bu sınırlar bağımsız veride garanti vermez. Yarı değişken sayısal eşik ayarlanmayacak.

1. Her zaman CPU ve her zaman TIDL16, iki başvuru noktasıdır.
2. **Kenar** yalnız ilk hareket puanı ile kalanların en küçüğü arasındaki fark mutlak değerce ≤ 0,0064 ise CPU'ya döner. İki tahminin zıt yönde sapabilmesine pay ayrılır. İlk on ağ değeri özgün çözücü gibi 0–16 aralığına kırpılır. Sonda rakip kalmadığında kenar testi uygulanmaz.
3. **Olası öneri** kenara ek olarak, ilk konum seçilecek görünüyorsa ve ilk logit ≥ ln(3) − 0,0092 ise tekrar hesaplar. Özgün politika olasılık sınırı 0,90 ve en çok +0,15 düzeltme ile 0,75 altındaki olasılık öneriye yetmez. CPU logiti, geçmiş etiketler ve uyarlama katsayıları kontrol sırasında erişilebilir değildir.
4. **Seçim öncesi denetim** birincil yöntemdir. İlk hareket puanı rakibinin en küçüğünden en fazla 0,0064 yukarıdaysa veya son konuma geldiysek özgün CPU grafiğinde 30 değeri yeniden hesaplarız. Gerekçe, tahminin kendisinin de sonraki çevrimiçi düzeltmeyi etkilemesidir. Bu kural berrak bekleme adımlarını TIDL'de bırakır ve normalde her istekte en az bir CPU çağrısı yapar.
5. Üç denetim de olası çıkış doygunluğunda (mutlak ham değer ≥ 32) ve ilk hareketin sıfıra kırpılabilecek kadar küçük olduğu durumda CPU kullanır. ×4 çıktıda önceki tanı girdileriyle en küçük gözlenen basamak yaklaşık 0,001206 ve 16 bit işaretli aralık yaklaşık ±39,5. 32 sayısı ihtiyatlı bir tanı sınırıdır. Sıfır tabanını hesaplamak için giriş ölçeğinin alt sınırı 0,2, uyarlama çarpanının alt sınırı exp(−0,27) ve özgün 0,1 ofseti yeterlidir.
6. Politikaların 1,50 °/s, 0,90 olasılık, 900 ms ve 10 aday sınırları korunur. Sonsuz, eksik veya yanlış şekilli girdide çalışma durur. Geri dönüş yalnızca nicemleme belirsizliği içindir.

## Ayrımlar ve kabul

- Ana karşılaştırma önceki 3.286 görev. H2OmniX 01–05 de ilk 173 girdi incelendiği için geriye dönüktür. Yeni tekne kaydı [Zenodo 18390431](../../extra/extra16.md) 1.910 istekte bağımsız ek sınamadır. Bu kaydı V1.6'nın diğer adayları daha önce kullandı. Bu denetimler, CNN kalibrasyonu veya eşik belirleme için kullanılmadı. Daha ileri CANOE kesitleri de aynı seyirlerin ayrı bölümüdür. Hiçbir grup diğerine eklenerek tek puan sunulmaz.
- Tüm gruplarda karar zamanı, öneri durumu ve ikisinin birlikte CPU ile eşleştiği sayılar, doğru ve zamanında öneri, 1,50 üzeri ve geç öneri sayıları ile hareket azalması raporlanır. Görev başına en az bir CPU çağrısı, çağrı başına geri dönüş, düzeltilen ve yeni oluşan karar farkları da sayılır.
- Model ve veri yükleme hariç her adımda özellik, çıkarım, CPU denetimi, çözücü ve karar süresi ölçülür. Sonucun gözlenmesi ayrı ölçülür. Toplam görev süresi, karar başına medyan ve yüzde 95 ile işlemci çağrı sayıları gösterilir. Kullanıcı önerisi için farklı görevleri hazırlayıp toplu çalıştırma yoktur. Yük altında sonuçlar tanıdır. Canlı yol değişikliği için her görevde aynı seçim ve öneri ile aynı iş yükünde düşük gecikme gerekir. Başarısızlıklar da rapora girer.
