# STABIL V1.8 · Rejim değişimi için ön plan

20 Aralık 2026. Yönlendiricinin sonuçları hesaplanmadan önce, başlangıç geçmişlerinin hareketlerine ve kullanılabilir istek sayılarına bakarak aşağıdaki iki sırayı belirledik. Bunlar daha önce incelenmiş veri kümeleridir. Bu çalışma yalnız yapay geçişlere karşı dayanıklılık deneyi sağlar.

| Sıra | İlk koşul | Daha sakin kaynak | Daha hareketli kaynak | Tasarım |
|---|---|---|---|---|
| A | Sakin | legacy, CANOE 21-14-08 ilk 360 | external, 85 km kaydının ilk 360 isteği | 40'ar istek, 9 çift |
| B | Hareketli | fresh, CANOE 20-18-07 ilk 120 | prior, H2OmniX 02, 03, 04 ve 05'in sırasıyla ilk 40, 20, 40 ve 20 isteği | 20'şer istek, 6 çift |

Her istek bir defa kullanılır. Aynı kaynağın pencereleri kayıt sırası korunarak alınır. Ardışık başlangıçlar arasında 50 blok ve kapsanan aralık en fazla 31 bloktur. Sıraların kaynakları birbirinden ayrıdır. Sürekli bir tekne seyri veya bağımsız kör deneme olarak yorumlanamaz. Girdi ölçeği, yönelim ve etiketler değiştirilmeyecek. Koşul isimleri her tekil isteğin bir sınırın altında veya üstünde olduğunu garanti etmez.

## Eşit koşullar

Üç yaklaşım aynı karar dizilerini görür. Her istekte tek başına V1.7, her ek yerinde yönlendiriciyi sıfırlayan V1.8 ve sıra başı dışında sıfırlamayan V1.8 karşılaştırılır. V1.7 ile V1.6 önceki kart tekrarından, sekiz adımla sınırlandırılmış V1.4 ise aynı özgün akış sırasıyla yerel tekrardan alınır. Her alt modelin kalibrasyon geçmişi kaynak içinde korunur. Deneyde sıfırlanan tek durum yönlendiricidir. Ek yerinde sıfırlama, değişim anını dışarıdan bilen bir kontrol grubudur. Otomatik değişim tespiti olarak yorumlanmamalıdır.

Yönlendirici seçimden önce yalnız isteğin son 20 tamamlanmış jiroskop bloğunu alır. O isteğin üç sonucu, tamamlandıktan sonra yalnız sonraki seçimler için kullanılır. Sıra, kaynak adı, geçiş sınıfı ve gelecekteki etiketler giriş olamaz.

## Raporlama

Her sıra için ilk bölüm ayrıca raporlanır. Sonraki geçişler yöndeş kümelerde 1–5, 6–10, 11–20 ve varsa 21–40. istekler olarak gruplanır. Hareket azalması yüzde olarak, ilk harekete göre tüm seçimlerin RMS toplamı üzerinden hesaplanır. Hedefte en fazla 1,50 °/s ve ek beklemede en fazla 900 ms koşullarını birlikte sağlayan olumlu öneriler, hatalı öneriler, geç öneriler ve V1.7'den farklı model seçme sayıları gösterilir. Sonuçlara göre parametre veya kaynak değiştirilmeyecek.
