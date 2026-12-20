# Geliştirme yolu: karar günlüğü

Bu belge, 21.11–16.12.2026 arasında sorulan soruları, denenenleri, ölçülen sonuçları ve verilen kararları
sırasıyla listeler. Bırakılan yollar ve olumsuz sonuçlar da buradadır. Güncel sonuçlar için [README](../README.md).

Okuma notları:

- mAP her yerde mAP@0.5'tir. "Test seti" teslimdeki 483 görüntüdür. "Kartta" T3 Gemstone O1 üzerinde ölçüm demektir;
  "Mac" yazanlar eğitim bilgisayarında kayan noktalı ölçümdür.
- Kuş alarmı: drone'suz kendi kuş videolarımızdan 955 karede, en az bir tespiti eşiğin üstünde olan kare oranı.
- Bölüm 1'deki ölçümler Mac'tedir. 28.11'e kadarki eğitim ve kart ölçümleri YOLOX-nano-lite iledir. Teslim modeli (YOLOX-s-lite QAT) 30.11'de seçildi.
- "Anti-UAV" Anti-UAV300 RGB test dizileridir. Anti-UAV eğitim dizilerini görmemiş modeller için "görülmemiş kamera" ölçüsüdür.

## 1. Veri ve eğitim stratejisi

| Tarih | Soru | Denenen | Ölçülen | Karar |
|---|---|---|---|---|
| 21–22.11 | Tek veri seti yeter mi? | FRED, DUT, Halmstad ayrı ayrı eğitildi (40 tur), çapraz ölçüldü | FRED val / DUT test / Halmstad val: FRED modeli 0,313 / 0,004 / 0,349; DUT modeli 0,017 / 0,861 / 0,005; Halmstad modeli 0,006 / 0,017 / 0,843 | Her model yalnız kendi kamerasında iyi. Birleşik eğitim gerekli |
| 22.11 | Hangi birleşim görülmemiş kamerada genelliyor? | 4 birleşim, Anti-UAV'da ölçüm | Üçü birlikte 0,399; DUT + Halmstad 0,699; FRED + DUT 0,571; FRED + Halmstad 0,000 | FRED eğitimden çıkarıldı. Genelleme DUT'tan geliyor. Temel: DUT + Halmstad |
| 23.11 | Dengeli ve uzun eğitim FRED'li modeli düzeltir mi? | FRED + DUT×3 + Halmstad×2, 52 tur | Anti-UAV 0,399 → 0,547; DUT 0,836 → 0,899 | Reddedildi (0,699'un altında) |
| 23.11 | Negatif örnek yanlış alarmı düşürür mü? | Temel tarif + 1350 AOT parçası (kuş, uçak, helikopter) + 257 drone'suz ofis karesi | AOT kuş alarmı %21 → %0; ışıklı ofis sahnesi 123 → 0 alarmlı kare (317 karede). Anti-UAV 0,699 → 0,577 | Reddedildi. Ölçüt eğitimden önce konmuştu: Anti-UAV düşerse temel kalır. Olası neden (doğrulanmadı): uzak drone da gökyüzünde küçük gri nokta |
| 24.11 | Negatifler ayrı ayrı ne yapıyor? | (a) yalnız ofis negatifi (b) Anti-UAV eğitim dizilerinin yarısı | (a) ışıklı sahne 123 → 0, Anti-UAV 0,608, Halmstad 0,859 → 0,796. (b) Anti-UAV 0,941, ışıklı sahne 260 / 317 alarmlı kare, AOT kuş %28 | Tek başına ikisi de alınmadı. Takas görüldü: uzak küçük drone duyarlılığı arttıkça küçük parlak nokta alarmı artıyor |
| 24.11 | Açık veriyle eğitilen modeller Neo'yu görüyor mu? | Kendi Neo test kaydı (83 kare) | Temel model 0,467; FRED'li dengeli model 0,007 | Kendi Neo verisi şart |
| 24.11 | Neo kayıtları otomatik etiketlenebilir mi? | Hareketle doğrulanan otomatik etiket + elle denetim | Kameranın oynadığı ya da kadraja başka hareketli nesne giren kayıtlarda etiketler kullanılamadı; bir kayıt tümüyle dışarıda kaldı | Yalnız sabit kameralı kayıtlar: 488 eğitim karesi. Ayrı bir kaydın son bölümü (83 kare) test |
| 24.11 | Neo ince ayarı ne kazandırır, ne götürür? | Temelden 15 tur: + 488 Neo karesi ×3 + 1864 kes-yapıştır kare + ofis ×2 | Neo 0,467 → 0,957; AOT kuş %21 → %6; Anti-UAV 0,699 → 0,610 | Kısmi. Anti-UAV düşüşü 0,05 sınırını aştı |
| 24–25.11 | Anti-UAV kaybı öğrenme hızından mı, veriden mi? | İnce ayarlar: lr 0,004 ve 0,001, Anti-UAV yarısıyla ve onsuz | Anti-UAV'sız: lr 0,004 ile 0,610, lr 0,001 ile 0,555. Anti-UAV'lı: lr 0,004 ile Neo 0,967 / Anti-UAV 0,936, lr 0,001 ile 0,968 / 0,924 | "Yüksek lr unutturuyor" hipotezi yanlış çıktı; kayıp veriden. Seçilen karışım: DUT + Halmstad + Neo + kes-yapıştır + ofis + Anti-UAV yarısı. Bu modeller için Anti-UAV artık görülmemiş kamera değil |
| 26.11 | Lisansı şüpheli kareler çıkarılırsa doğruluk düşer mi? | Halmstad'da internet kaynaklı 49 video (7256 → 5977 kare) ve DUT'ta standart dışı boyutlu kareler (5200 → 5027) çıkarıldı, zincir yeniden eğitildi | Neo 0,967 → 0,958; Anti-UAV 0,936 → 0,935; DUT 0,815 → 0,837; AOT kuş %12 → %9. İnce ayardan önceki ara model Neo'da 0,058 | Temiz veriyle eğitilen model alındı (ölçüt: düşüş < 0,05) |
| 26–27.11 | Sahadan toplanan yanlış alarmlar negatif olarak eklenirse? | Araç içinden gökyüzü kaydından 764 drone'suz kare ×2 ile ince ayar | Neo 0,9582 → 0,9576; Anti-UAV 0,9350 → 0,9351; DUT 0,8365 → 0,8326. Kuş alarmı %28,3 → %31,2 | Reddedildi. Ek bulgu: o kayıtta eşik üstü 3839 karenin 3769'u (%98) camdaki sabit bir lekeydi. Çekim cam arkasından yapılmaz |
| 26.11 | Daha büyük model 30 kare/sn'ye yetişir mi? | Eğitimsiz ağlar, 16 bit, iki C7x, kartta | nano 640: 34,7; nano 960: 15,0; tiny 640: 20,3; s 640: 12,4 kare/sn | O gün nano kaldı. s-lite ancak 8 bitte mümkün (bölüm 2) |
| 28–29.11 | s-lite nano'dan doğru mu? | Aynı veri ve tarifle s-lite; Mac | Test seti: nano 0,9175, s-lite 0,9194 (berabere). DUT 0,837 → 0,900; Neo 0,958 → 0,915; kuş alarmı %28,3 → %16,2 | Kayan noktada toplam mAP kazancı yok. Kazanç DUT'ta ve kuş alarmında. Niceleme çalışmasına geçildi |
| 29.11 | m-lite daha da iyi mi? | Aynı tarifle m-lite; Mac | Neo 0,861; Anti-UAV 0,933; DUT 0,906 (s-lite: 0,915 / 0,935 / 0,900) | Reddedildi: DUT +0,006, Neo −0,054 |
| 29.11 | (Eğitim hatası) | m-lite ilk denemesi, yığın boyutu 32 | Bellek yetmedi ama süreç çökmedi; adımlar sessizce başarısız oldu, kayıp ~15'te takılı kaldı | Hata günlükten yakalanıp yığın boyutu 24 ile yeniden eğitildi. Betik artık bellek hatasını günlükte arıyor |
| 04.12 | Daha büyük giriş (736, 800 px) kazandırır mı? | QAT modeli eğitimsiz, test setinde; Mac | 736 px: 0,9473 (+0,008); 800 px: 0,9370 | Alınmadı. Boyut test setinde seçilmiş olurdu; doğrulama setlerinde seçim yapılmadı |

## 2. Niceleme ve TIDL derleme

Araç: TI edgeai-tidl-tools 11_00_06_00 (GitHub Actions, x86). 21–22.11 satırları derleyicinin bilgisayardaki taklidinde
ölçüldü (kart 25.11'de geldi). 26.11'den sonraki satırlar kartta, test setinde, iki C7x ile ölçüldü.

| Tarih | Soru | Denenen | Ölçülen | Karar |
|---|---|---|---|---|
| 21.11 | YOLOX olduğu gibi derlenir mi? | SPP'deki 5×5 ve üstü maxpool | TIDL desteklemiyor | Art arda 3×3 maxpool (eşdeğer) |
| 22.11 | Tek birleşik çıkış 8 bitte çalışır mı? | Kutu ve skor tek tensörde | Ana işlemcide 18 tespit, TIDL'de 2 | 9 ayrı çıkış |
| 22.11 | Sigmoid modelde kalabilir mi? | Sigmoid'li 9 çıkış | Kalibrasyon takıldı (40 ve 90 dk sınırı; sigmoid'siz 8 dk) | Sigmoid ana işlemcide |
| 22.11 | Yalnız çıkışlar 16 bit yeter mi? | 8 bit / çıkışlar 16 bit / tamamı 16 bit | Korunan tespit: 10 / 18, 10 / 18, 18 / 18 | Kayıp gövdede. nano tamamı 16 bit |
| 25.11 | İki C7x ne kazandırır? | `inference_mode=2`, nano 16 bit (83 karelik Neo seti) | 28,9 → 34,7 kare/sn, mAP aynı. 8 bit: 40,9 kare/sn ama mAP 0,967 → 0,890 | 16 bit, iki C7x |
| 25.11 | Çıkarım süresi nereye gidiyor? | TIDL'in kendi zaman ölçümü (nano 16 bit, tek C7x) | Giriş kopyası 6,2 ms + C7x 18,3 ms + çıkış 0,4 ms | Giriş kopyası için uint8 giriş fikri (29.11'de yapıldı) |
| 25.11 | Otomatik karma hassasiyet? | `mixed_precision_factor` 1,2 ve 1,5 | TI aracı kalibrasyonda çöktü | Karma gerekirse katman adlarıyla elle |
| 26.11 | TI'ın sapma kalibrasyonu (`accuracy_level=1`)? | Aynı model iki ayarla | 0,910 → 0,878 (DUT 0,849 → 0,798) | `accuracy_level=0` |
| 29.11 | s-lite 8 bitte kullanılabilir mi? | Düz 8 bit; elle karma (kök + dark2 + başlık 16 bit) | 8 bit 0,8801 / 30,6 kare/sn; karma 0,9333 / 18,8; nano 16 bit 0,9096 / 34,5 | Karma s-lite o günün teslim modeli oldu (doğru ama yavaş) |
| 29.11 | nano'da karma hız kazandırır mı? | İki karma düzeni | 0,8984 / 38,5 ve 0,9042 / 38,1 (tam 16 bit 0,9096 / 34,5) | Reddedildi |
| 29.11 | Giriş uint8 olursa? | ONNX girişine Cast; programlar bayt verir | nano 34,5 → 40,9 kare/sn, mAP aynı; giriş kopyası 6,1 → 1,7 ms. Karma s-lite 0,9333 / 18,8 → 0,9349 / 20,4 | Alındı |
| 29.11 | Eğitimsiz 8 bit iyileştirme (kanal başına niceleme + kırpma, `accuracy_level=9`)? | s-lite ve nano | s-lite 0,9001 / 35,1 (düz 0,880). nano'da çıktı bozuk | Reddedildi. s-lite için QAT gerekli |
| 29.11 | Yalnız aktivasyon kırpma? | s-lite 8 bit ve karma | 8 bit 0,9001 (değişmedi); karma 0,9258 (0,9349'un altında) | Reddedildi |
| 29.11 | Karmada dark2 8 bit kalabilir mi? | Kök + başlık 16 bit | 0,9301 / 21,9 kare/sn | Reddedildi (−0,005 karşılığı +1,5 kare/sn) |
| 29.11 | Test anında yatay ayna (TTA)? | Rust programında | nano 0,9134 → 0,9162, 39,4 → 18,6 kare/sn. Karma s-lite 0,9357 → 0,9339, 18,5 → 9,6 | Reddedildi, kod geri alındı |
| 29.11 | TIDL önceden nicelenmiş (QDQ) modeli kabul ediyor mu? | 6 adımlık deneme modeli | 449 / 449 düğüm C7x'te, çıkarım 21,8 ms, ama mAP 0 | İki hata bulundu: çıkış evrişimleri asimetrik nicelenmişti (TIDL simetrik okur); dışa aktarmada ağırlık ölçeği boş gözlemciden hesaplanıyordu. Düzeltince aynı deneme modeli 0,7787 / 35,1 |
| 29–30.11 | QAT (6 tur) karmayı geçer mi? | s-lite QAT v1 | Kartta 0,8899 / 35,2. Aynı model Mac'te ONNX Runtime ile 0,9296 | Reddedildi. Teşhis: kayıp eğitimde değil, kartın modeli okumasında |
| 30.11 | Kart neden farklı okuyor? | (a) kod: birleştirme, maxpool ve büyütme katmanlarının ortak ölçeği 13 noktada ayrılmıştı (b) `quantization_scale_type=4` | Yalnız (b): 0,9234. Yalnız (a): 0,8776. İkisi birlikte: 0,9350 / 35,1 | İkisi birlikte gerekli. Karma ile aynı doğruluk, 1,7 kat hız |
| 30.11 | Çıkış kalibrasyonu 48 görüntüyle ya da çıkışlar 16 bit? | Aynı model | 0,9292 ve 0,9270 (0,9350'ye karşı) | Alınmadı |
| 30.11 | 12 turluk QAT'ta hangi tur? | Doğrulamada en iyi tur (1) ve son tur (12) | Tur 1: 0,9338, kuş alarmı %12,9. Tur 12: 0,9392, kuş alarmı %17,9; sınıflandırıcıyla %12,9 (Rust programıyla; Ada programıyla %19,0 → %14,0, README tablosu) | Tur 12 + sınıflandırıcı. Doğrulama ortalaması test sırasını göstermedi; bu seçimde test seti kullanıldı (README'de açıklık notu) |
| 30.11 | Ön işleme doğrudan bayt yazarsa? | Ada'da kanıtlı bayt çıktılı ön işleme | 35,3 → 39,9 kare/sn, mAP aynı. Kanıtlanan koşul 1310 → 1421 (04.12 doğrulama kapılarıyla 1497) | Alındı |
| 30.11 | Aynı QAT modeli tek C7x için derlenirse? | Tek çekirdek derlemesi | Çıktı bozuk (güven değeri sabit) | Kullanılmıyor |
| 29.11 | Derleme yerel makinede yapılabilir mi? | AVX2'siz bir x86 makinede TI araçları | Sabit nokta kalibrasyonu geçersiz komut hatasıyla düştü | Derleme GitHub Actions'ta kaldı |

## 3. Kuş ve yanlış alarm

| Tarih | Soru | Denenen | Ölçülen | Karar |
|---|---|---|---|---|
| 22.11 | Kuşu drone sanma ne kadar? | Kendi kuş videolarımız, 4 model; Mac | %9,2 ile %28,2 arası. Tetikleyen çoğunlukla gerçek güvercinler (güven 0,64–0,72) | Bu set eğitime hiç girmedi, sabit ölçü oldu |
| 23.11 | Başka uçan cisimler? | AOT test parçaları, nesnenin üstünde alarm (eşik 0,3 / 0,5) | Temel model: kuş %21 / %14, uçak %30 / %25, helikopter %25 / %17 | Sorun büyük. Negatif örnek denemeleri bölüm 1'de; ikisi de reddedildi |
| 23–24.11 | Sabit nesnelere kilitlenme? | Drone'suz ofis kayıtları ve ilk Neo kaydı | Işıklı gösterge olan sahnede karelerin %51'inde alarm; boş odada 0. Neo kaydında izleyici duvardaki çiviye yapıştı | Kıpırdamazlık süzgeci: 4 sn boyunca 2 px'ten az oynayan kilit bırakılır, yeri yasaklanır. Çiviye kilitli kare 883 → 61, Neo'ya kilitli kare 331 → 490 |
| 29.11 | Yasaklı yerler kalıcı olmalı mı? | Uzun çalışma incelemesi | Yasak listesi hiç boşalmıyordu; havada asılı gerçek drone'un yeri de kör kalabilirdi | Yasak 30 sn sonra kalkar; skoru ≥ 0,5 olan tespit yasaklanmaz |
| 29.11 | İkinci aşama sınıflandırıcı işe yarar mı? | 48×48 kırpma, drone / kuş / diğer; Mac | Test seti 0,9194 → 0,9171. Kuş alarmı %16,2 → %8,2 (eşik 0,3), %5,3 → %2,5 (eşik 0,5) | Aday |
| 29.11 | Sınıflandırıcı nerede çalışsın? | Ana işlemci (tract); yarım genişlikte ağ; C7x'te ikinci TIDL-RT oturumu | Ana işlemci: 0,9336 / 17,4 kare/sn (+7,1 ms). Yarım genişlik: 0,9291. C7x: 0,9335 / 19,1 (+1,95 ms) | C7x, tam genişlik |
| 30.11 | Mac'teki kuş ölçümü kartı gösteriyor mu? | Aynı model Mac'te ve kartta | Karma s-lite: Mac %16,2, kart %25,0 | Göstermiyor. Kuş alarmı kartta ölçülür |
| 30.11 | Sınıflandırıcı teslime girsin mi? | Test seti ve kuş seti, kartta | mAP −0,0025; 40 → 32 kare/sn; kuş alarmı %19,0 → %14,0 (eşik 0,3) | Girdi. Test seti yalnız drone içerdiği için mAP yararı değil maliyeti gösterir |
| 04.12 | Zaman içinde doğrulama kuşu eler mi? | 3 kapı: görünüm, süreklilik, kanat çırpma. Eşikler Halmstad doğrulama videolarında (10 kuş, 23 drone) seçildi | Ayarda kullanılmayan veri, Mac: kuş videolarında kilitli %20,7 → onaylı %0,6; Halmstad uzun videoda kilitli %94,3 → onaylı %82,5 | Canlı kipe alındı |
| 04.12 | Kartta aynı mı? | Aynı videolar, canlı hat | Halmstad: 30,0 kare/sn, kilitli %96,1, onaylı %82,2. Kuş: kilitli %22,2 → onaylı %1,7; %20,7 → %1,9. Sınıflandırıcı 4,9 ms / kare | Doğrulandı |
| 04.12 | Hangi kapı işi yapıyor? | Kapı bazında ret sayıları | Sınıflandırıcı kendi kuşlarımıza çoğunlukla "drone" diyor (p ortancası 0,89). Kanat oynaması: kuşta ortanca 0,11, drone'da %95'lik dilim 0,055 | Asıl ayırıcı süreklilik ve kanat kapıları. Görünüm eşiği gevşek tutuldu (0,3) |
| 04.12 | Kanat eşiği (0,06) başka kamerada geçerli mi? | Anti-UAV kliplerinde deneme | Gerçek drone reddedildi. Oynama ortancası: Halmstad drone 0,035, Anti-UAV doğrulama 0,049, Halmstad kuş 0,078 | Ayar Anti-UAV doğrulama dizileri eklenerek yeniden yapıldı: 0,08. Anti-UAV doğrulamada drone onayı %64,5 → %79,4, kuş onayı %0 → %1,5 |
| 16.12 | Küçük kutuda kanat kapısı gerçek drone'u reddediyor mu? | Ekrandaki drone videosu telefonla çekildi (kutu model girişinde ~17×11 px) | 900 karede 192 onaylı, 535 aday; takılan kapı kanat. 1 px yuvarlama ≈ 0,05 oynama | Evet. Çözüm denemesi aşağıda |
| 16.12 | Eşik kutu boyutuna göre pay almalı mı? | Eşik = 0,08 + min(0,5 × √(1/e² + 1/b²), 0,04); Mac'te aynı kuralla ölçüm | Ayar verisinde drone onayı %83,8 → %86,6, kuş onayı %1,5 → %2,5. Kuş videolarımızda %1,2 → %1,6. Telefon kaydında kanat kapısını geçen kare %63 → %94 | Kartta denenmesine karar verildi (aşağıda) |
| 20.12 | Boyut payı kartta ne yapıyor? | Yeni program kartta derlendi; eski ve yeni program aynı videolarda, canlı hat, dosyadan | Kuş videosu 1 (4141 kare): onay %2,0 → %3,9. Kuş videosu 2: %1,6 → %1,9. Halmstad drone: %83,6 → %83,8. Neo kaydı: %42,8 → %43,1. Jüri testi değişmedi (0,9367) | Reddedildi, kod geri alındı. Drone kazancı ihmal edilir, kuş yanlış onayı ikiye katlandı. Teslim programında eşik sabit 0,08 |

## 4. Canlı kip ve donanım hattı

25.11'den önceki satırlar Mac'te ölçüldü.

| Tarih | Soru | Denenen | Ölçülen | Karar |
|---|---|---|---|---|
| 22.11 | İzleyici dedektöre ne katıyor? | Anti-UAV'dan 7600 kare: ham tespit, çift eşikli izleyici, kaçırınca yakın kırpma | Takip oranı %53,5 → %64,6 → %64,8 (ek çıkarım %14). Yanlış kutu %2,7 → %4,0 | Çift eşik alındı. Yakın kırpma o gün varsayılan yapılmadı |
| 22–23.11 | Çok kollu rota tahmini işe yarıyor mu? | 6 kollu rota ve çok modelli süzgeç (IMM), FRED etiket izlerinde 0,8 sn sonrası | Hata: "yerinde kalır" 134 px, en olası kol 133 px, sabit hızlı Kalman 96 px. IMM kol seçme isabeti %53; "hep düz gider" kuralı %57 | İkisi de bırakıldı. Tek sabit hızlı Kalman, kısa ufuk |
| 23–25.11 | Kamera gecikmesi ne kadar, ayarla iner mi? | Ekranda parlaklık sıçraması yöntemi | Telefon 171 ms (23 ölçüm) ve 174,5 ms (15 ölçüm, 154–262). Pocket 4: 1080p 206 ms, 4K 251 ms. "Hızlı" kamera ayarları: 171,5 / 178 ms | Gecikme kameranın kendi hattından. Rota ufku gecikmeden uzun seçildi (0,4 sn) |
| 24.11 | Hangi ufuk tahmin edilebilir? Kalman ayarı fark eder mi? | Halmstad test videosu, 0,4 / 0,8 / 1,0 / 1,5 sn; ayar taraması | Kalman isabeti %86 / %43 / %30 / %16; "yerinde kalır" %52 / %28 / %23 / %15. Canlı çekimde 1 sn ve üstünde Kalman "yerinde kalır"dan kötü. Ayar taraması 0,4 sn'de %76 → %77 | Ana ufuk 0,4 sn. Ayar değişmedi. Asıl etken kare hızı: 30 kare/sn'de %86, 12 kare/sn'de %77 |
| 25.11 | Kartta ilk ölçüm, darboğaz nerede? | Rust + TIDL-RT | Çıkarım 27,8 ms, ön işleme 40,4 ms; 14,6 kare/sn | Darboğaz ana işlemcideki ön işleme |
| 25.11 | Ön işleme hızlanır mı? | Kayan noktalı döngü yerine 11 bit sabit nokta + 4 çekirdek | 33,6 → 7,5 ms; 16,2 → 28,2 kare/sn; mAP aynı | Alındı. O ana kadar Python (OpenCV) yolu 20,8 kare/sn ile Rust'tan hızlıydı |
| 25.11 | Pocket 4 karta nasıl bağlanır? | UVC biçimleri | MJPEG ve HEVC sunuyor. HEVC açılamadı. AM67A'da donanım JPEG çözücü yok | MJPEG, ana işlemcide yarım boy çözme |
| 25.11 | Telefon H.264'ü en ucuz nasıl alınır? | Wave5 çıktısını ana işlemcide çevirmek; donanım ölçekleyici | Ana işlemcide renk çevirme 36 ms (9,6 kare/sn). Ölçekleyiciyle 3,5 ms (27,6 kare/sn) | Wave5 çözücü + donanım ölçekleyici |
| 25.11 | Python kalsın mı? | Değerlendirme ve canlı kip Rust'a taşındı | Kademe sonuçları aynı | Kart yolunda Python kalmadı |
| 25–26.11 | Aynı program Ada/SPARK ile yazılabilir mi? | Kanıtlı çekirdek + kabuk; Rust ile bit bit karşılaştırma | Kartta Ada 0,9665 / 28,9 kare/sn, Rust 0,9671 / 28,0. Canlıda kare başı Ada 54,8 ms, Rust 63,5 ms | Kademe 1 Ada/SPARK, kademe 2 Rust. Küçük mAP farkı JPEG çözücüden |
| 26.11 | Ada çizimi neden yavaş? | Makine kodu incelemesi | Kayan sayıdan tam sayıya kırpma her pikselde kütüphane çağrısıydı | Tam sayı dönüşümüyle çizim 3,5 → 0,41 ms |
| 26.11 | Telefon 1080p gönderebilir mi? | 1080p ve 720p akış | 1080p: kareler bozuk, 1800 karede 2 tespit. Telefonun ham akışı sağlam. 720p: temiz, 450 karede 338 tespit | Telefon hep 1280×720. Kök neden araştırılmadı |
| 27.11 | Yakın kırpma canlıda işe yarıyor mu? | Halmstad test videosu kartta, kırpma açık / kapalı (nano) | Kilitli kare %95,8 / %92,1; kilit kopması 35 / 48; 29,3 / 30,0 kare/sn | Rust canlı kipinde açık. Ada canlı kipinde yok |
| 29.11 | Canlı kip saatlerce çalışabilir mi? | Kod incelemesi | Ölçü listeleri sınırsız büyüyordu (~7–14 MB / saat) | Listeler son 9000 örnekle sınırlandı |
| 30.11 | Rust ve Ada hız kazandırıyor mu? | Aynı modeli doğrudan TIDL-RT ile çağıran Python betiği | Python 0,9361 / 35,3 kare/sn; Rust 0,9391 / 34,3 | Hız kazancı yok; ağır iş kütüphanelerde. Kazanç: tek dosya, bağımlılıksız kurulum, kanıt. Ayrıca onnxruntime'ın TIDL eklentisi iki C7x derlemesinin çıkışlarını eşleyemedi; doğrudan TIDL-RT bu yüzden de gerekli |
| 01.12 | Canlıda s-lite mi nano mu? | Halmstad test videosu, kartta | s-lite (Ada): 30,0 kare/sn, kilitli %96,3, rota %77,9. nano: 29,5 / %96,1 / %81,1 | Canlı kip de s-lite (tek model; test setinde 0,939 / 0,910). Rota farkının nedeni doğrulanmadı |
| 01.12 | Canlıda hangi program akıcı? | Telefon kaynağı, 90 sn'lik koşular, yayınsız | Ada 30,1 kare/sn, atlanan kare %0,5. Rust 27,9 kare/sn, atlanan %7,7 | Canlı kip ve gösterge Ada programında geliştirildi |
| 01.12 | Telefon akarken Ctrl+C güvenli mi? | Gerçek telefonla durdurma | 4 denemenin 2'sinde H.264 çözücü kilitlendi (güç döngüsü gerekti) | Önce TCP kesilir, çözücü boşaltılır. Sonra 6 / 6 ve 6 / 6 temiz kapanış |
| 06–07.12 | Gösterge ve yayın kalitesi? | Kartta çizilen gösterge; kodlayıcı ayarı | Kodlayıcı istenen bit hızını yok sayıyordu (~0,4 Mbps). Kare düzeyinde hız denetimi açılınca ~4 Mbps | Alındı |
| 08.12 | Gösterge neden yavaşlatıyor? | Tam kareyi RGB'ye çevirmek yerine doğrudan NV12'ye çizim | 18,3 → 26,4 kare/sn (1280×720). Demo betiğiyle ortalama 24,4 kare/sn, ana işlemci %83 | Alındı |
| 08.12 | Renk dönüşümü C7x'e verilebilir mi? | Donanım renk dönüştürücü öğesi | TIDL süresi 22 → 31 ms | Reddedildi |
| 08.12 | Telefon 120 kare/sn verirse? | Yüksek hız kipi | Çözücü 120'yi taşıyor, ölçekleyici ~57–60'ta kalıyor. Canlı kip 30'da 18,1, 120'de 17,1 kare/sn; ana işlemci ~%92 dolu | Kazandırmıyor. Darboğaz ana işlemci |

## 5. Değerlendirmenin sağlamlığı (kademeler)

| Tarih | Soru | Denenen | Ölçülen | Karar |
|---|---|---|---|---|
| 25.11 | Program çalışmazsa ne olur? | 3 kademe: Ada + TIDL → Rust + TIDL → Rust + ana işlemci. Jüri düzeninde 3 durum (83 kare) | Normal: kademe 1, 0,9665. Ada bozuk: kademe 2, 0,9671. Model dosyası bozuk: kademe 3, 0,9672, 0,6 kare/sn | Alındı. Sıra sabit; ilk geçerli sonuç yazılır, en iyisi seçilmez |
| 26.11 | Referans imajda (Minimal v2026.1) çalışıyor mu? | Temiz kurulum, internetsiz | Kademe 1: 0,9096 / 33,9 kare/sn. Kademe 2 (zorla): 0,9132. Kademe 3 (zorla): 0,9173, 866 sn | Geçti |
| 26.11 | Hızlandırıcı kilitlenebilir mi? | Aynı anda 3 TIDL kopyası | C7x kilitlendi, güç döngüsü gerekti | Tek kopya. Kademe 1 süre bekçisiyle kesilirse (kod 124) hızlandırıcıya ikinci kez gidilmez |
| 26–27.11 | Uzun çalışmada sonuç oynuyor mu? | Powerbank'ta art arda değerlendirme | 54 tur hatasız, mAP her turda aynı, bellek 2382–2384 MB. Tam şarjla 3 sa 27 dk, 95 tur hatasız | Sorun yok |
| 26.11 | Güç aniden kesilirse? | Açık kartın fişi çekildi | Dosya sistemi hatasız, dosyalar aynı, sonraki ölçüm aynı | Sorun yok |
| 28.11 | Yedek yol gerçek takılmada çalışıyor mu? | Hızlandırıcı kilitliyken jüri betiği | Kademe 1 bekçiyle 120 sn'de kesildi, kademe 2 atlandı, kademe 3: 0,9173, 990 sn | Doğrulandı |
| 30.11 | Yeni imajda (Minimal v2026.3) çalışıyor mu? | Aynı kurulum adımları | C7x çekirdekleri kalkmadı (`TIDLRT_create` −1) | Referans v2026.1. Hızlandırıcı kalkmazsa kademe 3 sonucu verir |
| 01.12 | Teslim paketinde kademeler? | Ada bozuk; kademe 1 zaman aşımı | Kademe 2: 0,9383, 40 sn. Kademe 3: 0,9173, 908 sn. En kötü durum toplamı süre sınırının altında | Geçti |
| 02.12 | Kademeli betik kurala uygun mu? | Şartname ve ölçüm belgeleri okundu | Betik içeriğine sınır yok; şartlar kartta ve internetsiz çıkarım, süre sınırı, geçerli sonuç dosyası | Kaldı. Çalışan kademe `sonuc.json` içine yazılır |
| 04–06.12 | Değerlendirme videoyla da yapılsın mı? | 10 Anti-UAV300 test klibi (1500 kare) canlı hattan geçirildi, sonuç ek metrik olarak yazıldı | Takip %61,8, onay %29,9; iki çalıştırma birebir aynı; toplam süre 167 → 331 sn | Jüri çıktısından çıkarıldı: sette kuş klibi olmadığından düşük onay oranı tek başına kapıların yararını göstermiyordu. Kod `--video` seçeneği olarak duruyor |
| 30.11–08.12 | Program değişince sonuç değişiyor mu? | Temiz klon, internetsiz, jüri betiğiyle 7 prova (sınıflandırıcı, Ctrl+C düzeltmesi, doğrulama kapıları, gösterge, NV12 gösterge sonrası) | Hepsi kademe 1, 0,9367; 31,4–31,7 kare/sn; 166,6–167,4 sn | Değerlendirme yolu etkilenmedi |

## 6. Denenip bırakılanlar (özet)

| Ne | Neden bırakıldı | Bölüm |
|---|---|---|
| FRED verisiyle eğitim | Görülmemiş kamerada 0,699 → 0,399 | 1 |
| AOT ve ofis negatifleriyle eğitim | Yanlış alarm sıfırlandı ama Anti-UAV 0,699 → 0,577 | 1 |
| Araç kaydı negatifleri | Kuş alarmı %28,3 → %31,2 | 1 |
| m-lite | Neo'da −0,054, DUT'ta yalnız +0,006 | 1 |
| nano 960, tiny-lite | 15,0 ve 20,3 kare/sn | 1 |
| Giriş 736 px | Test setinde +0,008 verdi; seçim test setiyle yapılmış olurdu | 1 |
| Otomatik karma hassasiyet | TI aracı çöktü | 2 |
| `accuracy_level=1` | 0,910 → 0,878 | 2 |
| Eğitimsiz 8 bit seçenekleri (kanal başına, kırpma) | En iyi 0,9001; nano'da bozuk çıktı | 2 |
| Karma hassasiyet (önceki teslim) | QAT aynı doğruluğu 20,4 yerine ~40 kare/sn'de verdi | 2 |
| Test anında yatay ayna | Hız yarıya indi, s-lite'ta mAP düştü | 2 |
| QAT'ta doğrulamada en iyi tur | Son tur + sınıflandırıcı mAP'te iyi (0,9367 / 0,9338), kuş alarmında eşit (%12,9); hız 35 → 32 kare/sn | 2 |
| Yarım genişlikte sınıflandırıcı; sınıflandırıcı ana işlemcide | 0,9291; +7,1 ms | 3 |
| Kanat eşiğine boyut payı | Kartta kuş yanlış onayı %2,0 → %3,9, drone onayı yalnız +0,2 puan | 3 |
| Çok kollu rota ve IMM | Sabit hızlı Kalman'dan kötü | 4 |
| Python kademeleri | Rust ön işlemesi düzelince geride kaldı (20,8 / 28,2 kare/sn) | 4 |
| Pocket 4 HEVC, telefon 1080p | Açılamadı; bozuk kare | 4 |
| C7x'te renk dönüşümü | TIDL 22 → 31 ms | 4 |
| Telefon 120 kare/sn | 18,1 → 17,1 kare/sn | 4 |
| Jüri çıktısında video ölçümü | Sette kuş klibi yok | 5 |
