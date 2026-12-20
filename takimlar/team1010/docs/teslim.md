# Kayıp Pencere | Canlı gösterim ve teslim

[Nihai canlı gösterim · YouTube · 1 dk 26 sn](https://www.youtube.com/watch?v=Lr7fUVf7bjA)

Kayıt, sensör verileri toplanırken başlıyor. Geçmiş 60/60 olunca
00:31’de kontrollü gizleme başlıyor. 01:01’de gerçek ölçüm ve üç
yöntemin hataları açılıyor. [Videodaki ölçüm ve tahmin](../README.md#demo-videosu)
aşağıdaki arayüz provasından ayrı bir pencereye ait.

## Çekimden önce

Yalnız yetkili O1 oturumunda ve kayıt izniyle çalışın. Bildirimler, hesap
bilgileri, komut geçmişi ve bağlantı adresleri görünmesin. Sonuç satırları
ve uyarılar aynı ekranda okunabilsin. Demo zaten açıksa yeniden başlatmayın.
Boş terminalde, karttaki proje kökünden **yalnız bir komut** seçin:

- Klasik görünüm: `python3 -B takimlar/team1010/demo.py --canli`
- Renkli panel: `python3 -B takimlar/team1010/demo.py --canli --panel`

Paneli kullanmadan önce UTF-8 karakterlerini, renkleri ve satırların
sığıp sığmadığını kontrol edin. 120 × 30 terminal, uzun uyarılara daha
fazla yer bırakır. `NO_COLOR=1` renkleri kapatır. Yer yetmezse o kare kısa metne
döner. Kaynak, uyarılar ve hatalar okunamıyorsa çekime başlamayın.

Kayıttan önce 60 ardışık gerçek okuma biriksin. `CANLI`, `O1`, `HDC2010`,
`60/60` ve `HAZIR` birlikte görünsün, saat ilerlesin. `DOSYA OYNATMA` ve
`YAPAY TEST` yalnız prova içindir. Enter anını önceden belirleyin. Eğriye
veya sonuca göre pencere seçmeyin.

**Ekranı okuma:** Panelde gizleme sırasında soldaki büyük sayı son ölçüm,
sağdaki büyük sayı +30 saniye için sabit tahmindir. Sonuçta solda gerçek
ölçüm, sağda aynı sabit tahmin görünür. Klasik görünümde büyük sayı
Enter'dan önce ölçümü, Enter'dan sonra sabit tahmini gösterir.
Her iki görünümde de `SON ÖLÇÜM`, `SABİT TAHMİN` ve sonuç açılınca
`+30 GERÇEK` etiketlerini izleyin.

## İki görünüm için örnek prova metni (hedef 65–75 saniye)

**0. saniye · HAZIR ekranında kaydı başlatın.**

“Bu, Team1010’un Kayıp Pencere projesi. O1 kartındaki HDC2010 sensöründen
bir dakikalık sıcaklık ve nem verisi aldık. Şimdi otuz saniyelik bir veri
kaybını canlandıracağız.”

**12–15. saniye · Bir kez Enter'a basın. 30 saniyelik geri sayımda anlatın:**

“Sensör çalışmaya devam ediyor. Yeni ölçümleri modelden gizliyoruz.
Kart, otuz saniye sonraki nem tahminini şimdiden sabitledi. Birazdan
modelin, son ölçümün ve doğrusal trendin hatalarını karşılaştıracağız.

Test günlerini eğitimden ayırdık. Paylaştığımız 480 örnek, 1.920 pencerenin
her dördüncüsünden geliyor. Şu anda ise kartın canlı ölçümlerini kullanıyoruz.”

`Eğitim aralığı dışında` uyarısı görünürse ekleyin: “Eğitim aralığının
dışındayız. Bu koşullarda modelin güvenilirliği henüz doğrulanmadı.”
Tüm uyarıları ekranda tutun.

**Yaklaşık 42–45. saniye · `KONTROLLÜ GİZLEME BİTTİ` yazısını bekleyin.**

`+30 GERÇEK` değerini ve üç mutlak hatayı ekrandan okuyun. Panelde
yöntemlerin **Mutlak hata** sütununu, klasik veya kısa metin görünümünde
**Mutlak hata** satırını kullanın. Boşlukları o anki değerlerle doldurun:

“Otuzuncu saniyede bağıl nem yüzde … olarak ölçüldü. Mutlak hatalar yüzde
puan olarak şöyle: model …, son ölçüm …, doğrusal trend …”

Üç hatayı o anda karşılaştırın. Tek yöntem öndeyse “Bu pencerede
ölçüme en yakın sonucu … verdi.” deyin. En küçük hatalar eşit görünüyorsa
yöntemlerin adlarını söyleyin. Panelde `Ayrışmıyor` yazıyorsa veya
gösterilen hassasiyet ayırt etmeye yetmiyorsa kazanan açıklamayın.

**65–75. saniye · Sonuç ekrandayken son cümle:** “Bu sonuç yalnızca
izlediğimiz otuz saniye için geçerli.”

Önce kaydı durdurun. **İkinci Enter'a yalnızca kayıt durduktan sonra**
basarak sonuç ekranını kapatın.

**Okuma hatası olursa:** Demo durur. “Ölçüm kesildi, geçerli karşılaştırma
yok.” deyip kaydı durdurun. Bu, başarısız bir provadır. Eksik değerleri
doldurmayın ve farklı çekimleri birleştirmeyin.

## Panel provası

Katılımcı, O1 web terminalinde (146 sütun × 30 satır) hazırlık, kontrollü
gizleme ve sonuç ekranlarını kontrol etti. **Bu tek pencere yalnızca arayüz
provasıdır.** [İlk 10 pencerenin sonuçlarına](o1-sonuclar.md) eklenmedi.
Çekimde o anki değerleri okuyun.

Gizlemeden önceki son bağıl nem ölçümü %22,4274 idi. Modelin +30 saniye
tahmini gizleme ve sonuç ekranlarında aynı kaldı: **%22,3359**. Doğrusal
trend tahmini %22,9573, gerçek ölçüm %23,0347 idi.
Mutlak hata modelde 0,6988, son ölçümde
0,6073 ve **doğrusal trendde 0,0774** yüzde puanıydı. Bu pencerede trend
en yakın tahmini verdi. `Eğitim aralığı dışında` uyarısı görünüyordu.
Gerçek ölçüm, modelin deneysel aralığının üstünde kaldı.

## Jürinin sorabileceği üç soru

1. **Hangi yöntem daha iyi?** SHT35'in ayrılmış iki gününde en düşük MAE
   modeldeydi. [İlk HDC2010 provasında](o1-sonuclar.md) en düşük MAE son
   değerdeydi. Model 10 pencerenin hepsinde yüksek tahmin verdi.
2. **Test nasıl seçildi?** Önce eğitim ve test günlerini ayırdık. Testteki
   1.920 pencerenin her dördüncüsünü alarak 480 örnek seçtik. Tahmin için
   yalnız ilk 60 satır okunur. Etiketler ayrı bir süreçte puanlanır.
3. **Sensör gerçekten kesildi mi?** Bağlantı açıktı. Ölçümlerin saklanması
   sayesinde hatayı hesaplayabildik. Fiilî kayıp için `kart.py --izle`
   ayrı bir akıştır; kayıp saniyelerin gerçek değerleri bilinemez.

## Teslim kontrolü

**[Son başvuru ve teslim: 20 Aralık 2026, 23.59 TSİ](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation).**

- [x] Katılımcı, [forum üyeliğini](https://github.com/t3gemstone/challenge-01)
      tamamladığını ve KYS'deki takım ve başvuru bilgilerini güncellediğini
      bildirdi. Katılım bireysel, danışman yok.
- [x] `62b952e` ile gerçek O1'de 1 Hz prova ve resmî betikle çevrimdışı
      CPU tekrarı yapıldı. Edge AI ortamı eksikti. Tam referans imaj
      eşdeğerliği doğrulanmadı. Sonuçları ölçümün yapıldığı sürümle belirtin.
- [x] `a980137` sürümündeki isteğe bağlı [renkli panel](#panel-provası)
      gerçek O1'de katılımcı tarafından onaylandı.
- [ ] Konu değişikliğinin resmî kabulünü teyit edin. Henüz doğrulanmadı.
- [x] [Uzak O1 gösterimi](https://community.t3gemstone.org/t/1110/2)
      tek çekimde kaydedildi ve YouTube’da liste dışı yayımlandı.
      Oturum açmadan oynatma doğrulandı.
- [x] [17 Aralık tarihli forum açıklaması](https://community.t3gemstone.org/t/1101/2)
      doğrultusunda video bağlantısı [takım README’sine](../README.md#demo-videosu) eklendi.
- [x] Fork’ta [GitHub Actions](https://github.com/burak-dev-sys/challenge-01/actions)
      etkinleştirildi.
- [ ] Teslim dalı gönderildikten sonra ilgili commit için
      “Takım klasörü kontrolü” sonucunu doğrulayın.
- [ ] Onaydan sonra yalnız takım klasöründeki değişiklikleri fork'ta
      yayımlayın. Ardından fork'tan [ana depoya](https://github.com/t3gemstone/challenge-01)
      çekme isteği (PR) açın. Ham günlükleri ve yerel kanıt arşivlerini paylaşmayın.
- [ ] Başvuru formundaki alanları ayrıca inceleyin. Repo, video veya forum
      profili alanları varsa istenen bağlantıları kontrol edin. Video alanı
      varsa takım README'sindeki bağlantının aynısını kullanın.
- [ ] Nihai teslimin tamamlandığını formdaki durum veya resmî teyit
      üzerinden doğrulayın. Teslim henüz doğrulanmadı.

**PR taslağı:** `Team1010 — Kayıp Pencere: kısa nem kesintilerinde otuz saniyelik tahmin`

> Kayıp Pencere, O1 işlemcisinde 60 sıcaklık ve nem çiftini kullanarak
> gelecek 30 saniyenin bağıl nemini tahmin eder. Takımın resmî betikle
> yaptığı 480 örneklik provada +30 s MAE 0,200187 yüzde puandı.
> İlk HDC2010 provasında en düşük MAE son değerdeydi. Veri lisansı CC BY 4.0.
