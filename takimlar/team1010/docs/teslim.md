# Gösterim ve teslim taslağı

## Tek çekim, yaklaşık 65–70 saniye

Yalnız kart erişimi ve kayıt izni olduğunda: geniş bir terminalde yazı boyutunu
artırın. Kişisel kullanıcı adı, bildirim, ağ adresi, komut geçmişi veya hesap
bilgisi görünmesin. Terminal istemi de anonim olsun. [Ön kontrol, prova ve
jüri çalışması](../README.md#kurulum-ve-çalıştırma) sonrasında
`python3 -B takimlar/team1010/demo.py --canli` komutuyla
önce 60 saniyeyi canlı toplayın. Ekranda CANLI, O1, HDC2010 ve HAZIR yazmasını,
ölçüm ve saatin yenilenmesini bekleyin. Kesintisiz çekime bundan sonra geçilir.
Kaynak DOSYA veya YAPAY TEST ise canlı demo yapılamaz.

**0–15 s, canlı ekran:** “Team1010’un Kayıp Pencere projesi, kısa bir iletişim
kesintisinde nemin nasıl değişebileceğini tahmin ediyor. Burada O1’in üzerindeki
sensör kartın çevresini ölçüyor. Son bir dakikanın sıcaklık ve nem değerlerini
canlı topladık.”

**15. saniye, Enter'a bir kez basın. 15–45 s:** “Önümüzdeki otuz saniyenin
ölçümlerini modelden gizliyoruz. Sensör çalışmaya devam ediyor. Kart, son
bir dakikadan otuz sabit tahmin üretti. Karşılaştırma için son değeri ve
son otuz ölçümün doğrusal trendini de kaydettik. Aralıklar deneysel.
Eğitim ve test farklı günlere ait. Bu canlı pencere eğitimde yok.
Hesabın tamamı kartın işlemcisinde yapılıyor.”

**45–70 s, sonuç ekranı:** “Şimdi gerçek ölçümler açıldı. Üstteki eğri sensörden,
alttaki tahminden geliyor. Otuzuncu saniyede modelin hatası …, son değerin
hatası …, trendin hatası … yüzde puan. Bu denemede … daha yakın çıktı.
Tek pencere genel başarıyı göstermez. Sistem seraya komut vermez.”

Boşlukları yalnız ekrandaki anlık sonuçla doldurun. Eşitlik varsa belirtin.
Uyarı varsa okuyun. “Eğitim aralığı dışında” görülürse bu koşullarda
güvenilirliğin doğrulanmadığını söyleyin. Gerçek okuma hatasında demo durur.
Sonuç ekranından **kayıt bittikten sonra** Enter ile çıkın. Kayıt 30–90 s,
kesintisiz, kurgusuz olmalı. Gerçek süre henüz ölçülmedi.

## Jürinin sorabileceği üç soru

1. **Son nemi korumak neden yetmiyor?** Değişim doğrusal kalmayabiliyor.
   Ağaçlar geçmiş eğim ve sıcaklığa göre farklı düzeltmeler öğreniyor.
   Bağımsız testte son değer 0,5992, trend 0,5041, model 0,2232 puan MAE
   verdi. Çok kısa bir saniyelik boşlukta son değere göre fark yalnız
   0,0104 puan. Her tekil kesintide kazanç beklenemez.
2. **Gelecek bilgisi veya kolay örnek seçimi var mı?** Yayıncının satır
   sırasından ürettiği nominal 1 Hz zamanlar önce bölündü. 90 s boşluk,
   sabit ızgara ve ayrı kalibrasyon günü kullanıldı. Jüri tahmin süreci
   yalnız 60 satırlık girdileri alıyor.
   Her dördüncü test penceresini içeren alt kümede 0,2002 puan ölçüldü;
   tam testin 0,2232 puanını da bu yüzden açıklıyoruz.
3. **Sera ve O1 için ne kadar güvenilir?** Çalışma tek yetiştirme odasındaki
   SHT35 verisiyle sınırlı. HDC2010 kartın ısısından ve farklı koşullardan
   etkilenebilir. Yüksek değişimde P95 2,4182 puana çıkıyor. +30 kapsaması
   testte %89,17. Sahada yeni bir ölçüm kampanyası gerekir. CPU tercihi
   küçük ağaçlarla 1 Hz hedefinden geliyor; kartta süre ve kararlılık açık.

## Teslim kontrolü

- [ ] Katılımcı, KYS başlığını ve gerekiyorsa konu değişikliği onayını,
      tek takım kuralını, forum üyeliğini ve profil bağlantısını doğrulasın.
- [ ] Yetki sonrası O1'de IIO, 1 Hz, saat, canlı çıkarım, referans ortamda
      çevrimdışı jüri sonucu ve kayıtlar doğrulansın. Paylaşımlı kartta
      imaj, overlay ve sistem paketleri değiştirilmesin.
- [ ] Gerçek video çekilip uygun YouTube görünürlüğü seçilsin. Bağlantı
      önce Türkçe README'ye girilsin; kişisel bilgi kontrolü yapılsın.
- [ ] Kullanıcı onayından sonra fork üzerinden ana depoya PR açılsın.
      Başvuru formundaki güncel alanlar ve teslim durumu ayrıca doğrulansın.
      Şartname v1.3 s.3 ve s.6 ile [17 Aralık açıklaması](https://community.t3gemstone.org/t/1101/2)
      birlikte kontrol edilsin. Son tarih:
      [20 Aralık 2026, 23.59 TSİ](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation).
      İlk teslimin uzaktan ekran kaydı açıklaması final donanım şartını kaldırmaz.

**PR taslağı:** `Team1010 — Kayıp Pencere: kısa nem kesintilerinde otuz saniyelik tahmin`

> Değişiklikler `takimlar/team1010/` ile sınırlıdır. Son 60 sıcaklık ve
> bağıl nem çiftiyle 1–30 s tahmin üretilir. Ana metrik +30 s MAE, düşük
> değer daha iyidir. Jüri kümesi zaman sırasıyla ayrılmış 480 örnek içerir.
> Veri lisansı CC BY 4.0'dır. Gerçek kart ölçümü ve video bağlantısı teslim
> öncesinde doğrulanacaktır.
