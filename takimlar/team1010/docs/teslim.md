# Kayıp Pencere | Canlı gösterim ve teslim

## Çekimden önce

Yalnız yetkili O1 oturumunda ve kayıt izniyle çalışın. Bildirimler, hesap
bilgileri, komut geçmişi ve bağlantı adresleri görünmesin. Yazıyı, sonuç
satırları ve uyarılar aynı ekranda okunacak kadar büyütün. Karttaki proje
kökünde tek komut:

```bash
python3 -B takimlar/team1010/demo.py --canli
```

Kayıttan önce **60 ardışık gerçek okuma** biriksin. `CANLI`, `HDC2010`,
`O1`, `60/60` ve `HAZIR` görünsün. `DOSYA OYNATMA` ve `YAPAY TEST` yalnız
prova içindir. İlk hazır ekranda çekime başlayın. Enter anını önceden
belirleyin; eğriye veya sonuca göre daha iyi bir pencere aramayın.

## Tek çekim anlatımı (hedef 65–70 saniye)

**0–15 s · Canlı ekran**

“Team1010, Kayıp Pencere. O1 üzerindeki HDC2010 sensörü kartın yakın
çevresini ölçüyor. Sera koşullarını sınamıyoruz. Son bir dakikadır
sıcaklık ve nemi her saniye kaydediyoruz.”

**15. saniyede bir kez Enter · Geri sayım boyunca**

“Sensör çalışmaya devam ediyor. Önümüzdeki otuz saniyenin ölçümlerini
modelden gizliyoruz. Büyük sayı, otuz saniye sonrası için nem tahmini.
Son ölçümü korursak ne olacağını ve son otuz ölçümün eğilimini de
karşılaştırıyoruz. Üç tahmin şimdiden sabit. Hesap kartın işlemcisinde
yapılıyor. Model yetiştirme odası verisiyle eğitildi. Bu canlı ölçümleri
eğitimde görmedi.”

**Yaklaşık 45–70 s · Sonuç açılınca**

“Üstte gerçek ölçümler, altta modelin tahminleri var. Otuzuncu saniyede
nem yüzde … çıktı. Mutlak hata modelde …, son değerde …, trendde …
yüzde puan. Bu pencerede … en yakın sonucu verdi. Tek deneme genel
başarıyı göstermez.”

- Sayıları o anda ekrandan okuyun. Model kaybederse: **“Bu pencerede
  [son ölçüm / trend] gerçek neme modelden daha yakındı.”** Eşitlik varsa
  eşitliği belirtin. Ekran hassasiyeti yetmiyorsa kazanan ilan etmeyin.
- Eğitim aralığı uyarısında “Bu koşullarda modelin güvenilirliği henüz
  doğrulanmadı” deyin. Diğer uyarıları da görünür tutun. Okuma hatasında
  demo durur; yarım kalan denemeyi başarılı saymayın.
- Sonuç ekranını **çekim bittikten sonra** Enter ile kapatın. Çekim
  kesintisiz ve kurgusuz olmalı. Süreler anlatım planıdır; video henüz yok.

## Jürinin sorabileceği üç soru

1. **Hangi yöntem daha iyi?** SHT35'in ayrılmış iki gününde en düşük MAE
   modeldeydi. [İlk HDC2010 provasında](o1-sonuclar.md) en düşük MAE son
   değerdeydi. Model 10 pencerenin hepsinde yüksek tahmin verdi.
2. **Test nasıl seçildi?** Tarihler pencere oluşturmadan ayrıldı. 480 girdi,
   1.920 pencereden her dördüncüsüdür. Tahmin süreci yalnız 60 satırı okur.
   Etiketler ayrı bir süreçte puanlanır.
3. **Sensör gerçekten kesildi mi?** Bağlantı açıktı. Ölçümlerin saklanması
   sayesinde hatayı hesaplayabildik. Fiilî kayıp için `kart.py --izle`
   ayrı bir akıştır; kayıp saniyelerin gerçek değerleri bilinemez.

## Teslim kontrolü

**[Son başvuru ve teslim: 20 Aralık 2026, 23.59 TSİ](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation).**

- [x] Katılımcı KYS takım ve başvuru bilgilerini güncellediğini bildirdi.
      Bireysel katılım, danışman yok.
- [x] `62b952e` ile gerçek O1'de 1 Hz prova ve resmî betikle çevrimdışı
      CPU tekrarı yapıldı. Edge AI ortamı eksikti. Tam referans imaj
      eşdeğerliği doğrulanmadı. Kod veya model değişirse yeniden ölçün.
- [ ] Konu değişikliği onayını ve [zorunlu forum üyeliğini](https://github.com/t3gemstone/challenge-01)
      doğrulayın. Formda profil bağlantısı isteniyorsa kontrol edin.
- [ ] [Uzak O1 gösterimi](https://community.t3gemstone.org/t/1110/2) için
      gerçek canlı çıktıyı tek çekimde kaydedin. 30–90 saniyelik videoyu
      YouTube'a liste dışı veya herkese açık yükleyin. Aynı bağlantıyı
      [README'ye](../README.md#demo-videosu) ve başvuru formuna ekleyin.
- [ ] İzin sonrasında yalnız takım klasörünü fork'ta yayımlayın ve
      [ana depoya PR açın](https://community.t3gemstone.org/t/1101/2).
      Formdaki repo ve video bağlantılarını, ardından teslim durumunu doğrulayın.
      Ham kayıtlar ve yerel kanıt arşivi paylaşım dışında kalmalı.

**PR taslağı:** `Team1010 — Kayıp Pencere: kısa nem kesintilerinde otuz saniyelik tahmin`

> Team1010, 60 sıcaklık ve nem çiftinden sonraki 30 saniyeyi O1 CPU'da
> tahmin eder. Resmî betikle 480 hazır örnekte +30 s MAE 0,2002 puandı.
> İlk HDC2010 provasında en düşük MAE son değerdeydi. Veri lisansı CC BY 4.0.
