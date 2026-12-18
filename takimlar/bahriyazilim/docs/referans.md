# V4.2 · Boş kap referansı

Amaç, sabit kamerada başlangıçtan beri görünen yatay izlerin yanlış seviye ve eşik uyarısı üretmesini azaltmak. Kalibrasyon yalnız operatör onayıyla açılır. Yazılım kabın gerçekten boş olduğunu doğrulayamaz. Başlangıçta su varsa bu seçeneği kullanma.

## Panel

1. Videoyu ilk **5 saniyesi tamamen boş** olacak şekilde çek. Kabı, arka planı, ışığı ve kamerayı sabitle. Odağı ve pozlamayı kilitle.
2. **Baslat.command** ile paneli aç. Video veya kamera seç. Ölçeği ve eşiği gir, iç alanı işaretle. Dört köşe JSON kullanacaksan önce yükle.
3. **Boş kap referansı al** düğmesine bas ve boşluğu onayla. Dosya başa sarılır. Panelin önceki ölçüm geçmişi silinir. Önceki CSV gerekliyse önceden indir.
4. **10/10** göründüğünde ilk 10 kare sabitlenir. Dosya 5 Hz örneklenir, ilk ölçüm 2,0 saniyededir. Canlı kamerada onaydan sonra en az 5 saniye ve hazır yazısını görene dek kabı boş tut. Canlı gecikme ve görüntü hızına göre süre değişebilir.
5. Kayıt için **CSV indir** kullan. Kalibrasyon kareleri ölçüm ve alarm istatistiklerinin dışında tutulur. CSV içindeki bos_referans alanı active veya off değerini alır. Kayit.command kullanıldığında ilk 10 kırpılmış kare de yeniden oynatma için diske yazılır.
6. **Referansı kapat** standart yönteme döner. Baştan, kaynak, alan, ölçek veya eşik değişikliği referansı sıfırlar. Görüş açısı değişirse boş kaptan yeniden kalibre et. Akış hatasında su dolu kapla tekrar referans alma.

## Ölçüm yöntemi

AQUA-Net'in 10 şeritli girişinde satırlar arasındaki altı renk farkının medyanı ve medyan mutlak sapması saklanır. Hareketli belirgin çizgi, çok karanlık veya parlak kare, düzensiz zaman ve aşırı ışık değişimi başlangıcı reddettirir. Bu denetim her kamera kaymasını yakalayamaz. Referans ölçüm sırasında güncellenmez.

Her yeni karede tek CNN çağrısı yapılır. Her şeritte referanstan farkı en az bir kanalda max(0,16, 5 × medyan mutlak sapma) değerini geçen satırlar ve iki satırlık komşuları çizgi seçimine katılır. Geri kalan konumlar bastırılır. Şerit uyumu ve zamansal takip V4.1 ile aynıdır. Çizgi yoksa seviye bilinmez. Sıfır cm veya güvenli durum çıkarımı yapılmaz. Eşikler deneysel ve normalleştirilmiş giriş birimindedir.

**Sınırlar** · Sonradan eklenen veya hareket eden koyu bir çizgi yine su gibi görünebilir. Zayıf su sınırı, kadraj kayması, yansıma veya suyun sabit izle örtüşmesi hataya yol açabilir. Hareketli teknede ve gerçek suyla henüz doğrulanmadı. Güvenlik alarmı olarak kullanılmaz.

## Aynı karelerde karşılaştırma

Takım klasöründen çalıştır. İkinci komut için gerçek A çekimini önce CEKIM.md adımlarıyla etiketle ve dönüştür. İlk 10 kareyi yalnız gerçekten boşsa Su yok olarak işaretle.

```sh
python3 training/referans_kiyas.py --out yapay-kiyas.json
python3 training/referans_kiyas.py --kayit veri/gelistirme/a2.npz --out a2-kiyas.json
```

Her klipte iki ayrı takipçi, ilk 10 kare sonrasındaki aynı CNN çıktısını paylaşır. İlk 10 karedeki boş etiketi gerçek geliştirme kaydını kabul etmek için kullanılır. Daha sonraki etiketler yalnız puanlamaya girer. Test bölümü bu geliştirme aracında kabul edilmez. Yarışma ölçüm betiği ve model ağırlıkları değişmedi.

- **yanlis_okuma** boşken sayı verilen kareleri, **olay.yanlis** yanlış uyarı olaylarını sayar.
- **isabet / gorunur** ±0,5 cm içinde kalan görüntülerin tüm görünür karelere oranıdır. Okunamayan kareler paydada kalır. MAE yalnız okuma yapılan karelerde hesaplanır.
- **secim_ms** referanslı çizgi seçimi süresidir. Tüm işlem süresini veya iki yöntem arasındaki süre farkını göstermez.
- Yapay sahneler geliştirme amaçlı seçildi. Aynı klipteki art arda kareler bağımsız saha deneyi sayılmaz. Sonradan beliren ve kayan ince iz özellikle zorlayıcı iki kontroldür.
