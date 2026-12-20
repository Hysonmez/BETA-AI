# GX-MTI · Dış kayıtta duyarlılık denetimi

[jclboeng, underwater-img-imu-sonar-datasets](https://huggingface.co/datasets/jclboeng/underwater-img-imu-sonar-datasets/tree/96385ed27da0eb6802a0538cf47de1da04e755d8) · [Veri kartındaki Apache 2.0 bildirimi](https://huggingface.co/datasets/jclboeng/underwater-img-imu-sonar-datasets/blob/96385ed27da0eb6802a0538cf47de1da04e755d8/README.md) · [Lisans metni](../../docs/DMIAN-APACHE.txt)

**Kapsam.** Kaynak sualtı görüntüleri, sonar ve atalet kayıtlarından oluşuyor. Bu deneyde yalnızca arşivdeki en büyük GX-MTI CSV dosyasını seçtik. Dört PWM sütununda da değişim var. Destekleyici belgeler araç modelini, su yüzeyinde seyri, deney koşullarını veya sensörlerin ortak donanım saatini doğrulamıyor. Sonuçlar yalnızca kabullere bağlı bir duyarlılık deneyi olarak yorumlanmalıdır. Bu kayıtla bağımsız bir yüzey teknesinde çalışmayı veya başka sensörlerde ölçüm kalitesini doğrulayamayız.

**Bahriyazılım ekibinin dönüşümü.** 1.397.052 satırın her dördü tek bir ortalamaya katkı verdi. Gruplar örtüşmüyor. İlk üç sütun p, q ve r sırasındaki jiroskop değerlerini, son üç sütun x, y ve z ivmelerini içerir. Konum, PWM, yönelim, görüntü, sonar ve mutlak zaman aktarılmadı. Yönelim ve PWM yalnızca kaynak denetimine girdi. [Dönüştürücü](../../training/sea_final.py) ve [kaynak adresi, özetler, denetim sonuçları](manifest.json) pakette yer alıyor.

- Sayaç adımları 2,5 ms. Bu nominal zaman çizelgesinde eksik adım yok. Kaynakta art arda altı ekseni aynı olan 3.015 çift var. En uzun tekrar dizisi dört okuma. Gerçek donanım kesintileri ve saat kaymaları yalnız bu sayaçtan anlaşılamaz.
- Dört okumalık ortalamalara son okumanın zamanı verildi. 349.263 adet 100 Hz örnek elde edildi. İlk ve son örnek arası nominal süre 3.492,62 saniye. Tekrarlı ham okumalar korunarak boşluk doldurma ve yapay örnekleme yapılmadı.
- Kaynak birim tanımlamıyor. İvme büyüklüğü ortancası 9,786 ile m/s² yorumunu destekliyor. 100 ms aralığında p ile yalpa ve q ile baş-kıç açısı türevleri arasındaki korelasyonlar 0,972 ve 0,997. q standart sapmasının derece/saniye cinsinden baş-kıç açısı türevinin standart sapmasına oranı 0,996. Üç jiroskop kanalı için derece/saniye varsaydık. r ile yön açısı türevinin korelasyonu −0,076. Euler açısı türevleri gövde hızlarıyla bire bir örtüşmeyebilir. Özellikle üçüncü eksenin yorumu belirsiz.
- Arşivdeki dosya SHA-256 değeri kaynak sağlayıcının LFS kaydıyla eşleştirildi. NumPy dosyası yalnızca ilk grubun sonuna göre nanosaniye cinsinden `t` ve altı eksenli `x` dizilerini içeriyor.

İndirme ve yeniden oluşturma işlemi takım klasöründen çalıştırılabilir. Yeni çıktı dizini önceden bulunmamalıdır.

```sh
url=$(python3 -B -c 'from training.sea_final import URL; print(URL)')
curl --fail --location "$url" --output gxmti.csv
python3 -B -m training.sea_final gxmti.csv run/gx-derive
```

Kaynak sahibi çalışmaya onay vermiş sayılmaz. Bu dizindeki türetilmiş hareket dosyası Apache 2.0 kapsamındadır.
