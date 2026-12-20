# Kesintisiz O1-14 gösterimi

**20 Aralık 2026.** Yerel kayıtlarda sol taraf o anda O1-14’ün kendi ICM-20948 sensöründen gelen akıştır. Kart sabittir. Sağ taraf konumsuz, önceden kaydedilmiş CANOE 20-16-07 seyridir. Sabit kartın hareketini açık deniz deneyi gibi yorumlamayın.

| Kayıt | Sensör zamanı, UTC | Süre | Uygulama |
|---|---|---:|---|
| STABIL-V14-Teslim.mp4 | 02.04.37 – 02.05.52 | 74,822 sn | Yarışma yolunun GRU kararı |
| STABIL-V16-Karsilastirma.mp4 | 02.03.02 – 02.04.17 | 74,811 sn | İki sürümün seçimleri, solda aday |

İki dosya da sessiz, 1600 × 900, H.264. Çekim sırasında yalnız uygulama tuvali kaydedildi. İki kayıt da tek parça. Kaynak WebM’den MP4’e dönüştürmede zaman damgaları korundu, bölüm silinmedi ve sonradan grafik eklenmedi. Her kayıtta 750 telemetri bloğu işlenir. Bu sayı kodlanan görüntü karelerinin sayısı değildir. [Yayımlanmış eski video](https://youtu.be/mQza_kA8VuE) V1.0 / O1-05 kaydıdır. Bu iki çekim yeni bağlantı olarak kullanılmadı.

## Kartta ne çalışıyor?

1. [Canlı süreç](../../training/live16.py) yaklaşık 100 Hz’de IMU okur. İki saniye başlangıç kalibrasyonundan sonra her 10 ölçümü tamamlanmış bir blok olarak işler. Karşılaştırmanın iki modeli de aynı süreçte, dönüşümlü sırada çalışır. V1.4 gösteriminde yalnızca GRU görüntülenir. Dolayısıyla ekrandaki son örnekten karara süreleri bağımsız tek model hız testi olarak kullanılamaz.
2. [Akış uygulaması](../../src/demo16.py) devam eden günlüğün sonuna konumlanır. Başlangıç ekranı için ilk yeni görev sınırını bekler. Aktarım kesilirse isim değiştirilmiş eski veri göstermeden durur. Kartta, ayrı tahminci durumları ile `test-seti/canoe/suffix-20-16-07.npz` dosyasının art arda ilk 15 isteği işlenir. Sadece biten bloklar giriş olur. Hedefin gerçekleşen hareketi karardan iki blok sonra görünür.
3. [Panel](../../web/demo16.html) ve [kayıt aracı](../../training/record16.cjs) bilgisayarda yalnız gelen değerleri çizer. Web kamerası, sistem ekranı ve mikrofon kayda girmez. Ekran kaynak etiketi ve sunucu saati içerir. Başlangıçta iki yazılımın aynı CPU’da çalıştığı gerçeği değişmez.
4. Sağdaki 15 isteğin 9’unda V1.4, 10’unda V1.6 öneri vermiştir. Bu önerilerin hepsi bu kısa kesitte uygun ve zamanındadır. Kayıt eğitim dışında tutulsa da geliştirme sırasında incelenmiş bir test kesitidir. Modelin genellenebilirliği 15 örnekten çıkarılamaz.

## Tekrar

O1 üzerinde `python-periphery` kullanılabilir ve kart sensörü başka sürece ayrılmamış olmalıdır. Bir terminalde `python3 -B -m training.live16 run/kart --seconds 180` başlatın. Kalibrasyon tamamlanınca ikinci terminalde aynı takım kökünden `python3 -u -B -m src.demo16 --follow run/kart/events.jsonl --pair` yeni olayları standart çıktıya verir. Yalnız GRU gösterimi için `--pair` çıkartılır. Uzak kart kullanıldığında bu standart çıktı yetkili oturumla yerel takım klasöründeki `node training/record16.cjs yeni-kayit` girişine borulanır. Yeni ve kullanılmamış bir dosya adı verin. Node.js, Playwright ve Chrome gerekir. `--replay` yalnız geçmişi incelemek içindir ve kaydedici çevrimdışı girdiyi canlı olarak kabul etmez.

```sh
python3 -B -m training.verify_demo16 run/yeni-kayit.jsonl --log run/kart/events.jsonl --html run/tekrar.html
ffmpeg -n -i run/yeni-kayit.webm -fps_mode passthrough -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart -an run/yeni-kayit.mp4
```

Tam günlük karttan aynı göreli konuma alınmış olmalıdır. `--log` sensör akışını, model denetimi de sağdaki kararları 3.286 istek içindeki özgün kart izine göre doğrular. Donanım tanıtıcısı, daha sonraki çalıştırmalar için yalnız izin verilen O1 biçiminde gösterilir. Oynatıcı başa dönerken düzeltilen denetim canlı çekimlerin içeriğini değiştirmez.

[Organizatörün forumundaki uzak kart yanıtı](https://community.t3gemstone.org/t/fiziksel-t3-gem-o1-karti-olmadan-uzaktan-erisim-kullanan-takimlar-icin-demo-videosu-nasil-cekilmeli/1110/2) kesintisiz canlı ekran çıktısını yeterli buluyor. STABIL için ayrı bir jüri onayı alınmadı. Fiziksel düzenek ve final gereksinimleri için güncel şartname esas alınmalıdır.

## Kayıt denetimi

Kayıtlar 90 dakikalık sensör günlüğü ile tek tek eşleştirildi. V1.4 videosunda 11750–12499, karşılaştırmada 10800–11549 numaralı bloklar yer alır. [V1.4 özeti](demo/release14.json) ve [karşılaştırma özeti](demo/pair16.json) içindeki `imu_log_checked` doğrulaması sadece uygulama olaylarını kapsar. MP4 süresi ayrıca incelendi.

```sh
mkdir -p run
gzip -dc docs/v16/health/long16/events.jsonl.gz > run/olay16.jsonl
python3 -B -m training.verify_demo16 docs/v16/demo/pair16.jsonl --log run/olay16.jsonl --html run/tekrar16.html
python3 -B -m training.verify_demo16 docs/v16/demo/release14.jsonl --log run/olay16.jsonl
```
