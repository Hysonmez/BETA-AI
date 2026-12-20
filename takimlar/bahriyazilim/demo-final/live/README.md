# STABIL V2.1 · Fiziksel IMU ekranı

Bu ekran O1-15 kartından o anda gelen ölçümleri gösterir. [Kayıtlı seyir demosu](../README.md) ayrı bir uygulamadır. Fiziksel IMU ekranı tekne simülasyonu içermez, veri üretmez ve daha önce alınmış günlükleri açmaz.

## Bağlantı

1. Yetkili kartta [fiziksel edinim uygulamasını](../../training/sensor_final21.py) çalıştırın. Bu program V2.1 temkinli profili kullanır. SPI erişimi ve uyumlu ICM-20948 gerektirir.
2. Uygulamanın anlık JSONL çıktısını, izleme bilgisayarında takım klasöründen çalıştırılan `python3 -B demo-final/live/bridge.py` komutunun standart girdisine bağlayın. Her satır gecikmeden ulaşmalı. Daha önce kaydedilmiş bir dosyayı canlı girişe bağlamayın.
3. Tarayıcıda [yerel paneli](http://127.0.0.1:8766/) açın. Ekran akış başladıktan sonra o anda gelen bloklardan itibaren güncellenir. Dosyayı tarayıcıya doğrudan açmak bağlantı kurmaz.

Yardımcı program kart hesabına veya başka bir adrese bağlanmaz. Yalnızca 127.0.0.1 üzerinde çalışır. Yerel adresin erişebildiği veriler birim dönüşümleri yapılmış bloklar, bekleme süreleri, kararlar ve sayısal kaynak ölçümleridir. Kaynağın gerçekliğini standart girdiden doğrulamak mümkün değildir. Kartı, verinin kaynağını ve saatleri özgün cihaz günlükleriyle doğrulayın.

## Ekranı okuma

- **ICM-20948.** Hedef örnekleme 100 Hz. Her on örnekten bir RMS değeri hesaplanır. Yatay eksen en yeni bloğa göre saniyedir. Dikey eksen son 20 saniyeye göre ölçeklenir. Mor noktalar, tahminleri hedef blok kapandığında gösterir.
- **Son ölçüm isteği.** İstek numarası, başladığı bloğun sıra numarasıdır. Seçim yapıldığında o bloğun sensör zamanı ile tahmin ve üst sınır görünür. Bir blok hazırlık ve bir blok hedef sonrasında gözlenen değer eklenir. Son okuma süresi SPI okumasının başlangıcından karara kadar geçen zamandır. İstek süresi yeni blokları beklemeyi de içerir.
- **Kapanan hedefler.** Öneri ancak kartta teslim edilmiş ve ilgili istekle eşleşen gözlem gelmişse doğrulanır. Gerçekleşen RMS en çok 1,50 °/s ve ilk hedefe göre gecikme en çok 900 ms ise hedef doğrudur. Sistem çekimser kaldığında iki blok sonraki sürekli IMU gözlemi bilgi amaçlı gösterilir. Çekimser satırlar doğrulanmış öneri sayılmaz. Sayaçlar tarayıcı bağlantısındaki son kesintisiz bölüm içindir.
- **Kaynaklar.** Sistem CPU meşguliyeti, süreç belleği ve en sıcak termal bölge gösterilir. Eksik veriler çizgiyle belirtilir. Kaynak ölçümleri altı saniye sonra gizlenir. Destek çubukları V2.1’in son 48 tamamlanmış istekte iki hareket grubu için biriktirdiği bilgiyi gösterir.
- **Kesintiler.** Bozuk veri, eksik sıra, sensör sıfırlaması ve bağlantı kaybında kararlar temizlenir. Son IMU bloğundan yaklaşık 1,3 saniye sonra panel akış kesintisini gösterir. Kart hareketsizse bu test, teknenin denizdeki başarısını veya haricî cihaz tetiklemesini ölçmez.

## Yerel sınama

`python3 -B demo-final/live/verify.py` yalnızca ileti biçimini sınar. Tarayıcı düzeni için `--mock` ile açılan köprüye gönderilen sınama verileri sarı test şeridiyle işaretlenir. Köprü hiçbir kipte kendi başına örnek üretmez.
