# AQUA V6.0 · 19 Aralık 2026

Üç dosyanın ikisinde su görülen toplam 681 karede CPU ve TIDL8 seviye farkı ortalama 0,0038 cm oldu. Bu değer motorların birbirine yakınlığını ölçer. Cetvele göre doğruluk için iki bağımsız okurun ölçümleri eksik. Üç dosyanın biri kuru kap, iki dolumun ilk 52 saniyesi ortaktır.

## O1-11 üzerinde ölçüm

[Ölçüm planı](plan.md) · [Kart karşılaştırması](kart.json) · [Gerçek kayıt özeti](real.json)

T3 Gemstone O1 Obsidian, Python 3.10.12, NumPy 1.26.4, TI ONNX Runtime 1.15.0. Kayıtlar önceden çekilmiş, kap bölgesine kırpılmıştır. Bu koşu canlı kamera uygunluğu göstermez. Her tur 849 ölçüm, her motor üç tur. İlk on ölçüm zaman istatistiği dışında. Tablo üç turdaki ortancaların ve 95. yüzdeliklerin ortancasını verir. Görüntü aktarımı, tarayıcı, başlangıç ve kamera sürücüsü dahil değildir.

| Çift görüntü | Ağ (ms) | Ölçüm ve takip (ms) | 95. yüzdelik (ms) | En yüksek süreç belleği (MiB) |
|---|---:|---:|---:|---:|
| da234c8 CPU | 13,31 | 33,46 | 40,95 | 143,34 |
| da234c8 TIDL8 | 1,50 | 21,71 | 28,94 | 150,59 |
| V6 CPU | 13,31 | 37,10 | 45,90 | 143,73 |
| V6 TIDL8 | 1,48 | 25,72 | 34,75 | 150,62 |

V6'da TIDL8 ile CPU’ya göre toplam süre %30,7 kısaldı. Yeni tanılama, önceki TIDL8 yoluna göre %18,5 ek süre gerektirdi. Her motorun kendi eski ve yeni ilk turunda seviye, durum, alarm ve ana süre izleri eşleşti. İki motor arasında iki ara durum farklıydı. İlk ön uyarı 40,4 sn, tek eşik olayı 64,2 sn. İlk turda ham ağ çıkışı incelendi. CPU’da tepe puanı 0,6 üzerinde olan 6.791 şeridin 6.240’ında TIDL8 ile tepe farkı en çok bir satırdı. Ortalama mutlak ham puan farkı 0,18546.

[5 Hz izleme kaydı](izleme.json) üç dosyada 175,64 saniye sürdü. 879 karenin 30’u kalibrasyona ayrıldı. 849 TIDL8 ölçümünde ortanca süre 26,01 ms, 95. yüzdelik 35,61 ms, en uzun işlem 39,27 ms oldu. Hiçbir işlem 200 ms sınırını aşmadı. Örneklenen en yüksek sıcaklık 43,38 °C idi. Bu kısa tekrar uzun süreli kararlılığı göstermez.

[Resmî betik durumu](durum.json) · [Sonuçlar](sonuc.json) · [Motor kaydı](ortam.json). Bu ayrı deneyde V5.9 standart yolu 500 TIDL8 çağrısında CPU’ya dönmedi. 430 görünür yapay karede ortalama mutlak hata 0,0812 cm. 60 susuz ve 10 kapalı karede ölçüm yok. Ölçümden sonra raporlar ve README eklendiği için ortam kaydındaki dosya özeti koşu anına aittir.

## Ne değişti?

- [Yüzey profili](../../src/dalga.py) her şeritte yerel kenarı arar. En az altı uyumlu şerit ve iki tarafta da destek gerekir. Sol ve sağ yükseklikler ile görüntü eğimini hesaplar. Art arda yön değiştiren eğimi yalpa olarak işaretler. Açı teknenin fiziksel yatış açısı değildir. 681 gerçek okumada yalnız 239 yeterli profil bulundu. Bu nedenle ana seviye kararını değiştirmedik.
- [Yapay piksel testi](yalpa-kart.json) 20 dizideki 1.100 kareyi, merkez konumu verilmeden standart algılayıcıya iletti. Aynı karelerde on yerel yükseklikte ortalama mutlak hata sabit yatay çizgiyle 0,30101 cm, profille 0,02599 cm. %91,4 kazanç yerel yüzey çizimine aittir. 20 dizinin son hareket sınıfı doğru çıktı. [CPU](rgb.json) ve [merkezi verilmiş daha kolay deney](sentetik.json) ayrıdır. Gerçek deniz deneyi yok.
- [Zaman serisi modeli](../../src/ongoru.py) 5 Hz’de 51 ardışık ölçümün eğimlerini kullanan 48 gizli birimli bir ağdır. 12.000 temel ve 16.000 kesintili yapay diziyle eğitildi. Geri sayım 30 sn ile sınırlı. 15 sn geçiş puanı kalibre edilmiş olasılık değildir. Sabit hız hesabı ile fark büyüdüğünde panel bu ayrılığı gösterir. Ana alarm ve pompa ek tahmini kullanmaz.
- [Doğrulama](sentetik.json) ayrı tohumlarda 800’er dizi kullandı. Her iki yöntem 675 ve 241 dizide birlikte tahmin verebildi. 30 sn içinde geçen 494 ve 189 dizide süre hatası sırasıyla 2,2514 → 1,6902 sn (%24,9 azalma) ve 3,6804 → 3,0235 sn (%17,8 azalma). On beş saniyelik geçişlerde yanlış pozitifler 102 → 30 ve 44 → 19, kaçırmalar 50 → 62 ve 4 → 14. Zor örneklerin çoğunda iki yöntem birlikte ölçüm veremedi. Tek gerçek dolumda yazılımın 64,2 sn bildiriminden önceki 30 sn içinde 48 ortak tahminde hata 6,22 → 8,84 sn oldu. Bu zaman fiziksel eşik etiketi değildir. Eski yöntem bu karşılaştırmada daha başarılı.
- [Kamera](../../src/saglik.py) aynı kareyi 3 yerine 2 saniyede bildirir. Üst bölgede belirgin doku bulunan örnekte uzun süren detay kaybı ile seçili kaymalar 1 sn’de, aşırı aydınlık ve karanlık ilk sorunlu karede yakalandı. Maskeleme, büyük hareket ve lens damlası her koşulda ayrılamaz. Sabit ve değişmeyen gerçek sahne de donma sayılabilir.
- [Panel](../../web/app.js) eksik ana okumaları, ayrı yardımcı değeri, ağ oylarını ve uygun olduğunda optik olarak elenmiş bölgeleri gösterir. Çift görüntüdeki oylar aday satırına aittir. Boş kapta bile oy görülebilir. Mac denemesinde 849/849 ölçüm adımında on şeridin puanı vardı. Önceden yalnız ortalama gösterildiği için oransal artış tanımsızdır.
- [Sanal pompa](../../src/pompa.py) doğrulanmış eşikte başlar, 12 cm eşiğinde 11 cm’ye inince durur, kayıp okumada askıya geçer. 4 L/dk varsayımıyla yalnız sanal hacmi toplar. GPIO bağlantısı yok. Üç kayıtta sırasıyla 0, 63, 0 etkin kare. Önceden pompa bulunmuyordu.

## Tekrar çalıştırma

Takım dizininde Python, NumPy ve ONNX Runtime ile çalıştırın.

```bash
python3 -B training/v6_sina.py
python3 -B training/yalpa_rgb.py cpu
python3 -B training/ongoru_egit.py yeni-ag.json
python3 -B training/izleme_sina.py klip.npz --out izleme.json
AQUA_MOTOR=cpu python3 -B src/server.py --port 8765 --telemetri akis.jsonl
```

[Üç turluk ölçüm betiği](../../training/kart_panel_kiyas.py) özel 849 karelik oturum içindir. Çalışma dizini altında `clips/v1.npz`, `clips/v2.npz`, `clips/v3.npz` ve `work/takimlar/bahriyazilim` bekler. Örnek komut `python3 -B work/takimlar/bahriyazilim/training/kart_panel_kiyas.py work cpu rapor 3`. Özel veriler dağıtılmadığından dışarıdan aynı ölçüm tekrarlanamaz. Farklı uzunluktaki girdilerde izleme_sina.py kullanılabilir. TIDL8 için [kart ortamını](../../KART.md) kullanın.

[İsteğe bağlı telemetri köprüsü](../../training/ida_kopru.py) ayrı süreçte çalışır. İkinci terminalde `tail -n 0 -f akis.jsonl | python3 training/ida_kopru.py` ile yerel çıktıyı okuyun. Yerel MQTT için paho-mqtt 2 ve 127.0.0.1 üzerinde broker, ROS 2 için rclpy ve std_msgs gerekir. Açıkça `--out mqtt` veya `--out ros2` seçildiğinde yalnız ölçüm mesajı yayınlanır. Görüntüler ve sanal pompa komutları iletilmez. Bu oturumda yalnız yerel dönüştürme test edildi.
