# Yedi yapay sınama dizisi · 500 kare

Ana puan `yapay/` ve `ek/` klasörlerindeki yedi diziden hesaplanır. Test görüntülerinin hiçbiri gerçek kap deneyinden alınmadı. Öğrenme ağırlıkları ve TI kalibrasyonu için bu diziler kullanılmadı. İlk dört dizi geliştirmede de görüldü. Zorlayıcı üç dizi model sabitlendikten sonra eklendi.

Kök dizinde test klibi varsa ana sonuç yalnız bu kliplerden hesaplanır. Yapay sonuçlar çıktı dizininin `yapay/` altına yazılır. Test klibi yoksa ana sonuç yapay provadır. Grubu ortam.json dosyasındaki veri_grubu alanından kontrol edin.

## Ayrı gerçek dolum ölçümü

[Gerçek kayıt deneyi](../docs/a3k/README.md) için `gercek/a3k.npz` yalnızca anonim RGB alanını, zamanı ve iki ölçek değerini içerir. İnsan görüntüsü ve ses yoktur. Etiket dosyası çıkarımlar tamamlandıktan sonra açılır. Ana ölçümün ardından çalışır ve çıktısını `gercek/` altında ayrı tutar. Ekip tarafından çekilen bu kesit proje lisansı kapsamındadır.

## Yapay prova kayıtları

Bu dört dizi yalnızca yazılım ve kart uyumluluğu içindir. Gerçek su ölçümü içermez. [Üretici](../training/prova.py) modelden ve eğitim kodundan bağımsızdır. Her dosyada 5 Hz hızında 80 RGB kare vardır. Görünür yükseklik 16 cm, deney eşiği 12 cm olarak tanımlandı.

| Dizi | Girdi | Beklenen davranış |
|---|---|---|
| durgun | 5 cm sabit seviye | Geri sayım yok |
| dolum | 2 saniye sonra 0,83 cm/sn yükseliş | Eşiğe yaklaşma ve eşiği geçme |
| dalga | 7 cm çevresinde mekânsal dalga | Geçici dalgada sürekli yükselme uyarısı yok |
| kesinti | Yükseliş içinde 7-9 saniye arası görüntü kapalı | Ölçümü bırak ve zaman geçmişini sıfırla |

Sıkıştırılmış NumPy dosyalarında `rgb` dizisi N×H×W×3 uint8, `t` artan saniye, `ref_cm` cetvel karşılığı, `span` ve `limit` santimetredir. Çizgi görünmüyorsa referans NaN olur. V4 kayıtlarında ayrıca su_yok maskesi vardır. Susuz karelerde maske doğru, kapalı görüşte yanlıştır. Ölçüm kodu referans değerlerini yalnızca puanlama sırasında kullanır. Her klipte zaman geçmişi sıfırlanır. Üretim için proje dizininde `python3 training/prova.py` çalıştırılır. Bu komut aynı adlı dört yapay dosyayı yeniden yazar.



Dalga kaydında 7 cm durgun denge seviyesi referans alınır. Anlık yerel yüzey bu değerden farklı olabilir. Hata, denge seviyesini izleme hatasıdır.

V5.2 optik filtresi tasarlanırken bu dizilerdeki hatalar incelendi. Yedi dizi bu nedenle regresyon kontrolüdür. [Farklı koşullardaki ek sınamalar](../docs/o1-03-v52/README.md) ayrı raporlanır.

## Zorlayıcı sınamalar

[Üretici](../training/sinir_seti.py) 20261218, 20261219 ve 20261220 tohumlarını kullanır. Komut `python3 training/sinir_seti.py` 5 Hz, 12 saniye, 16 cm ölçek ve 12 cm eşikle `ek/` dizinindeki üç kaydı yeniden oluşturur.

| Dizi | Etiket | Sınanan durum |
|---|---|---|
| egik | Merkezde 4 + 0,71 × t cm | Eğimli dolum, dalga ve parlak dikey bant |
| yansima | 8,4 + 0,3 × sin(1,3 × t) cm | Parlak yüzey ve yanıltıcı yatay iz |
| golge | Su yok, ref_cm boş | Kuru yüzeyde hareketli gölge ve kalıcı çizgi |

430 görünür kareden okunamayanlar da ana paydada kalır. Kalan 10 kapalı ve 60 kuru karede sahte okuma sayılır. Tek bir eşik alarmı birçok kare sürebildiği için yanlış olay sayısını kare sayısından ayrı raporluyoruz. [Olay tanımı](../src/olay.py).

Bu paket bağımsız gerçek ortam doğrulaması içermez. Sonradan gerçek kayıt eklenirse aynı fiziksel dolumun farklı kurgularını tek grupta tutmak gerekir. Video özeti yalnızca birebir kopyayı yakalar.
