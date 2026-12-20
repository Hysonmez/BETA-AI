# Sistem entegrasyonu

`src/app.py` dört çalışma mesajını mevcut şemalarla taşır. MCRA, Recover ve Verify `src/recovery` içindeki `kurtar` ve `dogrula_plani` çağrılarıdır. O1 kaydı `edge.healthcheck.denetle` sonucudur. Bu katman o modülleri yeniden yazmaz.

## Modlar

`representative` örnek mesaj ve `role` değeri `representative` olan test reçetesi kullanır. Ortam `test` olarak gider. Üretilen kayıt temsilîdir.

`production` model, kamera, görüntü modülü, karar motoru veya doğrulanmış üretim reçetesi eksikse durur. Observation ve Decision üretilmez. Bu makinede kamera açılmadı, V1.3 modeli yok ve üretim reçetesi doğrulanmadı. O1, TIDL ve model başarısı yazılmaz.

## Entegrasyon noktaları

`GorselBaglanti.gozlem` Tebarek'in görüntü modülünün yeridir. `KararBaglanti.karar` Birce'nin karar motorunun yeridir. İkisi de bu depoda algoritma içermez.

## Akış

Gözlem ve karar aynı oturum ve aynı karar noktasına bağlanır. Zaman damgası geriye gidemez. Recovery mesajı yoksa `neden` saklanır. `PLAN_FOUND` uygulanmış düzeltme değildir. Verify, plandan sonra zamanı daha büyük yeni gözlem ve yeni karar gelmeden sonuç yazmaz.

JSON kayıtları `oturum/karar_noktasi/` altındadır. `expected.json` ve `evaluation_only` rolü bu katmana giremez.

Operatör ekranı `src/ui_server.py` ile yalnız `127.0.0.1` üzerinden bu JSON kayıtlarını okur. `expected.json` sunulmaz. `PLAN_FOUND` uygulanmış düzeltme olarak gösterilmez. Kamera, model ve O1 çıkarımı bu bağlantıda yoktur. V1.3 değerlendirme hazırlığı `degerlendir_v13.sh` içindedir. Jüri girişi `degerlendir.sh` olarak kalır. Micro F1 hesabı değişmez. Bu depoda resmî `sonuc.json` üretilmez.
