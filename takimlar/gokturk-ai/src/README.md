# src/

Kart (T3-GEM-O1) üzerinde çalışan kod. Çıkarımın tamamı O1'in işlemcisinde yapılır; kurulumdan sonra internet gerekmez.

| Dosya | Görevi |
|---|---|
| `degerlendir.py` | Jüri değerlendirmesi: üç modeli `test-seti/` ile çalıştırır, `sonuc.json` yazar (`degerlendir.sh` çağırır) |
| `gemswarm_canli.py` | Canlı uygulama: STM32 raporlarını FTDI/seri porttan okur, optik modeli çalıştırır; `--http` ile 3B dünyayı sunar ve `POST /rf` (RF modeli), `POST /tespit` (YOLOv8n) uç noktalarında diğer iki modeli çalıştırır |
| `optik_tahmin.py` | Optik model için özellik çıkarımı ve sınıflandırıcı |
| `iha_tespit.py` | YOLOv8n ön işleme (letterbox), çıkarım ve NMS |
| `3b_dunya/` | Tarayıcıda açılan 3B sürü dünyası (three.js). Kanal seçimi, güvenli iniş ve görselleştirme burada; model çıkarımı yapmaz, sonuçları karttan HTTP ile alır |
| `canli_gereksinimleri.txt` | Yalnızca canlı uygulamanın ek paketleri (pyftdi, pyusb, pyserial) |

Kartta `ftdi_sio` çekirdek sürücüsü yoksa `--port ftdi` seçeneği FT232R'yi `pyftdi` ile kullanıcı alanından açar (root gerekir).
pip'i olmayan bir kartta paketler `takimlar/gokturk-ai/lib/` klasörüne açılabilir; uygulama bu klasörü varsa kendiliğinden kullanır (repoda yoktur).

## Canlı optik karar

Sayaç alanı içeren üç rapor biriktiğinde son iki rapor aralığındaki paket artışı kontrol edilir (verici 10 paket/s gönderir).

- 6'dan az paket geldiyse (PDR < %30) HEALTHY veya DEGRADED kararı FAILED olur. Bu, sayaç en baştan hiç artmıyorsa da geçerlidir.
- En az 6 paket geldiyse (PDR ≥ %30, etiketteki KOPUK sınırı) FAILED kararı DEGRADED olur.
- Diğer durumlarda model kararı korunur.
- Alıcı sayaç alanı göndermiyorsa denetim uygulanmaz.

## Sayaç kesintileri

Sayaç denetimi son üç geçerli sayaç okumasının ilk ve son değerlerini karşılaştırır. Raporlar 1 Hz hızında kesintisiz gelirse iki aralık 2 saniye sürer ve 10 Hz vericide 6 paket %30 PDR’ye karşılık gelir. Sayaç alanı eksikse o raporda yalnız model karar verir. Önceki okumalar saklandığı için sayaç geri geldiğinde pencere 2 saniyeyi aşabilir. Sabit 6 paket eşiği bu durumda düşük teslim oranını olduğundan iyi gösterebilir.
