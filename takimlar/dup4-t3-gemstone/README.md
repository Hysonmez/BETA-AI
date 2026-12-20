# AssemblyVision

AssemblyVision, DUP4 T3 GEMSTONE takımının projesidir. Redüktör alt montajında eksik pul veya segman, kısmi oturmuş rulman, sıra ihlali ve doğrulanmadan kapatmayı kart üzerinde, ağ bağlantısı olmadan ayırt etmeyi hedefler. Kısmi oturmuş rulman (E02) geliştirme aşamasındadır. Ölçüm kodu vardır; kalibrasyon ve rulman toleransı ölçülmediği için üretim yolunda E02 yazılmaz ve rulmanın oturma durumu `UNKNOWN` kalır. Geliştirme yolunda operatör onaylı E02 vardır: `src/decision/operator_onay.py`, demo `py -3 src/evaluation/rulman_onay_demo.py`.

## Problem ve kullanım senaryosu

Manuel montajda eksik, yanlış veya kısmi yerleşen parça sonraki katmanın altında kalır. Son kontrolde ortaya çıkan hata gereksiz söküm ve yeniden işleme üretir. Sistem tek kamerayla operatöre hata kodu, gerekçe ve en az işlemli düzeltme adımı gösterir. Çıkarım T3 Gemstone O1 üzerinde, ağ bağlantısı olmadan yapılır. Sistem emniyet kontrolünün yerine geçmez.

Karar döngüsü Predict, Detect, Recover ve Verify'dır. Ana metrik karar noktası bazlı Micro F1'dir. Bir oturumda birden fazla hata kodu bulunabildiği için oturumun tamamına tek etiket verilmez. Protokol `docs/EVALUATION_PROTOCOL.md` içindedir. Mimari `docs/PROJECT_ARCHITECTURE.md`, algoritma sınırları `docs/ALGORITHMS.md` dosyasındadır.

## Donanım düzeneği

Tek enerjisiz montaj düzeneği ve tek sabit kamera hedeflenir. Kamera USB UVC veya MIPI olacaktır. Kamera henüz bağlanmadığı için düzenek fotoğrafı `docs/` altında yoktur.

Kart: T3 Gemstone O1, AM67A. Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve t3-gem-o1-edgeai 11.0. Jüri kutu değerlendirmesi 20 Aralık 2026'da `o1-02` kartında internetsiz çalıştırıldı; kayıt `docs/O1_CPU_KAYITLARI.md` ve `o1-sonuclar/2026-12-20-juri-tam/` içindedir. Aynı akşam `o1-05` kartında 5 karelik canlı çıkarım denemesi ARM CPU üzerinde yapıldı; kayıt `o1-sonuclar/2026-12-20-2305-canli-demo-deneme/` içindedir. Kamera kartta henüz denenmedi. Ayrıntı `docs/O1.md` ve `docs/O1_TEST.md` içindedir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Jüri sözdizimi Python 3.10'dur.

Komutlar takım klasöründen çalışır: `takimlar/dup4-t3-gemstone`. Windows geliştirmede `py -3` kullanılabilir. Jüri ve Linux komutları `python3` kullanır.

### Kurulum

`requirements.txt` sabit sürümlü çalışma zamanı paketlerini kurar: NumPy, OpenCV headless, jsonschema ve ONNX Runtime. O1 kartında (aarch64) NumPy ve ONNX Runtime kurulmaz; kartın TI paketleri kullanılır. Eğitim paketleri bu dosyada yoktur. `apt.txt` kurulacak satır içermez.

```bash
python3 -m pip install -r requirements.txt
```

Windows:

```bash
py -3 -m pip install -r requirements.txt
```

aarch64 O1 üzerinde `onnxruntime` satırı ortam işaretiyle atlanır. Karttaki TI ONNX Runtime üzerine pip `onnxruntime` kurulmaz. Jüri sanal ortamı `--system-site-packages` ile açılır.

### Çalıştırma

Operatör ekranı yalnız `127.0.0.1` üzerindedir. Varsayılan kapı 8765'tir. Bu komut `configs/gelistirme_model.json` içindeki aktif modeli kullanır. Aktif değer `v21`dir.

```bash
python3 src/ui_server.py --kayit kayitlar --port 8765
```

Adres `http://127.0.0.1:8765/ui/index.html` olur.

### Demo

Pul demonstrasyonu V20 CPU ONNX kullanır: `gelistirme/v20/v20_cpu/v20_best.onnx`. Sentetiktir. O1 kaydı değildir. V21 seçimi bu demonstrasyonu değiştirmez.

```bash
python3 src/ui_server.py --kayit kayitlar/ui-canli --port 8791
```

Adres `http://127.0.0.1:8791/ui/demo.html` olur. Üç senaryo başarılı düzeltme, süren hata ve belirsiz görüntüdür.

### Değerlendirme

Jüri girişi `degerlendir.sh` dosyasıdır. Bu betik `TEST_SETI`, `TAKIM_DIZINI` ve `CIKTI_DIZINI` değişkenlerini okur ve V19 modelini çalıştırır: `model/v19_best.onnx`.

```bash
python3 src/degerlendir.py --test-seti test-seti --model model/v19_best.onnx --sonuc sonuc.json
```

Jüri komutu repo kökündendir:

```bash
sudo python3 olcum/calistir.py --takim dup4-t3-gemstone
```

Şablon denetimi skor üretmez:

```bash
python3 olcum/kontrol.py --takim dup4-t3-gemstone
```

`calistir_v13.py` karar noktası hazırlık çalıştırıcısıdır. Jüri girişi değildir. Gerekli argümanlar `--test-seti` ve `--cikti`dır. Aynı değerler `TEST_SETI` ve `CIKTI_DIZINI` ortam değişkenlerinden de okunur. İsteğe bağlı `--model` veya `MODEL_DIZINI` model klasörünü verir. Argüman yokken komut çıkış 2 verir ve `sonuc.json` yazmaz.

```bash
python3 src/evaluation/calistir_v13.py --test-seti test-seti --cikti <klasör>
```

`degerlendir_v13.sh` aynı `TEST_SETI` ve `CIKTI_DIZINI` değişkenlerini okur. Jüri girişi `degerlendir.sh` olarak kalır.

Sözleşme denetimi:

```bash
python3 tests/test_contracts.py
```

Teslim belgeleri `MODEL_KARSILASTIRMA.md`, `TEST_RAPORU.md`, `O1_TEST_RAPORU.md`, `SISTEM_MIMARISI.md`, `KURULUM.md`, `SINIRLILIKLAR.md` ve `docs/EGITIM_VE_KART.md` dosyalarıdır. YOLO kutu F1, segman F1 ve karar Micro F1 ayrı tutulur. Eğitim ortamı ile kart çıkarımı ayrı belgelenir.

## Model

- **Mimari:** YOLO11n. Giriş 320×320. Parça sınıfları mil, rulman, pul, segman ve kapaktır. Montaj durumu model sınıfı değildir. Kısmi oturma, kalibrasyon doğrulanırsa OpenCV ile ölçülecektir. Kalibrasyon yokken `gap_mm` null kalır.
- **Model biçimi:** Eğitim PyTorch ve Ultralytics ile yapıldı. Kart aktarımı ONNX ve ONNX Runtime, hızlandırıcı yolu TIDL olarak seçildi. TIDL artefaktları PC'de derlendi; artefakt dosyaları depoda yoktur, SHA-256 özetleri `o1-sonuclar/2026-12-20-1640-c7x-tidl-cozum/pc-emulasyon/` altındadır.
- **Model dosyaları ve komut eşlemesi:**
  - V19 jüri ve kutu değerlendirmesi: `model/v19_best.onnx`, SHA256 `a83b130f5a8a6d924443677f83c9f02dcc7f1b1151b33be21776d7303e35229d`. `degerlendir.sh` ve `src/degerlendir.py` bu dosyayı çalıştırır. Eğitim ağırlığı `model/v19_best.pt` dosyasıdır.
  - V20 pul demonstrasyonu: `gelistirme/v20/v20_cpu/v20_best.onnx`, SHA256 `9027b27b68c531c20fd871dc2c35c9cae3e50bd9b227b87354a3f3fee33939af`. `src/vision/donanim.py` bu dosyaya sabitlenmiştir. `ui/demo.html` bu modeli kullanır.
  - V21 ürün ve geliştirme modeli: `gelistirme/v21/kosu/v21_best.onnx`, SHA256 `9153252f988aff397ee9b1b6d08577b6678e0f353d5b2778858f14fab0c32fbd`. `configs/gelistirme_model.json` aktif değeri `v21`dir. Operatör ekranı `src/ui_server.py` bu seçimi okur.
  - Üç dosya birbirinin yerine geçmez. V21 ürün modeli olması, jüri betiğinin V19 dosyasını kullanmasını değiştirmez. Şartname metriği takımın `degerlendir.sh` betiğine bırakır.
  - Deneysel 416×416 dedektörler: `model/yolo79-v2/` (ana ve alternatif ağırlık) ve ondan 10 tur ek eğitimle türeyen `model/yolo104/`. Jüri betiği, operatör ekranı ve demo bunları kullanmaz. O1 ve TIDL üzerinde denenmedi. Ölçümleri küçük, bağımsız olmayan doğrulama kümelerindendir; ayrıntı her klasörün `README.md` dosyasındadır.
- **Görev türü:** Parça kutusu tespiti. Jüri betiği kutu F1 yazar. Karar noktası hata kodu ayrı katmandadır.
- **Başarım metriği ve gerekçesi:** Jüri `degerlendir.sh` kutu F1 kullanır; IoU 0,50 ve güven eşiği 0,50. Ürün hedefi karar noktası bazlı Micro F1 olarak durur. Aynı anda birden fazla hata kodu olabildiği için tek oturum etiketi kullanılmaz. MCRA başarısı ve Verify F1 dışındadır. Kutu F1, karar Micro F1 değildir.
- **Eğitim verisi:** V19 eğitim verisi 2.026 eğitim ve 172 doğrulama görüntüsüdür. Video paylaşım izinleri doğrulanmadığı için bu görüntüler depoya konmaz; yerelde `training/v19/veri` altında durur. Ayrıntı `training/v19/OKU.md` içindedir.
- **Test verisi:** `test-seti/` V19 test bölümünün 301 görüntüsüdür; biçim YOLO kutu etiketidir (`goruntuler/`, `etiketler/`, `siniflar.txt`). Test bölümü eğitimden ve doğrulamadan ayrı tutuldu. 20 Aralık 2026'da 2.026 eğitim ve 172 doğrulama görüntüsüyle SHA-256 ve dosya adı karşılaştırması yapıldı; ortak dosya 0'dır. Bu karşılaştırma birebir kopyayı dışlar, aynı çekimden gelen benzer kareleri dışlamaz. Karar noktası Micro F1 için sıralı oturum ve `expected.json` henüz yoktur.
- **Eğitim süreci:** Şartname eğitimi kişisel bilgisayar, GPU veya bulutta serbest bırakır. Ortam, donanım, süre ve parametreler `docs/EGITIM_VE_KART.md` içindedir. V19 jüri modeli CPU üzerinde, V18 ağırlıklarından iki epoch ek eğitimdir. İlk 15 katman sabittir. Kayıtlı süre 190,573 saniyedir. V20 pul modeli kişisel bilgisayar CPU’sunda 30 epoch sürmüştür. V21 aktif modeli kişisel bilgisayar CPU’sunda 30 epoch sürmüştür: batch 16, imgsz 320, freeze 5, AdamW, lr0 0.0003, kayıtlı süre 6422,54 saniye. V21 Colab çıktısı ayrı bir ağırlıktır ve ürün modeli değildir. V22 hedef adayı RTX 5070 Ti Laptop GPU üzerinde eğitilmiştir; ürün modeli değildir. Betikler `training/v19` içindedir. Kartta eğitim zorunlu değildir. Eğitim bağımlılıkları `training/v19/requirements.txt` ve `requirements-egitim.txt` içindedir.
- **Hızlandırıcıya derleme:** Seçilen yol TIDL'dir. V19 ONNX, PC'de `tidl_tools` 11_00_00_00 ile 8-bit nicemlemeyle derlendi (aday A). 320 düğümün 293'ü iki alt grafta C7x'e, kalanı ARM CPU'ya düştü. Yedek aday B, `model.10` C2PSA dikkat bloğunu CPU'da bırakır (281/320). Aynı model `tidl_tools` 11_00_06_00 ile 16-bit çıkış başlarıyla da derlendi; bu artefakt kartta C7x'i kilitlediği için bırakıldı. Ayrıntı ve kök neden `o1-sonuclar/2026-12-20-1640-c7x-tidl-cozum/analiz/KOK_NEDEN.md` içindedir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Teslimdeki jüri yolunda hızlandırıcıda çalışan katman yoktur. O1 jüri koşusunda YOLO çıkarımı dahil tüm adımlar ARM CPU üzerinde ONNX Runtime `CPUExecutionProvider` ile çalışır. TIDL aday A'da hedef ayrım şudur: YOLO grafının 293/320 düğümü iki alt grafta C7x'te; kalan 27 düğüm, kutu süzme, geometri, DAMA, ADG ve MCRA ARM CPU'da. Düğüm listesi derleme çıktısındaki `allowedNode.txt` dosyasıdır. Aday A kartta doğrulanamadı: 20 Aralık'taki ikinci kart oturumunda (`o1-05`) C7x_2 IPC kanalı açılmadı ve TI'ın hazır zoo modeli bile çalışmadı; V19'a geçilmedi. Kayıt `o1-sonuclar/2026-12-20-2025-o1-05-tidl-baska-oturum/` içindedir. Kart çıkarımı ve hızlandırıcı performansı eğitim ortamından ayrı değerlendirilir.
- **Hazır model kullanıldıysa:** Ultralytics YOLO11n başlangıç ağırlığı kullanıldı. AGPL-3.0 koşulları geçerlidir.

## Sonuçlar

Satırlar ölçüm yerini yazar. O1 satırları kart üzerindeki jüri koşusundandır; diğerleri geliştirme makinesindeki çıkarımdır. Eğitim süresi ve eğitim GPU’su bu tablolara yazılmaz. Fiziksel ölçüm, sentetik oturum ve O1 ölçümü birbirine karıştırılmaz. TIDL ve karar noktası Micro F1 ölçülmedi. Ölçülmeyen değer yazılmaz. Eğitim ortamı `docs/EGITIM_VE_KART.md` içindedir.

### V19 jüri kutu F1

20 Aralık 2026'da jüri komutu `sudo python3 olcum/calistir.py --takim dup4-t3-gemstone` O1 kartında çalıştı: `o1-02`, Ubuntu 22.04.5, `t3-gem-o1-edgeai` 11.0, `t3-onnxruntime` 1.15.0, internetsiz `degerlendir.sh`, commit `b3a3b94`. Durum `basarili`. Kurulum 25,7 sn, çalıştırma 136,5 sn. Çıkarım ARM CPU üzerindedir; TIDL kullanılmadı. Kutu F1 karar Micro F1 değildir.

| | Değer |
|---|---|
| Kutu F1 (IoU 0,50, güven 0,50, koşullu rulman dönüşü) | 0,99884 |
| Doğru / fazla / kaçan kutu | 1296 / 2 / 1 |
| Önceki tek geçiş | 0,99807 ve 1295 / 3 / 2 |
| FPS (O1 ARM CPU, jüri koşusu) | 2,27 |
| Gecikme ortalama / p95 (ms, O1 ARM CPU) | 440,1 / 759,9 |
| Süreç tepe belleği (O1, MiB) | 117,9 |
| FPS (yerel CPU, kayıtlı koşu) | 57,0 |
| Gecikme ortalama / p95 (ms, yerel CPU) | 17,5 / 30,2 |
| Süreç tepe belleği (yerel, MiB) | 136 |
| TIDL (O1 kartı) | ölçülmedi; C7x oturumu tamamlanmadı |
| Kutu F1, TIDL aday A (PC, x86 TIDL emülasyonu) | 0,99614 (1291 / 4 / 6) |
| Karar noktası Micro F1 | ölçülmedi |

### V20 pul demonstrasyonu

V20 CPU pul oturumu ayrı bir yerel sentetik kayıttır. Temsilî test reçetesi kullanılır. `gercek_basari` yanlış kalır. Bu tablo V19 kutu F1 değeri değildir ve O1 sonucu değildir.

| | Değer |
|---|---|
| Kaynak | Bu bilgisayar, CPU, sentetik görüntü |
| Model | V20 CPU ONNX |
| Başarılı oturum doğrulaması | SUCCESS, gerçek başarı hayır |
| FPS / P95 (ms) / RAM | 4,40 / 319,99 / 149,6 MiB |

### V21 ürün modeli

Güncel ürün modeli V21'dir. Dosya `gelistirme/v21/kosu/v21_best.onnx`, SHA256 öneki `9153252f988aff39`. Bu seçim jüri V19 dosyasının yerine geçmez. V21 için bu teslimde yeni kutu F1 ölçülmedi. 130 karelik sentetik uzun oturumda V21 segman kararı dolu sınıfında F1 0,0000 verdi. Deneysel OpenCV iki gözlem yolu dolu segman F1 değerini 0,9091 ölçtü. Bu sayı karar Micro F1 değildir. Aynı koşuda eksik segman kararı oluşmadı. E01 ham FN 36, eksik karenin her birini hedef sayan ölçümdür. Sözleşme ve protokol karar noktası sayısı 0'dır. Ayrıntı `TEST_RAPORU.md` içindedir.

Kanıt yetmeyen karede arayüz hata kodu yazmadan gözlem talebi gösterir. Talep E01 veya MCRA planı değildir.

Hızlandırıcılı ve yalnız CPU karşılaştırması kartta yapılmadı. PC'deki x86 TIDL emülasyonunda aynı 301 görüntüde 8-bit aday A, CPU ONNX'e göre F1'i 0,99884'ten 0,99614'e düşürdü (doğru kutu 1296'dan 1291'e). Emülasyon sayısal doğruluğu gösterir; süresi kart hızını göstermediği için hız kazanımı yazılmaz. Kayıt `o1-sonuclar/2026-12-20-1640-c7x-tidl-cozum/kart-disi-test/README.md` içindedir. Kart çıkarımı eğitim ortamından ayrı bekler.

## Demo videosu

[DUP4 T3 GEMSTONE – AssemblyVision O1 canlı çıkarım](https://youtu.be/owXIzwqO_Js)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Özgün katkı, tek redüktör alt montajında dört hata kodunu karar noktası Micro F1 ile ölçmek ve en az işlemli düzeltmeyi eşit maliyetli aramayla önermektir. Ayrıntı `docs/PROJECT_ARCHITECTURE.md` içindedir.

## Kullanılan yapay zekâ araçları

Takım iç belgeleri, veri sözleşmesi ve bu README, Cursor içindeki Grok ile hazırlandı. Model eğitimi bu araçla yapılmadı.

## Takım ve lisans

- **Takım:** DUP4 T3 GEMSTONE
- **Takım Kaptanı:** Busenuryurdakul
- **Üyeler:** gokayys (görsel bulma desteği), bpengineer ve tabareksaa (YOLO eğitimi, operatör ekranı ve araştırma desteği)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Takım kodu MIT lisansındadır. Ultralytics YOLO11n başlangıç ağırlığı ve ondan türeyen ONNX dosyaları AGPL-3.0 kapsamındadır. MIT metni bu ağırlıkların lisansını değiştirmez. Depodaki türev ağırlıklar `model/v19_best.onnx`, `model/v19_best.pt`, `gelistirme/v20/v20_cpu/v20_best.onnx`, `gelistirme/v21/kosu/v21_best.onnx` ile `model/yolo79-v2/` ve `model/yolo104/` altındaki `best.onnx` ve `best.pt` dosyalarıdır; AGPL-3.0 metni `licenses/AGPL-3.0.txt`, eğitim betikleri `training/v19/` içindedir. Görüntü yığını OpenCV (Apache-2.0) ve NumPy (BSD-3-Clause)'dir. Aktarım yığını ONNX (Apache-2.0) ve ONNX Runtime (MIT; kartta TI derlemesi `t3-onnxruntime`) olur. Eğitim PyTorch (BSD tarzı) ve Ultralytics (AGPL-3.0) ile yapıldı. Hızlandırıcı derlemesi TI `edgeai-tidl-tools` (Texas Instruments Text File License) ile yapıldı; kart sağlık testinde TI model zoo YOLOX nano lite çalıştırıldı, ürün yolunda kullanılmaz. `jsonschema` (MIT) şema denetimi içindir. Üçüncü taraf hazır montaj veri seti kullanılmadı. Yardımcı Wikimedia fotoğraflarının atfı `THIRD_PARTY_NOTICES.md` içindedir. Ayrıntı `docs/LICENSE_AND_DEPENDENCIES.md` içindedir.