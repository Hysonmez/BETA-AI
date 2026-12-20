# kilcal: O1 üzerinde PCB kusur tespiti (EfficientAD-S, TIDL)

Baskılı devre kartı (PCB) görüntülerinde kusuru bulan ve yerini ısı haritasıyla gösteren bir model yaptım. Model yalnız kusursuz kartlarla eğitildi. Çıkarımın tamamı T3 Gemstone O1 kartında, internetsiz çalışıyor ve ağ hesabının yaklaşık %98'i kartın C7x/MMA hızlandırıcısında yapılıyor. Modeli hızlandırıcıya, TI'ın C7x için derleyici ve çalışma zamanı olan TIDL ile derledim.

Jüri betiğiyle (`olcum/calistir.py`, `test-seti/` içindeki 240 görüntü) kartta görüntü AUROC 0,9881 ölçtüm; görüntü başına süre yaklaşık 0,9 sn. Aynı paket üç ayrı kartta birebir aynı doğruluğu verdi. README'deki her iddianın kaynak dosyası ve nasıl yeniden üretileceği [`docs/kanit/KANIT.md`](docs/kanit/KANIT.md) içinde.

## Problem ve kullanım senaryosu

Elektronik üretimde PCB'lerin görsel kontrolü çoğunlukla insan gözüyle ya da pahalı AOI (otomatik optik muayene) cihazlarıyla yapılıyor. Kusurlu örnek toplamak zor ve kusur türleri önceden bilinmiyor. Bu yüzden anomali tespiti seçtim: model yalnız kusursuz kartları öğreniyor, kusuru normalden sapma olarak buluyor ve her görüntü için bir skor ile bir ısı haritası üretiyor.

Çıkarımı kartta yapıyorum, çünkü üretim hattında görüntü buluta gitmeden kamera başında işlenmeli. Böylece gecikme azalıyor, ağ kesilince sistem durmuyor ve üretim verisi dışarı çıkmıyor. Tek bir düşük güçlü kart bir hatta yetiyor. Uygulama görüntü başına yaklaşık 1 sn'de karar veriyor.

## Donanım düzeneği

Kart T3 Gemstone O1 (TI AM67A / J722S: 4 Arm Cortex-A53 çekirdeği, 2 C7x DSP + MMA), yazılım T3 Gemstone OS Minimal v2026.1 ve t3-gem-o1-edgeai 11.0.

Uygulama görüntü kaynağını sırayla dener: CSI kamera (IMX219, MIPI CSI-2, TI Edge AI GStreamer hattı), USB/V4L2 kamera, klasör akışı (`canli.sh --kaynak oto|csi|usb|klasor`). Geliştirmeyi ve demoyu T3'ün uzaktan erişim kartlarında yaptım. Bu kartlarda kamera bağlı değil, bu yüzden demoda girdi kamera değil dosya: kart diskindeki görüntüleri kamera karesi gibi tek tek verdim.

Kart üstündeki HDC2010 sıcaklık ve nem sensörünü I2C üzerinden (Linux IIO) okuyorum. Canlı modda her karenin kaydına o anki sıcaklık ve nem yazılıyor (`canli.jsonl`: kare, skor, karar, süre, `sicaklik_c`, `nem_yuzde`; kart kaydı [`canli_o1-08_32kare.txt`](docs/kanit/canli_o1-08_32kare.txt)). Amacım muayene ortamını kayda geçirmek, ışık ya da ısı değişince kararları ortamla ilişkilendirebilmek. Sensör verisi modelin girdisi değil. ICM-20948 ve LPS22DF kartta I2C'de görünmediği için atlanıyor.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

İlk kurulum internet ister: `olcum/calistir.py` pillow 10.4.0'ı (`requirements.txt`) sanal ortama kurar, TIDL model arşivlerini `model/indir.txt` içindeki Hugging Face adreslerinden indirip SHA256 ile doğrular, `kurulum.sh` arşivleri açar. Sonrasında değerlendirme ve canlı mod internetsiz çalışır.

```bash
# Kurulum (requirements.txt, apt.txt, model/indir.txt'deki dosyaların indirilmesi ve kurulum.sh)
# Jüri yolu (olcum/calistir.py) bunları kendisi yapar. Elle kurulum (repo kökünden):
cd takimlar/kilcal
grep -v '^#' model/indir.txt | while read ad adres ozet; do
  wget -q -O "model/$ad" "$adres" && echo "$ozet  model/$ad" | sha256sum -c; done
./kurulum.sh                      # model/tidl16_pcbN.tar -> model/tidl16_pcbN/
sudo apt install python3-pil      # yalnız canlı mod için, bir kez (ya da internet varken ilk ./canli.sh)

# Uygulamayı çalıştırma (canlı mod: kamera ya da klasör akışı + kart sensörleri; TIDL root ister)
sudo -E ./canli.sh                                        # oto: CSI -> USB -> test-seti/goruntuler
sudo -E ./canli.sh --kaynak usb --kategori pcb1           # USB kamera
sudo -E ./canli.sh --kaynak klasor --fps 2 --son-kare     # kamerasız (uzaktan kart)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim kilcal
```

`degerlendir.sh` ayarları: `MODEL_TURU=tidl16` (varsayılan, C7x) ya da `MODEL_TURU=cpu_q8` (yalnız CPU, yedek INT8 ONNX). `SURE_BUTCESI_SN=1650`, süre sınırına (1800 sn) yaklaşılırsa kalan görüntüleri atlar ve `islenen_oran` değerini 1'in altında bildirir; `0` verilirse kapanır. Kartta tidl16 yaklaşık 250 sn, cpu_q8 yaklaşık 1.280 sn sürdüğü için bütçe hiç devreye girmedi.

`MODEL_TURU` verilmezse betik önce tek görüntüyle TIDL'i dener. TIDL açılmaz, hata verir ya da takılırsa yedek CPU modeline geçer ve bunu `sonuc.json`'a yazar (`yedege_gecildi: 1`, `tidl: 0`). Bunu ekledim, çünkü uzak kart bazı açılışlarda TIDL'i başlatamadı ve yeniden başlatınca düzeldi.

Kendi düzeneğinizde canlı mod eşiği: `python3 src/esik_hesapla.py --tur tidl16 --kategori pcbN --normal-klasor <kusursuz kareler>`.

## Model

- **Mimari:** EfficientAD-S (Batzner ve ark., WACV 2024). Hazır bir öğretmen ağı (PDN-S), onu taklit etmeyi öğrenen bir öğrenci ağı ve bir otokodlayıcıdan oluşur. Öğrenci kusurlu bölgede öğretmeni taklit edemez, aradaki fark anomali haritasını verir. Giriş 256×256 RGB, çıkış 64×64 harita. Görüntü skoru, 256'ya büyütülmüş haritanın en büyük değeri. Her PCB türü için ayrı model eğittim.
- **Model biçimi:** ONNX (opset 11) ve TI TIDL ile 16 bit derlenmiş artefaktlar (`tidl16`, teslim modeli). Yedek model ONNX INT8 (QLinearConv, onnxruntime statik nicemleme, `cpu_q8`). Nicemleme, ağırlıkları ve ara değerleri daha az bitle saklamak demek.
- **Model dosyaları:** `tidl16_pcb1..4.tar` (her biri 73,2 MiB; üç ağın ONNX dosyaları ve TIDL artefaktları) Hugging Face'te: [https://huggingface.co/manil-max/t3-efficientad-pcb](https://huggingface.co/manil-max/t3-efficientad-pcb). Adresler ve SHA256 özetleri `model/indir.txt` içinde (indirme kaydı [`hf_indirme_dogrulama.txt`](docs/kanit/hf_indirme_dogrulama.txt)). Yedek `cpu_q8_pcb1..4.onnx` (7,6-19,8 MB, her biri 50 MB'tan küçük) ve `model/esikler.json` repoda; bütün özetler [`model_sha256.txt`](docs/kanit/model_sha256.txt) içinde.
- **Görev türü:** görüntü düzeyinde anomali (kusur) tespiti ve piksel düzeyinde kusur haritası; test seti segmentasyon biçiminde.
- **Başarım metriği ve gerekçesi:** dört PCB türünün ortalama görüntü AUROC'u. AUROC, modelin rastgele bir kusurlu görüntüye rastgele bir normalden yüksek skor verme olasılığıdır. Eşikten ve kusurlu/normal oranından bağımsızdır, endüstriyel anomali tespitinde (MVTec AD, VisA) standart ölçüttür; üretimdeki eşik hatta ayrıca ayarlanır. Kusurun yerini ölçmek için piksel AUROC ve AU-PRO ekledim. AU-PRO, kusur bölgelerinin ne kadarının bulunduğunu yanlış alarm oranı 0,3'e kadar ortalar. `sonuc.json` içindeki `ek_metrikler` alanında tek havuz AUROC, PCB başına değerler, `tidl` (1 ise bütün ağ çağrıları TIDL ile) ve ağ gecikmesi de var.
- **Eğitim verisi:** VisA (Visual Anomaly, Amazon) veri setinin PCB1-PCB4 türleri. Yalnız resmî `split_csv/1cls.csv` dosyasında `split=train` olan kusursuz görüntüleri kullandım: PCB başına yaklaşık 811-815 eğitim ve 90 doğrulama görüntüsü. Etiket kullanılmıyor. Lisans CC BY 4.0, kişisel veri yok.
- **Test verisi:** `test-seti/` içinde 240 görüntü ve 240 maske var: her PCB'den 30 normal ve 30 kusurlu, tohum 2026, yalnız VisA'nın `split=test` satırlarından. Görüntüler `goruntuler/*.jpg` (uzun kenar 512 px, JPEG kalite 92), maskeler `maskeler/*.png` (1 kusur, 0 arka plan). Anomali tespitinde sınıf olmadığı için `siniflar.txt` yok. Kaynak yolları `test-seti/kaynak.json` içinde.

  Eğitim (3.614), doğrulama (360) ve test (240) kümelerinin kesişimini dosya adı ve SHA256 ile denetledim: 0 ([`kesisim.json`](docs/kanit/kesisim.json), [`kesisim_dogrulama.json`](docs/kanit/kesisim_dogrulama.json); betik `docs/kanit/uret/kesisim.py`). INT8 ve TIDL kalibrasyonunda da yalnız eğitim normallerini kullandım. Canlı mod eşiği, her PCB için ağın görmediği 90 doğrulama normalinin skorlarından ortalama + 3 standart sapma (EfficientAD doğrulama ayrımı, %10, sabit tohum); test etiketleri kullanılmadı.
- **Seçim yanlılığı açıklaması:** TIDL derleme düzenini dört düzen arasından kartta seçtim ([`varyant_secimi.csv`](docs/kanit/varyant_secimi.csv)). Seçilen düzende PCB2-4 öğrenci ağı kanal başına nicemleme ölçeğiyle (`quantization_scale_type 4`) derleniyor. Ölçüt test AUROC'u değil, TIDL haritasının CPU FP32 haritasıyla uyumuydu (korelasyon en az 0,95, etiketsiz); bu ölçütü kanal başına ölçekli düzenleri derlemeden önce yazmıştım. Test AUROC'u daha yüksek bir düzen (0,9889) ölçütü sağlamadığı için seçilmedi; seçilen düzen (0,9881) hiçbir PCB'de CPU FP32 sonucunu aşmıyor. Yine de uyumu `test-seti/` içindeki PCB başına ilk 10 görüntüde ölçtüm ve 240 görüntülük sonuçları seçim sırasında gördüm, bu yüzden sonuç hafif iyimser olabilir. Test dışı TIDL ölçümü yalnız canlı moddaki 8 bağımsız karede var (8/8 doğru, [`canli_bagimsiz_o1-02.txt`](docs/kanit/canli_bagimsiz_o1-02.txt)). Ağırlıklar, eğitim ayarları ve eşikler test setine bakılmadan belirlendi.
- **Eğitim süreci:** PC'de (x86, NVIDIA GPU, PyTorch) PCB başına 70.000 adım, batch 1, tohum 0; her PCB yaklaşık 1 saat. Betikler `training/` altında, hangi dosyanın hangi modeli ürettiği `training/ICERIK.txt` içinde. Öğrenci ve otokodlayıcıyı bu yarışmada sıfırdan eğittim, öğretmen hazır.
- **Hızlandırıcıya derleme:** Modeli ONNX'e aktardım (opset 11) ve TI edgeai-tidl-tools 11_00_06 ile AM67A için derledim: `tensor_bits 16`, eğitim normallerinden 16 kalibrasyon karesi, `c7x_firmware_version 11_00_00_00`, ReLU'lar `deny_list` içinde, öğretmen ve öğrenci ayrı ağlar (`training/donusum/tidl_derle.py`).

  8 bitte doğruluk korunmadı: PCB1'de 8 bit haritanın FP32 haritayla korelasyonu −0,42, görüntü AUROC 1,0'dan 0,67'ye düştü (PC'de emülasyon, [`nicemleme_8bit_emu.csv`](docs/kanit/nicemleme_8bit_emu.csv)). 32 bit artefakt kartta açılmadı. 16 bit, FP32 ile en az 0,999 korelasyon verdiği için onu seçtim. 8 bitteki kaybı gidermeye süre ayırmadım, hız yerine doğruluğu korudum.

  TIDL'de beş hata buldum. Her birini TIDL çıktısını katman katman CPU FP32 ile karşılaştırarak teşhis ettim (PC'de emülatör, kartta katman izi; `training/pc/emu_sg.py`, `emu_kiyas.py`). Yaptığım dönüşümler FP32 çıktısını değiştirmiyor.
  1. Kenar satır ve sütun farkı: dolguyu açık `Pad` düğümüne aldım, haritanın en dış 6 piksellik bandı skora katılmıyor.
  2. Kırpma katmanında satır aralığı hatası: Conv'ları kırpma üretmeyen biçime çevirdim.
  3. C7x bellek sınırı: öğretmen ve öğrenciyi iki C7x çekirdeğine böldüm, havuzlamayı Conv'a çevirdim.
  4. PCB2-4 öğrenci ağında kanal kayması: kanal başına nicemleme ölçeğiyle yeniden derledim.
  5. ReLU çıkışlı alt grafikte bozulma: ReLU'ları Arm'a bıraktım.

  Belirtiler, ölçümler ve çözümlerin ayrıntısı [`docs/tidl_notlari.md`](docs/tidl_notlari.md) dosyasında.
- **Hızlandırıcıda / CPU'da çalışan kısım:** C7x'te (TIDL) öğretmen (giriş normalizasyonu ve 4 Conv, 26,5 GMAC, C7x_1) ve öğrenci (4 Conv, 36,6 GMAC, C7x_2) iki çekirdekte eşzamanlı çalışıyor. GMAC, milyar çarpma-toplama işlemi demek. Toplam yaklaşık 63,1 GMAC, ağ hesabının %97,8'i ([`gmac.csv`](docs/kanit/gmac.csv)). Arm A53'te (onnxruntime CPU) ReLU'lar ve 2×2 havuzlama (alt grafik sınırlarında, yaklaşık 0,01 GMAC), öğretmen çıkış normalizasyonu, otokodlayıcının tamamı (1,41 GMAC, FP32) ve numpy ile harita son işlemi çalışıyor: fark kareleri, kanal ortalaması, ölçekleme, 256'ya büyütme, en büyük değer.
- **Hazır model kullanıldıysa:** öğretmen ağının (PDN-S) ağırlığı [nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD) deposundaki `teacher_small.pth` (Apache-2.0; ImageNet üzerinde WideResNet-101'den damıtılmış). Öğrenci ve otokodlayıcı benim eğitimim.

## Sonuçlar

T3 uzaktan erişim kartında (o1-03, internetsiz, 19.12.2026) `sudo python3 olcum/calistir.py` ile `test-seti/` üzerinde alınan `sonuc.json` değerleri ([`calistir/o1-03_2026-12-19_tidl16/`](docs/kanit/calistir/o1-03_2026-12-19_tidl16/)):

| | Değer |
|---|---|
| Görüntü AUROC (4 PCB ortalaması) | 0,9881 |
| FPS | 1,06 |
| Gecikme ortalama / p95 (ms) | 945 / 1.154 |
| Görüntü AUROC (240 görüntü tek havuz) | 0,9883 |
| Piksel AUROC / AU-PRO@0,3 | 0,9945 / 0,9448 |
| PCB1 / PCB2 / PCB3 / PCB4 görüntü AUROC | 0,9867 / 0,9867 / 0,9867 / 0,9922 |
| Toplam çalışma (240 görüntü) / kurulum | 257 sn / 19 sn |

Gecikme, görüntü başına ağ çıkarımı ve son işlem; yalnız ağ çağrısı ortalama 918,16 ms. Toplam çalışma `calistir.py`'nin ölçtüğü `calistirma_sn` (TIDL başlatma dahil); `sonuc.json` içindeki `toplam_sure_sn` (254,1 sn) yalnız görüntü döngüsü.

### Tekrarlanabilirlik

Aynı paketi üç ayrı kartta, her birinde temiz kurulumdan sonra internetsiz koştum. Bütün doğruluk metrikleri, PCB başına değerler dahil, üç kartta da yukarıdaki tabloyla birebir aynı çıktı. Yalnız süre %4 kadar oynuyor:

| Kart, tarih | Gecikme ort. (ms) | Çalışma (sn) |
|---|---|---|
| o1-08, 18.12.2026 | 887 | 240 |
| o1-03, 19.12.2026 | 945 | 257 |
| o1-02, 19.12.2026 | 884 | 242 |
| o1-03, 20.12.2026 (son kod) | 938 | 261 |

Son satırdaki koşuda modeller Hugging Face'ten indirildi ve kodda yedeğe geçiş vardı; önceki üç koşu bu ekten önceki kodla yapıldı. TIDL'i bilerek kapattığım denemede yedek model devreye girdi: 1.300 sn, görüntü AUROC 0,9797 ([`o1-03_2026-12-20_yedek_denemesi/`](docs/kanit/calistir/o1-03_2026-12-20_yedek_denemesi/)).

Çıktılar [`docs/kanit/calistir/`](docs/kanit/calistir/) altında, özet [`kart_kosulari.csv`](docs/kanit/kart_kosulari.csv) dosyasında. Son koşunun kodunun repodakiyle aynı olduğu [`olculen_kod_sha256.txt`](docs/kanit/olculen_kod_sha256.txt) ile denetlenebilir; `sonuc.json` içindeki `commit: null`, koşuları git deposu olmayan bir kopyadan yapmamdan. `training/ICERIK.txt` içindeki "247 s" aynı kartta bir önceki koşu ([`KANIT.md`](docs/kanit/KANIT.md)).

### Hızlandırıcı ile yalnız CPU karşılaştırması

Aynı 240 görüntüde tidl16 o1-03'te, cpu_q8 o1-08'de `olcum/calistir.py` ile ölçüldü; cpu_tam süresi kartta ölçülen görüntü başı süreden kestirim ([`cpu_karsilastirma.csv`](docs/kanit/cpu_karsilastirma.csv), hız katının hesabı da orada).

| | tidl16 (C7x + Arm) | cpu_q8 (yalnız Arm, INT8 ONNX) | cpu_tam (yalnız Arm, FP32) |
|---|---|---|---|
| Görüntü AUROC (ort.) | 0,9881 | 0,9797 | 0,9814 (PC'de ölçüldü) |
| Piksel AUROC / AU-PRO | 0,9945 / 0,9448 | 0,9919 / 0,9186 | 0,9928 / 0,9354 |
| Gecikme ort. / p95 | 945 / 1.154 ms | 5.245 / 6.707 ms | ~8.660 ms |
| 240 görüntü | 240-257 sn | ~1.280 sn | ~2.080 sn (1.800 sn sınırını aşar) |

FP32 sürüm kartta CPU ile süre sınırına sığmıyor, CPU'da sığan sürüm INT8 nicemlemeli cpu_q8. TIDL sürümü bu cpu_q8 sürümünden yaklaşık 5,2 kat hızlı ve doğruluğu cpu_q8'e göre düşmedi, hatta arttı. Nedeni: 16 bit TIDL FP32'ye yakın sonuç veriyor (kartta TIDL ve CPU FP32 haritaları arasında korelasyon dört türde en az 0,999, türe göre 10 görüntüde), INT8 nicemleme ise AU-PRO'yu belirgin düşürüyor.

Ağın %98'e yakını C7x'te olduğu halde hız 1 FPS civarında kalıyor. İki nedeni var: ReLU'lar alt grafik sınırında Arm'a dönüyor ve her dönüşte veri DDR belleğe gidip geliyor; otokodlayıcı da Arm'da FP32 çalışıyor.

### Üretim kararı ve sağlamlık

Bu ölçümleri kartta değil, ayrı bir bilgisayarda (Raspberry Pi 5) CPU ile yaptım: aynı tidl16 modelinin ONNX parçaları TIDL olmadan FP32 çalıştı. Kartla farkı küçük: `test-seti/` üzerinde PCB başına AUROC farkı en fazla 0,0022, kartta skoru kaydedilen 32 canlı karede korelasyon 0,99998, karar uyuşmazlığı 0/32. Bozulmalı görüntüleri kartta ölçmedim. Tablolar ve ham skorlar: [`docs/kanit/saglamlik/`](docs/kanit/saglamlik/SAGLAMLIK.md).

Teslim eşiğiyle (doğrulama normallerinden ortalama + 3σ) `test-seti/` üzerinde duyarlılık 0,88, yanlış alarm 0,06, F1 0,91 (TP 105 / FN 15 / FP 7 / TN 113). Yani 120 kusurlunun 15'i kaçıyor, en çok PCB2'de (7/30). Kaçan kusur daha pahalıysa eşik yine yalnız doğrulama verisinden seçilebilir: p90 eşiğiyle duyarlılık 0,98 (FN 2), yanlış alarm 0,11, F1 0,94. Test setine bakıp hiç kusur kaçırmayan eşik seçilirse yanlış alarm %20'ye çıkıyor; bu yalnız bilgi için, üretimde böyle seçilemez.

Sağlamlık için VisA test bölümünden PCB başına 80 görüntüye (yarısı `test-seti/` dışında) yapay bozulmalar ekledim ve 4 PCB ortalaması görüntü AUROC'u ölçtüm. Temiz görüntülerde 0,992 (%95 bootstrap aralığı 0,984-0,997). Model konum kaymasına dayanıklı: ±2° döndürmede 0,987 / 0,978, ±8 px ötelemede 0,942 / 0,983. Işığa ve odağa ise duyarlı: parlaklık ±%20'de 0,891 / 0,903, ±%40'ta 0,655 / 0,659; bulanıklık σ=1'de 0,888, σ=2'de 0,583, yani rastgele tahmine yakın. JPEG q30'da 0,814, kontrast ×0,7'de 0,852. Sabit eşikte ±%20 ışık yanlış alarmı %4'ten %32-44'e, σ=1 bulanıklık %87'ye çıkarıyor; ±%40 ışıkta ve σ=2 bulanıklıkta normallerin %91-100'ü kusurlu çıkıyor. En duyarlı tür PCB1 (±%20 ışıkta 0,68-0,73).

Bu yüzden üretimde sabit ışık (ışık kutusu, kilitli pozlama), sabit odak ve basit bir fikstür gerekiyor; eşik kurulumda yerinde çekilen normal karelerle `esik_hesapla.py` ile yeniden hesaplanmalı. Sınır: PCB başına 80 görüntü ve bozulmalar yapay, gerçek kamerayla ölçümün yerini tutmaz.

## Demo videosu

[YouTube'da izle](https://youtu.be/H1UE79-RmjU) (54 sn, liste dışı)

Video, T3'ün uzaktan erişim kartında (O1) tek parça, kesintisiz bir ekran kaydı. Forumdaki resmî cevaplara göre bu yeterli, kartın fiziksel görüntüsü zorunlu değil ([t/1110](https://community.t3gemstone.org/t/1110), [t/1090](https://community.t3gemstone.org/t/1090); alıntılar [`forum_video_izni.md`](docs/kanit/forum_video_izni.md)).

Girdi kamera değil, dosya: uzaktan erişim kartında kamera olmadığı için kart diskindeki VisA görüntülerini kamera karesi gibi tek tek veriyorum. HDC2010 sıcaklık ve nem sensörü canlı okunuyor. Canlı bölümdeki 8 görüntü VisA test bölümünden ama ne eğitimde ne de `test-seti/` içinde var; dosya adı ve SHA256 kesişimi kartta hesaplanıp ekranda gösteriliyor (prova kaydı [`canli_bagimsiz_o1-02.txt`](docs/kanit/canli_bagimsiz_o1-02.txt)).

Videoda sırasıyla kart kimliği ve TIDL hızlandırıcısı, modelin yüklenmesi, her görüntü için skor, karar (NORMAL/KUSURLU), süre ve ortam sensörü, en sonda jüri betiğinin sonucu görünüyor.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude: Kod yazarken, modelle ilgili işlemlerde ve belgeleri hazırlarken kullandım.

Gemini: Araştırma kısmında kullandım.

## Takım ve lisans

- **Takım:** kilcal
- **Takım Kaptanı:** manil-max
- **Üyeler:** bireysel katılım
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - VisA veri seti (eğitim ve `test-seti/`): Zou, Y., Jeong, J., Pemula, L., Zhang, D., Dabeer, O. *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022; [github.com/amazon-science/spot-diff](https://github.com/amazon-science/spot-diff). Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Değişiklikler: `test-seti/` görüntüleri uzun kenar 512 piksele küçültülüp JPEG (kalite 92) olarak kaydedildi, maskeler 0/1 PNG'ye çevrildi, dosyalar yeniden adlandırıldı. Seçim betiği `training/degerlendir/test_seti_sec.py`, kaynak yolları `test-seti/kaynak.json`.
  - EfficientAD yöntemi: Batzner, K., Heckler, L., König, R. *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*, WACV 2024.
  - nelson1425/EfficientAD ([github.com/nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD)): öğretmen ağırlığı `teacher_small.pth` ve kod yapısı referansı; Apache-2.0.
  - ONNX Runtime (kartta t3-onnxruntime 1.15.0, TIDL yürütme sağlayıcısı ile): MIT. TI edgeai-tidl-tools 11_00_06 (derleme) ve TIDL çalışma zamanı (t3-gem-o1-edgeai 11.0): BSD-3-Clause / TI lisansları.
  - PyTorch, torchvision (yalnız eğitim): BSD-3-Clause. ONNX: Apache-2.0. NumPy: BSD-3-Clause. Pillow 10.4.0: MIT-CMU (HPND).
