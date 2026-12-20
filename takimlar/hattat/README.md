# Atmosfer Hattat: Enerji hattını kendi denetleyen İHA beyni

T3 Gemstone O1, dron kamerasından gelen görüntüde elektrik direklerini ve izolatörleri kendi yapay zekâ
hızlandırıcısında (C7x/MMA, TIDL) internetsiz ve gerçek zamanlı bulur. İşlemci ise aynı anda uçuş
kontrolüne (ArduPilot) ayrılır. Kart yalnız "gören" bir bilgisayar değil, gördüğüne göre karar verip
otopilota komut gönderen bir İHA beynidir: aracı hat boyunca kendisi götürür, her direkte durdurup
havada asılı tutar, burnunu direğe çevirir ve izolatörleri inceler.

## Problem ve kullanım senaryosu

Enerji nakil hatlarının denetimi bugün büyük ölçüde ekiplerin hat boyunca yürümesi ya da dron
görüntülerinin sonradan bilgisayarda incelenmesiyle yapılıyor. Kusurlu bir izolatör ya da hasarlı bir
iletken, görüntüler incelenene kadar fark edilmiyor; dron da o noktada durup daha yakından bakamıyor.

Atmosfer Hattat'ta kararı uçağın içindeki kart verir:

1. **Görür:** Direk ve izolatör tespiti C7x/MMA hızlandırıcısında çalışır. Direk tam karede, küçük
   izolatörler ise karenin 2×2 karolarında aranır.
2. **Karar verir:** Hat takibi katmanı aracın hattın neresinde olduğunu izler, sıradaki direği
   seçer ve incelemenin yeterli olup olmadığına karar verir (aşağıda "Hat takibi").
3. **Komut verir:** MAVLink ile ArduPilot'a "şu noktaya git, burada asılı kal, burnunu direğe çevir,
   hat bitince eve dön" komutları gönderilir.

**Neden kart üzerinde (uçta)?**

- **Bağlantı yok:** Enerji hatları çoğunlukla kırsal alanlardan geçer; uçuş sırasında güvenilir ve
  yüksek bant genişlikli bir bağlantı yoktur.
- **Gecikme:** Aracın şüpheli noktada durabilmesi için karar uçuş sırasında, saniyenin altında
  verilmelidir; görüntüyü yere gönderip yanıt beklemek bunu imkânsız kılar.
- **Tek kart:** O1 hem uçuş kontrolcüsünün sensörlerini (IMU, pusula, barometre, PWM çıkışları) hem de
  4 TOPS'luk hızlandırıcıyı taşır. Ayrı bir uçuş kartı, yardımcı bilgisayar ve yapay zekâ eki yerine
  tek kart yeterlidir. Yapay zekâ hızlandırıcıda çalıştığı için işlemci uçuş kontrolüne kalır.

**Sınır:** Sistem "hat güvenlidir" kararı vermez; uzmanın bakması gereken bölgeleri işaretler.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS INT8)
- **Görüntü kaynağı:** Dron kamerası (geliştirmede DJI kayıtları); canlı gösterimde kart, ağ üzerinden
  gelen kamera görüntüsünü işler.
- **Uçuş tarafı:** ArduPilot (T3'ün `t3-gem-ardupilot` paketi) kartın Cortex-A53 çekirdeklerinde.
  Birinci aşama gösteriminde araç fiziği ArduPilot SITL ile benzetilmiştir; otopilot kodu ve yapay
  zekâ aynı O1 üzerinde gerçektir.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai 11.0`.
Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Ek Python paketi ya da
indirme gerekmez: iki modelin ONNX dosyaları ve TIDL derleme çıktıları `model/` altındadır.

```bash
# Kurulum (referans ortamın dışında ek paket yok)
sudo apt install t3-gem-o1-edgeai   # referans ortamda zaten kurulu

# Uygulamayı çalıştırma (root, Edge AI ortamıyla)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/hattat/src/canli.py --kaynak <video ya da kamera>

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim hattat
```

Yapay zekâ ve otopilotun aynı kartta birlikte çalıştığı gösterim (ayrıntılar: [sitl/README.md](sitl/README.md)):

```bash
cd takimlar/hattat
bash sitl/baslat.sh &                                    # ArduPilot SITL, A53 (ikili dosya sitl/README.md'deki adımlarla üretilir)
# hat takibi (root + Edge AI ortamında): yapay zekâ aracı sitl/hat.txt'deki hat boyunca götürür;
# --pano: kamera + hat haritası + olay akışı tek ekranda, --kayit: panonun kareleri zaman damgasıyla diske
python3 src/canli.py --kaynak <video> --mavlink tcp:127.0.0.1:5762 --gorev-baslat --hat-takip sitl/hat.txt --dongu --pano --kayit kayit/
python3 src/kayit_videoya.py --klasor kayit/ --cikti demo.mp4 --sure 90               # kaydı gerçek zamanlı videoya çevirir
python3 sitl/dongu_olc.py --sure 60 --etiket yapay_zeka_yuklu                       # otopilot gerçek zamana yetişiyor mu
```

Canlı tespit görüntüsü tarayıcıda `http://<kart-ip>:8765/` adresindedir.

**Dron kamerasından canlı yayın.** DJI Fly'ın canlı yayın (RTMP) özelliğiyle görüntü doğrudan karta
gönderilebilir. Kartta bir RTMP/RTSP sunucusu çalışır: MediaMTX, MIT lisanslı, repoya konmadı. Örnek kurulum:
`mediamtx_v1.9.3_linux_arm64v8.tar.gz`.
```bash
./mediamtx &                                                     # RTMP 1935, RTSP 8554
# DJI Fly -> Canlı yayın -> RTMP adresi: rtmp://<kart-ip>/live/dji
python3 src/canli.py --kaynak rtsp://127.0.0.1:8554/live/dji --pano --kayit kayit/
```
Canlı kaynakta (`rtsp://`, `rtmp://`, kamera numarası) ayrı bir iş parçacığı kareleri okur ve yalnız en
yenisi işlenir. Böylece işleme akıştan yavaş olsa da gecikme birikmez; akış koparsa yeniden bağlanılır.
Kartta denendi: test videosu RTMP/H.264 olarak yayınlandı ve yayını da kartın kendisi kodladı. Uçtan uca
~1,7 kare/sn işlendi, bunun içinde pano çizimi ve kayıt da var. Gerçek kullanımda kodlamayı telefon
yapacağı için kartta bu yük olmayacak.

## Model

- **Mimari:** İki adet YOLOX-tiny-lite (TI edgeai-mmdetection). "lite" sürüm, TIDL ile tam uyum için
  SiLU yerine ReLU, Focus yerine evrişim ve büyük maxpool yerine art arda 3×3 maxpool kullanır.
  Giriş 640×384. Kutu çözme ve NMS modelin içindedir (TIDL_DetectionOutput).
  - `model/direk`: tam karede direk tespiti.
  - `model/izolator`: 1920×1080 karenin 2×2 karosunda (1024×576 → 640×360) izolatör tespiti.
- **Model biçimi:** ONNX + AM67A için derlenmiş TIDL dosyaları (`model/*/artifacts/`).
- **Model dosyaları:** `model/` altında (repoda).
- **Görev türü:** Nesne tespiti.
- **Başarım metriği ve gerekçesi:** mAP@0.5 (direk ve izolatör AP@0.5 ortalaması). Denetimde amaç
  nesnenin yerini bulup aracı oraya yönlendirmek olduğu için kutunun yaklaşık konumu yeterlidir;
  IoU 0,5 bunun için yaygın ve yorumlanabilir bir eşiktir. Kaçırılan bir izolatör yanlış alarmdan daha
  pahalı olduğu için her sınıfın duyarlılığı (recall) da raporlanır.
- **Eğitim verisi:** Takımın kendi DJI dron kayıtlarından çıkarılmış ve kendi etiketlediği kareler
  (Roboflow, CC BY 4.0). İki uçuş günü: 13.05.2024 ve 03.11.2026.
  - Direk: 225 kare, 272 direk (çokgen etiketler kutuya çevrildi).
  - İzolatör: 387 tam kare (1.527 izolatör) + 4K karelerden kesilmiş 103 karo (420 izolatör).
  - Görüntülerde kişiyi tanımlayabilecek bilgi yoktur (yüksekten çekilmiş yol kenarı ve hat görüntüleri).
- **Test verisi:** `test-seti/` 108 tam kare (1920×1080). Bölme **video bazlıdır**: her iki uçuş
  gününden birer videonun (DJI_20261103122532_0002, DJI_20240513114138_0028; dosya adlarında küçük
  harfle) hiçbir karesi eğitime ya da doğrulamaya girmemiştir. Aynı videodan ardışık kareler neredeyse aynı olduğundan rastgele
  bölme sonucu şişirir; bu yüzden Roboflow'un rastgele bölmesi kullanılmamıştır.
  `test-seti/etiketli_siniflar.json` her karede hangi sınıfın tam etiketli olduğunu belirtir.
- **Eğitim süreci:** COCO üzerinde önceden eğitilmiş TI YOLOX-tiny-lite ağırlıklarından ince ayar.
  Betikler `training/` altında: `veri_hazirla.py` (video bazlı bölme, karolama, COCO biçimi),
  eğitim ayar dosyaları ve derleme betiği. Ortam: WSL Ubuntu 22.04, yalnız CPU (GPU yok).
  YOLOX'un olağan düzeniyle son turlarda mozaik artırımı kapatılır; iki modelde de doğrulama skoru
  asıl bu son turlarda yükseldi. Bu yüzden ardından baştan sona mozaiksiz, düşük öğrenme oranlı bir
  ince ayar yapıldı (`yolox_tiny_lite_*_ince.py`). Modeller doğrulama setine göre seçildi.
  - Direk: 640 giriş, 80 tur (en iyi 75. tur, doğrulama mAP@0.5 0,29), ~40 dk. İnce ayar 30 tur;
    en iyi 12. tur, doğrulama 0,311.
  - İzolatör: 640×360 karolar, 36 tur (doğrulama mAP@0.5 0,544, son tur), ~1,5 sa. İnce ayarın
    2. turunda doğrulama 0,551. Bilgisayar başka bir işle paylaşıldığı için ince ayar burada
    durduruldu.
- **Hızlandırıcıya derleme:** x86_64 Ubuntu 22.04 üzerinde `edgeai-tidl-tools 11_00_06_00`
  (`SOC=am67a`, `advanced_options:c7x_firmware_version=11_00_00_00`). 8 bit nicemleme; tespit
  başlığı çıkışları 16 bit (TI'nin YOLOX-lite ayarlarındaki gibi), `meta_arch_type: 6`. Tespit
  katmanının skor eşiği 0.05'tir. Dışa aktarımdaki 0.3 değeri düşük skorlu kutuları attığı için
  mAP@0.5'i 0,467'ye düşürüyordu.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Her iki modelin de 270 düğümünün tamamı C7x/MMA'da,
  tek alt çizgede çalışır (`model/*/artifacts/allowedNode.txt`). CPU'da yalnız
  görüntü küçültme, karoların kareye yerleştirilmesi ve karo sınırındaki çift tespitleri ayıklayan
  küçük bir NMS kalır.
- **Hazır model kullanıldıysa:** TI YOLOX-tiny-lite COCO ağırlıkları (edgeai-modelzoo), başlangıç
  noktası olarak; Apache 2.0 / BSD-3 (bkz. lisanslar).

## Hat takibi: aracı hattın kendisi götürür

`src/hat_takip.py` aynı karttaki ArduPilot'a GUIDED hedefleri gönderen özerklik katmanıdır.

```
Girdi : hat haritası (direklerin konumu; elektrik şirketinin direk kayıtlarından),
        otopilot telemetrisi (konum, irtifa, hız), her karede direk/izolatör tespitleri (C7x)
Konum : araç hatta izdüşürülür -> hat boyunca uzaklık s, yanal sapma e
Yönlendirme (pure pursuit): hedef = hattın 30 m ilerisi, hattın 8 m sağı (güvenli yan mesafe)
        hedef değiştikçe DO_REPOSITION; yapay zekâ durursa yeni hedef gitmez, araç son noktada bekler
Görsel düzeltme: direk kararlı görülünce kadrajdaki yatay konumundan hattın araca göre yanı kestirilir,
        haritanın yanal hatası (delta, en çok ±3 m) düşük kazançla düzeltilir
Durumlar:
  BEKLE    -> ARM ve kalkış irtifası (VTOL kalkışı AUTO görevinin ilk adımı)
  TAKIP    -> hat boyunca ilerle; sıradaki direğe 35 m kalınca
  YAKLASMA -> direğin 8 m yanındaki inceleme noktasına git, yavaşlayınca (≤1 m/s)
  INCELEME -> asılı kal, burnu direğe çevir, 6 sn boyunca izolatörleri say
              izolatör görülmediyse bir kez daha, %40 daha yakından bak; yine yoksa "şüpheli" işaretle
  BITTI    -> hat sonu: sonuç özeti ve eve dönüş (RTL)
```

Yer istasyonuna her olay `STATUSTEXT` olarak gider ("direk 3: dogrulandi (6 izolator, en iyi 0.55)").
Gösterimde kamera görüntüsü kayıtlı drone videosudur ve benzetimdeki araçla bağlı değildir. Yani
görüntü aracın konumuna göre değişmez (açık çevrim). Komut zinciri (görüntü → karar → otopilot) ise
gerçektir ve aynı kartta çalışır. Kapalı çevrim için kamera aracın üzerinde olmalıdır; bu, ikinci
aşamanın hedefidir.

**Neden tel segmentasyonu değil (şimdilik)?** Hattı doğrudan görüntüden izlemek için tellerin piksel
düzeyinde bulunması gerekir: UNet tipi bir segmentasyon modeli. Bu model tamamı C7x'te çalışacak
işlemlerden oluşur. Ancak elimizde tel etiketi yok, test karelerimizde de yol çizgileri tellerden
belirgin. Klasik çizgi bulma (Canny + Hough) bu yüzden tel yerine yolu buluyor.

İlk deneme yapıldı ama teslime eklenmedi:
- **Veri:** TTPLA (Apache-2.0, drone'dan tel etiketli 1.242 görüntü).
- **Model:** MobileNetV2 omurgalı küçük bir UNet (`training/tel_egit.py`, 2,1 M parametre).
- **Doğrulama:** Ayrı videolardan oluşan doğrulama setinde tel IoU 0,58.
- **Derleme:** 115 düğümün tamamı C7x'te. TIDL ile kayan noktalı maskeler 0,90–0,94 IoU ile örtüşüyor.
- **Hız:** Kartta tel maskesi ön işleme dahil kare başına ~150–190 ms.
- **Sorun:** Kendi karelerimizde direğe giden ve çimen üstündeki telleri buluyor, ama yol şerit
  çizgilerini de tel sanıyor. TTPLA'da yol boyası yok; boyanın kenarını ayıklayan kara şapka süzgeci
  bunu azaltıyor ama yetmiyor.

İkinci aşamanın planı:
- Kendi karelerimizden tel etiketleriyle ince ayar.
- 8 bitlik girişle daha hızlı ön işleme.
- Modelin kartın ikinci C7x çekirdeğinde tespitle paralel çalışması.

Bunlar tamamlanınca görsel düzeltmenin kaynağı direklerden tellere geçecek.

## Sonuçlar

Tüm değerler bir T3 Gemstone O1 kartında ölçüldü: temiz kurulmuş Minimal v2026.1,
`t3-gem-o1-edgeai 11.0-3`. Ölçüm, repo kökünden `olcum/calistir.py --takim hattat` ile `test-seti/`
üzerinde yapıldı (108 kare, 1920×1080). Jüri betiğinin sonucu "basarili". CPU sütunu aynı
betikle `--cpu` seçeneğiyle alındı.

| | C7x/MMA (TIDL, 8 bit) | Yalnız CPU (4× A53) |
|---|---|---|
| mAP@0.5 (direk + izolatör ortalaması) | **0,537** | 0,514 |
| AP@0.5 direk / izolatör | 0,418 / 0,657 | 0,455 / 0,573 |
| Duyarlılık (recall) direk / izolatör | 0,533 / 0,716 | 0,533 / 0,655 |
| FPS (bir kare = 1 direk + 4 izolatör karosu) | **4,3** | 0,22 |
| Gecikme ortalama / p95 (ms) | 231 / 239 | 4.533 / 4.589 |
| Tek ağ çalıştırması (ms) | 23 | 876 |

- **Hız:** Hızlandırıcı tek bir ağı yaklaşık 38 kat, bir karenin tamamını yaklaşık 20 kat hızlı
  işler. Kare süresinin yarısı ağlarda geçer (5 × 23 ms). Kalan yarısı işlemcide JPEG çözme,
  küçültme ve karoların birleştirilmesidir.
- **Doğruluk:** Toplamda 8 bit TIDL, CPU'daki tam hassasiyetli modelden biraz daha yüksek. Sınıf
  bazında izolatörde daha iyi (0,657'ye karşı 0,573), direkte daha düşük (0,418'e karşı 0,455; aynı
  duyarlılık).
  - Farkın kaynakları: nicemleme ve iki yolun kutu ayıklama (NMS) uygulamalarının farklı olması.
  - Bilgisayardaki TIDL öykünmesi kartla birebir aynı sonucu veriyor; önceki modelde ikisi de 0,5159.
- **Hata analizi** (ince ayar öncesi modelin CPU tahminleriyle):
  - İzolatörlerin %88'i bir kutuyla yakalanıyor, ancak yalnız %66'sının kutusu IoU 0,5'e
    oturuyor. İzolatörler küçük (ortanca 41×44 piksel) ve birkaç piksellik kayma eşiğin altına
    düşürüyor.
  - Direklerde kaçanlar çoğunlukla uzaktaki ince direklerdir (ortanca genişlik 32 piksel). 2024
    videosundaki 11 direğin hepsi bulunurken 2026 videosunda 19 direğin 6'sı bulunuyordu. Bu
    videoda direkler çoğunlukla tepeden, küçük bir nokta ve kol olarak görünüyor.
  - Test setinde yalnız 30 direk olduğu için direk AP'si oynaktır: her direk yaklaşık 3 puan
    değiştirir.
- **Denenip bırakılanlar:**
  - Direk için 1280 giriş: doğrulama mAP@0.5 0,067'de kaldı.
  - TIDL tespit eşiğinin 0.3 bırakılması: mAP@0.5 0,467'de kaldı.

**Yapay zekâ ve otopilot aynı kartta.** ArduPilot SITL (`sitl/baslat.sh`, A53) önce tek başına,
sonra `src/canli.py` C7x'te tam hızda çalışırken 60'ar saniye ölçüldü (`sitl/dongu_olc.py`).
SITL'de ArduPilot'un `SYS_STATUS.load` değeri benzetim saati yüzünden hep 0 olduğundan iki ölçüt
kullanıldı:
- otopilotun gerçek zamana yetişip yetişmediği (`SYSTEM_TIME` / duvar saati),
- 10 Hz telemetri akışındaki aralık sapması.

| | Yalnız ArduPilot | + yapay zekâ tam hızda |
|---|---|---|
| Gerçek zaman oranı | 0,9998 | 0,9996 |
| 10 Hz mesaj aralığı sapması p95 / en yüksek (ms) | 4,4 / 7,7 | 7,3 / 11,8 |
| Çekirdek kullanımı (4× A53) | %19–20 | %44–57 |

Aynı çalıştırmada karar katmanı otopilotu her izolatör grubunda GUIDED'a alıp asılı tuttu, ardından
AUTO'ya döndürdü (60 sn'de dört inceleme).

**Hat takibi (kartta, SITL).** `canli.py --hat-takip sitl/hat.txt` ile 8 direkli, ortası kıvrımlı
685 m'lik hat:
- **Akış:** VTOL kalkışından sonra yönetim 18 m'de yapay zekâya geçti. Araç hattın sağında ilerledi,
  her direğin yanında durup burnunu direğe çevirdi ve inceledi. Hat sonunda RTL'ye geçti.
- **Sonuç:** 8 direğin 8'i "dogrulandi". Ayrı bir denemede bir direkte izolatör ilk bakışta
  görülmedi; araç yaklaşıp yeniden baktı.
- **Süre ve hız:** Yönetim yapay zekâdayken 234 sn geçti; hareket hâlinde ortalama hız 4,1 m/s.
- **Yan mesafe:** Hedef yan mesafeden sapma ortalama 1,9 m, p95 3,0 m. Bunun çoğu görsel
  düzeltmeden gelir: kayıtlı videodaki direk konumları haritayı ±3 m sınırına kadar kaydırır.

![Hat takibi izi](docs/hat_takibi_iz.png)

## Demo videosu

**Video:** https://youtu.be/28GgN2IscSo

Video telefonla tek parça, kesintisiz ve kurgusuz çekilmiştir. Kart ve bilgisayar ekranı aynı karededir: solda kartın kendi terminali (ENTER ile `src/canli.py --pano` kartta başlar), sağda karttan (`http://<kart-ip>:8765`) gelen canlı pano. Bilgisayar yalnız ekran olarak kullanılır. Görüntüler, eğitime hiç girmeyen test videolarından gelir. Panonun kesme olmadan kartta kaydı için: `canli.py --pano --kayit`, `src/kayit_videoya.py`.
Panonun bölümleri:
- **Üst şerit:** kart, hızlandırıcı, FPS ve otopilot durumu.
- **Sol:** C7x'teki tespitler.
- **Sağ:** hat haritasında aracın konumu ve izi.
- **Alt:** karar katmanının otopilota gönderdiği olaylar ve aynı kartta `calistir.py` ile ölçülen başarım.

Her kare kartta üretildiği andan bir sonrakine kadar ekranda kalır, yani tarayıcıda izlenenin aynısıdır.

## Bu yarışmadaki katkı

Veri seti ve etiketler takımın önceki çalışmasından gelmektedir: DJI kayıtlarından kareler çıkarılmış
ve Roboflow'da etiketlenmişti. Bu yarışma süresinde yapılanlar:

- Önceki rastgele bölmenin sonucu şişirdiği fark edildi; video bazlı yeni test seti oluşturuldu.
- Modeller TIDL ile tam uyumlu YOLOX-lite mimarisiyle yeniden eğitildi ve O1'in C7x/MMA
  hızlandırıcısına derlendi.
- Küçük izolatörler için kartta 2×2 karolama hattı geliştirildi.
- Karar katmanı ve ArduPilot (MAVLink) bağlantısı yazıldı; yapay zekâ ile uçuş kontrolünün aynı
  kartta birlikte çalışması ölçüldü.
- Aracı hat boyunca kendisi götüren hat takibi katmanı yazıldı ve kartta SITL ile denendi. Katman
  pure pursuit yönlendirmesi, görsel yanal düzeltme, direk başına inceleme ve gerekirse yeniden
  bakma adımlarından oluşur.
- TIDL tespit eşiğinin mAP'i düşürdüğü bulunup düzeltildi (0,467 → 0,516). Mozaiksiz ince ayarla
  kartta mAP@0.5 0,537'ye çıktı.
- Kartın canlı panosu (kamera + hat haritası + olay akışı) ve bundan kesintisiz demo videosu üreten
  kayıt hattı yazıldı.

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): veri bölme ve karolama betikleri, çıkarım ve değerlendirme kodu, derleme
ayarlarının araştırılması ve README taslağı. Tasarım kararları, veri ve etiketler takıma aittir.

## Takım ve lisans

- **Takım:** Atmosfer Hattat (klasör adı: `hattat`)
- **Takım Kaptanı:** Hamza Alak ([hamza-alak](https://github.com/hamza-alak))
- **Üyeler:** Hamza Alak (tek kişilik takım)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TI edgeai-tensorlab (edgeai-mmdetection, YOLOX-lite ve COCO ağırlıkları): https://github.com/TexasInstruments/edgeai-tensorlab
  - TI edgeai-tidl-tools 11_00_06_00: https://github.com/TexasInstruments/edgeai-tidl-tools
  - MMDetection / MMEngine / MMCV (Apache 2.0)
  - ONNX Runtime (MIT), NumPy (BSD-3), OpenCV (Apache 2.0)
  - Veri: takımın kendi kayıtları, CC BY 4.0
