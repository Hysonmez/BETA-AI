# GeceGör-SAR · puhu-edge

Eğitimden iki ONNX ağı çıkar. [TIDL derleme adımında](tidl/README.md) bunlar tek bir `gecegor.onnx` dosyasında birleşir. Kartta değerlendirme için yeniden eğitim veya derleme gerekmez. Eğitim Python 3.10–3.12 ve tek T4/L4 için tasarlandı. Çıktı dizinini özel tutun, depoya eklemeyin. Kod MIT kapsamındadır. Veri ve ağırlıkların koşulları aşağıdadır.

## Kaynaklar ve kullanım hakları

[Open Images V7 açıklamasına](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#licenses) göre Google LLC etiketleri [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansıyla sunar. Görüntüler [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) olarak listelenir. Sağlayıcı tek tek fotoğrafların lisans durumunu garanti etmez. Teslimden önce her fotoğrafın kaynak sayfasını, haklarını ve gizliliğini denetleyin. Veri atfında **Google LLC, Open Images V7, CC BY 4.0** bilgisini ve yukarıdaki bağlantıları koruyun. Bu çalışmada sınıflar birleştirilir, kutular döndürülüp YOLO biçimine çevrilir. Önceki akış eğitim kopyalarında yüz ve plakaları bulanıklaştırıyordu. Güncel test setinde yüzü veya plakası seçilebilen kareler bulanıklaştırılmak yerine elendi.

Yalnız CC BY 2.0 adresi, dolu yazar ve kaynak sayfası bulunan satırlar kabul edilir. Her bölümdeki `ATIF.csv` kimlik, yazar, başlık, kaynak sayfası, lisans ve değişiklikleri içerir. Kaynaktaki serbest metinleri elektronik tabloda metin olarak açın. Atıf dosyaları ve fotoğraflar çalışma çıktısıdır, depoya koymayın.

| Kaynak | İndirme ve koşullar |
|---|---|
| [Resmî V7 dosyaları](https://storage.googleapis.com/openimages/web/download_v7.html) | `https://storage.googleapis.com/openimages/` altında eğitim kutuları `v6/oidv6-train-annotations-bbox.csv`, diğerleri `v5/{validation,test}-annotations-bbox.csv`. |
| Görüntü etiketleri ve sınıflar | `v7/oidv7-{train,val,test}-annotations-{human,machine}-imagelabels.csv`, `v7/oidv7-class-descriptions.csv`, `v7/oidv7-class-descriptions-boxable.csv` ve [sınıf ağacı](https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json). |
| Üstveri | `2018_04/train/train-images-boxable-with-rotation.csv` ile `2018_04/{validation,test}/` içinde ilgili bölümün `-images-with-rotation.csv` dosyası. |
| [CVDF](https://github.com/cvdfoundation/open-images-dataset) | `s3://open-images-dataset` içindeki `{train,validation,test}/<kimlik>.jpg` dosyaları imzasız HTTPS ile alınır. |
| [YOLOX-Tiny](https://github.com/Megvii-BaseDetection/YOLOX) | [Resmî COCO ağırlıkları](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth), [Apache-2.0 proje lisansı](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE). Ayrı bir ağırlık lisansı saptanmadı. |
| [TI YOLOX-S-Lite](https://github.com/TexasInstruments/edgeai-modelzoo) | `ti_modeli.py` ağırlığı TI sunucusundan indirir ve SHA256 ile doğrular. [BSD-3-Clause türü TI lisansı](https://github.com/TexasInstruments/edgeai-modelzoo/blob/main/LICENSE.md). Teslim edilen algılayıcının başlangıcıdır. |
| [YOLOX-x](https://github.com/Megvii-BaseDetection/YOLOX) | `ogretmen.py` için resmî COCO ağırlığı, Apache-2.0. Yalnız eğitimde eksik etiket tamamlar, karta gitmez. |
| [Faster R-CNN ResNet50 FPN v2](https://docs.pytorch.org/vision/stable/models/faster_rcnn.html) | Torchvision COCO ağırlığı, BSD-3-Clause proje lisansı. Yalnız eksik etiketli bölgeleri bulmak için kullanılır, karta gitmez. |
| [Önden yüz sınıflandırıcısı](https://github.com/opencv/opencv/blob/4.10.0/data/haarcascades/haarcascade_frontalface_default.xml) | XML başlığındaki Intel Open Source Computer Vision Library lisansı, üç maddeli BSD türü. |
| [Rus plaka sınıflandırıcısı](https://github.com/opencv/opencv/blob/4.10.0/data/haarcascades/haarcascade_russian_plate_number.xml) | XML içinde ayrı bildirim yok. [OpenCV 4.10.0 depo lisansı Apache-2.0](https://github.com/opencv/opencv/blob/4.10.0/LICENSE) esas alındı. İki XML de kurulu OpenCV paketinden okunur. |

## Teslim edilen model

Teslim edilen ağlar aşağıdaki akışla üretildi. Alttaki "Önceki akış" bölümü ilk YOLOX-Tiny modelini anlatır. Hazır veri dizini, kazanç ağının başlangıcı (`c.pt`) ve veri seçimi kuralları oradan gelir.

1. **Hazır modeli ölç.** `hazir_olc.py`, TI'nin COCO ile eğitilmiş YOLOX-S-Lite modelini doğrulama karelerinde eğitmeden dener.
2. **Veriyi büyüt.** `veri_genislet.py` resmî eğitim bölümünden yeni gece kareleri ve doğrulanmış gündüz kareleri ekler.
3. **Sızıntıyı önle.** `test_ayir.py havuz` test adaylarını ayırır, doğrulama ve testle ortak kimlik, fotoğrafçı veya yakın kopya içeren kareleri eğitimden çıkarır. Sonuç 34.877 karedir (29.526 karanlık, 33.162 insanlı, 6.767 araçlı).
4. **Eksik etiketleri tamamla.** `ogretmen.py`, YOLOX-x ile yalnız eğitim karelerinde eksik kutuları ekler, emin olunmayan bölgeleri kayıp hesabından çıkarır. Bu ağ karta gitmez.
5. **Algılayıcıyı eğit.** `ince_ayar.py` TI ağırlıklarından başlar.
6. **İki ağı birlikte eğit.** `ortak_ince.py` aydınlatma ve algılamayı birlikte ayarlar, karelerin bir bölümünde ışığı yapay olarak azaltır.
7. **Dışa aktar.** `disa_aktar.py --ortak` iki ONNX dosyasını yazar. Derleme [`tidl/`](tidl/README.md) altındadır.

```bash
python hazir_olc.py val
python veri_genislet.py sonuc kaynak 23000
python test_ayir.py havuz sonuc/manifest.json kaynak havuz temiz
PYTHONPATH=YOLOX python ogretmen.py temiz yolox_x.pth
python ince_ayar.py temiz --val val --donem 34 --ornek 24000 --dakika 150 \
  --lr 0.0003 0.0015 0.005 --isinma 300 --mozaik .4 --son .3 --yalanci .6 --l1
python ortak_ince.py temiz --val val --algilayici en_iyi.pt --kazanc c.pt --donem 30 --ornek 12000 \
  --dakika 90 --lr 0.0001 0.0005 0.0015 --mozaik .3 --son .3 --yalanci .6 --l1
python disa_aktar.py cikti --ortak en_iyi_ortak.pt
```

Son iki eğitim tek L4 GPU'da toplam yaklaşık 4 saat sürdü. Bizim koşumuzda etiket tamamlama sızıntı düzeltmesinden önce yapıldı, çıkarılan karelerin kayıtları sonradan silindi. Yukarıdaki sıra aynı işi tek seferde yapar.

| 400 doğrulama karesi, FP32, mAP@0.5 | Insan | Arac | Ortalama |
|---|---|---|---|
| Önceki YOLOX-Tiny, aydınlatılmış | 0,381 | 0,494 | 0,438 |
| TI YOLOX-S-Lite, eğitilmeden | 0,691 | 0,721 | 0,706 |
| İnce ayarlı, ham görüntü | 0,708 | 0,779 | 0,743 |
| **Ortak eğitimli, aydınlatılmış (teslim edilen)** | 0,700 | 0,784 | 0,742 |

Işık azaltılmış satırlar eğitimden sonra ayrı ölçüldü, ana README ile aynı yöntemdir. Ortak eğitimde dönem, üç ışık düzeyindeki aydınlatılmış mAP@0.5 ortalamasıyla seçildi (30 dönemin 24.'sü). Test karelerine bakılmadı.

| Kalan ışık | Ham görüntü | Aydınlatılmış |
|---|---|---|
| Tamamı | 0,741 | 0,742 |
| 1/4 | 0,720 | 0,727 |
| 1/16 | 0,670 | 0,680 |

## Önceki akış (YOLOX-Tiny)

Dosyaları Colab'da aynı dizine koyun. Terminalde bu dizinden çalıştırın. Eğitim için CUDA gerekir. Python ortamını proje dışında tutun.

```bash
uv venv --python 3.12 /tmp/gecegor  # Colab'ın Python 3.13 sürümünde torch 2.5.1 ortamı kurulamıyor
uv pip install --python /tmp/gecegor/bin/python -r requirements.txt
/tmp/gecegor/bin/python -m unittest -v
/tmp/gecegor/bin/python colab_calistir.py --duman --cikti /tmp/gecegor-deneme
```

Yalnız CPU için gereksinimlerden önce `/tmp/gecegor/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu` çalıştırın. Duman kipi çevrimdışı çalışır. Yerel V7 biçiminde 20 sentetik görüntü, 10 eğitim, 4 doğrulama ve 6 aday üretir. Her aşamada bir dönem, ardından 4 sentetik test karesi kullanır. Bu koşudaki AP gerçek model başarısını göstermez.

### Hazırlama ve eğitim

İlk komut yalnız veriyi hazırlar. Günlükte “Veri hazır” görüldüğünde ikinci komutu başlatın. Günlük için çıktı dizininin dışında bir yol kullanın.

```bash
nohup /tmp/gecegor/bin/python -u colab_calistir.py --cikti /content/sonuc --algilayici tiny --hazirla </dev/null >/content/hazirla.log 2>&1 &
tail -f /content/hazirla.log
```

```bash
/tmp/gecegor/bin/python -u eksik_tara.py /content/sonuc
/tmp/gecegor/bin/python -u asil_kareler.py /content/sonuc
nohup /tmp/gecegor/bin/python -u colab_calistir.py --cikti /content/sonuc --algilayici tiny --dakika 375 --parti 12 --isci 2 </dev/null >/content/egitim.log 2>&1 &
tail -f /content/egitim.log
```

`asil_kareler.py` eğitim ve doğrulama karelerini bulanıksız asıllarıyla değiştirir. Yayımlanan test karelerine dokunmaz. Bu adım atlanırsa model insanı değil, başına konan bulanık dikdörtgeni öğrenir (en alttaki bölüm). Bu kareler dağıtılmaz.

`eksik_tara.py` eğitimden önce bir kez çalışır ve `yoksay.json` üretir. Dosya yoksa eksik etiketli karelerdeki her etiketsiz nesne arka plan sayılır.

Çıktı dizinine `baslangic.pt` konursa a aşaması COCO yerine o algılayıcıdan ve düşük öğrenme hızıyla başlar. `b.pt` konursa kazanç ağı yeniden eğitilmez. Teslim edilen ağırlıklar bu yolla üç koşuda üretildi, ayrıntı en alttadır.

Aynı dizinde eşzamanlı iki süreç çalıştırmayın. Kesintide aynı komutu tekrar verin. İndirme yarım CSV'ye bayt aralığıyla devam eder. Tablolar yeniden taranır, tam üstveri ağdan okunur. Tamamlanan görüntülerin özetleri ve işleme sonuçları `havuz/` altında saklanır. Ham fotoğraf diske yazılmaz. Hazırlama bittiğinde `manifest.json` oluşur. Sonraki çalıştırmalar hazırlamayı atlar. Çevrimdışı kullanım için yukarıdaki tablo yollarını ve CVDF bölüm dizinlerini aynı kökün altına koyup her komuta `--kaynak /veri/kok` ekleyin. Kaynağı koşu boyunca değiştirmeyin. `nohup` terminal kapanmasına yardımcı olur. Colab sanal makinesi silinirse yerel dosyalar kaybolur.

CSV'ler yaklaşık 13 GB aktarım gerektirir. Satırlar akış halinde okunur, yalnız ilgili kutular ve etiketler bellekte tutulur. 12 iş parçacığı ve en çok 120 bekleyen görüntü kullanılır. 15 bin kare için 290 kB JPEG sınırında havuz ve eğitim kopyaları toplam en fazla 8,7 GB tutar. Ek adaylar, günlükler, ortam ve ara dosyalar için de yer ayırın.

İki çekirdekte 45 dakika bir hedeftir. Yerel 48 karede özgün boyutta yalnız yüz ve plaka taraması ortalama 0,51 CPU saniyesi sürdü. 15 bin kare için iki çekirdekte ideal süre bile yaklaşık 64 dakikadır. Bu yüzden tarama uzun kenarı en çok 416 piksel olan kopyada yapılır. 48 karede indirme hariç tüm işlem ortalama 0,11 CPU saniyesi sürdü. T4 sanal makinesinde toplam süre, bellek ve disk henüz ölçülmedi. Ağ hızı, taranan ek kare sayısı ve işlemci bu süreyi değiştirebilir.

### Zorunlu inceleme

1. `inceleme_*.jpg` sayfalarında dosya adlarını ve `aday/goruntuler` altında tüm adayları tam boy denetleyin. Çocuk görünen, yaşından emin olunamayan, yüzü veya plakası seçilebilen, etiketi eksik, çizim olan ya da yalnız koyu renkli bir nesne yüzünden karanlık görünen kareleri dışlayın. Otomatik yaş tahmini yoktur. Eğitim ve doğrulama gizliliğini de denetleyin.
2. `disla.txt` içine dışlanan her kimliği uzantısız ve ayrı satırda yazın. Kişi adı eklemeyin. En az 130 uygun kare kalmalıdır. Sıralamadaki ilk 130 uygun kare kullanılır. Her sınıf en az 40 karede bulunmalıdır. Adaylar tükenirse kod ölçütleri gevşetmeden durur.
3. İnceleme bitince aynı ayarlarla onay verin. Eğitim tamamlanmışsa yeniden yapılmaz.

```bash
/tmp/gecegor/bin/python colab_calistir.py --cikti /content/sonuc --algilayici tiny --inceleme-onayli
```

Gerçek test yalnız onaydan sonra `test-seti/{goruntuler/,etiketler/,siniflar.txt,ATIF.csv}` olarak hazırlanır. Toplam boyut 40.000.000 bayttan küçük olmalıdır. Dışlananlar ve yedekler eğitim veya ölçüme katılmaz. Test ölçümü başladığında `test.basladi` oluşur. Bitmiş rapor yeniden kullanılır. Test ortasında kesinti olursa kilit kendiliğinden açılmaz. Teste bakarak model seçmeyin.

### Testi yeniden ayırma

```bash
python test_ayir.py havuz sonuc/manifest.json kaynak havuz temiz
python test_ayir.py yaz havuz secim.txt takim
```

`havuz` bulanıksız adayları tarar. Doğrulama yazarlarını eler. Tüm uygun resmî kareleri ve yazarı eğitimde en çok dört kareyle yer alan en fazla 450 kutulu eğitim karesini ayırır. Doğrulama ve ayrılanlarla ortak kimlik, yazar veya yakın kopya içeren eğitim kayıtlarını çıkarır. Yeni liste `temiz/manifest.json` olur. Girdi değişmez. Test bölümü yoksa genişletmede `--ayrilan havuz/ayrilan.json` verin.

`havuz/ayrilan.json` içinden elle denetlediğiniz kimlikleri `secim.txt` içine satır başına bir tane yazın. `yaz` kareleri ve etiketleri `takim/test-seti` altına, atıfları `takim/docs/atif.csv` dosyasına aktarır. Yüz veya plaka kutulu karelerde yalnız incelemeden sonra `--gizli-incelendi` verin.

## Veri seçimi

- Sınıf kimlikleri V7 sözlüklerinden okunur. **0 Insan** için Person, Man, Woman kullanılır. **1 Arac** için Car, Taxi, Limousine, Van, Truck, Bus, Motorcycle, Bicycle, Ambulance kullanılır. Üst ve alt sınıf kutularında IoU ≥ 0,80 ise alt sınıf korunur. Aynı çıkış sınıfındaki birebir aynı kutular tekilleştirilir.
- [Döndürme açıklamasına](https://storage.googleapis.com/openimages/web/2018-05-17-rotation-information.html) göre CVDF pikselleri ve kutuları sensör yönündedir. EXIF yok sayılır. Her 90° saat yönü tersi adımda hem görüntü hem normalize kutu döner. `(x,y,w,h)` değeri `(y,1-x,h,w)` olur. Boş veya `nan` açıda sensör yönü korunur.
- Tüm bölümlerde Boy, Girl, Child, Baby, Toddler, Adolescent, Youth ve benzer etiketler kutuda, olumlu insan doğrulamasında veya herhangi bir makine tahmininde görülürse kare elenir. Tam sözcük deseni `open_images.py` içindedir. Etiket eksikliği nedeniyle bu filtre tek başına yaş güvencesi vermez.
- Makine etiketi doğrulama sayılmaz. Ölçümde her grubun kutuları o grubun insan tarafından doğrulanmış olumlu etiketleriyle örtüşmelidir. Alt sınıf varlığı üst sınıfa, üst sınıf yokluğu alt sınıflara yayılır. Bir grubun yokluğu için tüm dallar olumsuz doğrulanmalıdır. Örneğin yalnız Car yokluğu yeterli değildir. İki grup da olumsuzsa her beş pozitif için en çok bir zor negatif sıralamaya girer.
- Tasvir kutuları atılır. Belirsiz grup ve tasvir bayrakları olan hedefler kabul edilmez. Ölçümde hedef sınıfların hiçbir toplu kutusu bulunamaz. Eğitimde `IsGroupOf` bölgeleri manifestte tutulur. Tüm ölçeklerde bölgeye değen hücrelerde arka plan kaybı kapatılır. Bireysel pozitif hedefler önceliklidir. Eğitim karelerinin %83'ünde bir sınıfın yokluğu insan eliyle doğrulanmamıştır. Bu karelerde yalnız `eksik_tara.py` ile bulunan etiketsiz kişi ve araç bölgeleri arka plan kaybından çıkarılır. Bulunan bölgeler etiket olarak kullanılmaz. YOLO satırlarına maske yazılmaz.
- Gece, karanlık, alacakaranlık, sokak ışığı ve benzeri etiketler taramada önceliklidir. Etiketler tek başına yeterli değildir. Resmî doğrulama ve testte iki grup denetiminden geçen 6.970 karenin yalnız 95'inde bu ışık etiketleri bulundu. Bu yüzden diğer doğrulanmış kareler de taranır. Bulanıklaştırma ve dolgu öncesinde OpenCV gri düzeyi (0–255) ortalama en çok 78 olmalı ve piksellerin en az yarısı 65'i aşmamalıdır. Doğrulama ve test yapay karartma içermez.
- Kaynak ve işlenmiş JPEG için SHA256 eşitliği veya aynı aşamadaki 64 bit DCT özetinde en çok 6 bit fark kopya sayılır. Yakın kareler kaçabilir, çok benzer sahneler elenebilir. İlk 170–210 karanlık aday yalnız resmî test ve doğrulamadan gelir. Sıralama ışık etiketi, parlaklık ve az temsil edilen sınıfı gözetir. Aday yazarları hem ad hem hesap bilgisi üzerinden özetlenerek eğitimden çıkarılır.
- Sonraki karanlık kareler doğrulamaya gider. Gerektiğinde resmî eğitimden tamamlanır. Hedef 400, alt sınır 300'dür. Eğitimde kalan uygun karanlık kareler, resmî eğitimin tüm uygun ışık etiketli adayları taranarak bulunanlar ve yaklaşık 15 bine kadar normal kareler kullanılır. Işık etiketi bulunmayan eğitim kareleri için en çok 40 bin doğrulanmış aday örneklenir. Tüm arşivde etiketsiz karanlık görüntü araması yapılmaz.
- Histogramı eşitlenmiş taramaya ek olarak yüz, baş ve plaka kutuları ile insan kutularının üst %27'si genişletilip küçültülür ve Gauss süzgeciyle bulanıklaştırılır. Küçük yüzler, profiller ve farklı plakalar kaçabilir. JPEG uzun kenarı en çok 960 pikseldir. `kalibrasyon.txt` yalnız eğitimden en fazla 128 göreli yol içerir. `atilan.json` piksel taramasında elenen kayıtları gösterir.

## Eğitim ve çıktı

- RGB görüntü oranı korunarak sol üste yerleştirilir. Sağ ve alt dolgu 114/255 kalır. Kazanç girdisi 640 kare üzerinde 4×4 ortalamadır. Çarpma ve [0,1] kırpma ağların dışındadır. Kartta aynı işlemi NumPy ile yapın ve dolguyu eski değerine döndürün.
- COCO dosyasının SHA256 değeri doğrulanır. Ad ve boyutu uyan katmanlar aktarılır. Evrişimli giriş ve iki sınıflı çıkış yeniden öğrenilir. Algılayıcıda CSP, piramit, art arda altı 3×3 azami havuz ve ayrı sınıf/kutu dalları bulunur. Hedef ataması kutu alanının kareköküne göre 64 ve 160 piksel eşiklerinde seviye seçer. Merkez ile iki komşuya IoU, konum ve sınıf kayıpları uygulanır. Nesne kaybında zor negatiflerin ağırlığı artar.
- Aşama a ham algılama, b yerel pozlama, renk, düzgünlük, yapı ve taşma kayıplarıyla gözetimsiz kazanç, c kırpılmış çarpım üzerinden ortak ince ayardır. Poz azaltma ve gürültü yaklaşık doğrusal RGB'de uygulanır. Karelerin %70'inde rastgele kırpma ve 0,6–1 ölçek, yarısında yatay çevirme kullanılır. Araç içeren kareler üç kat sık örneklenir. CUDA'da AMP, AdamW, ısınma, kosinüs azalma ve EMA kullanılır. Seçim yalnız doğrulamada yapılır. a ve c için mAP50, b için negatif ışık kaybı en yüksek değere çıkarılır.
- Eğitim komutundaki dakika bütçesinin %88'i eğitime ayrılır. Üç aşamanın payları %52, %16 ve %32, dönem üst sınırları 40, 15 ve 24'tür. Altı dönem iyileşme olmazsa aşama erken biter. Süre dolduğunda geçerli parti ve doğrulama tamamlanır. İndirme, doğrulama, dışa aktarma ve insan incelemesi kesin süre sınırına tabi değildir. Aynı ayarlarla tekrar çalıştırmak `son.pt` üzerinden son kaydedilmiş dönemden sürdürür. Kesilmiş dönem baştan yürür. Colab sıfırlanmasına karşı özel çıktı dizinini koruyun.
- `a.pt`, `b.pt`, `c.pt` en iyi EMA durumlarıdır. `metrik.json` eğitim günlüğüdür. A ham model/ham giriş, B ham model/iyileştirilmiş giriş, C ortak model/ham giriş, D ortak model/iyileştirilmiş giriş kullanır. B, b aşamasının kazanç ağını, D ise c aşamasınınkini kullanır. Karta giden çift B ve D arasından yalnız doğrulama mAP50 değeriyle seçilir ve `onnx.json` içine yazılır. `ablasyon_val.json` ve `ablasyon_test.json` sınıf AP50 ve makro ortalama için 0–1 aralığında sonuç verir.
- Çözümleme her adımda merkez için hücre indisi artı ham kaymayı adımla çarpar. Boyut için üstel dönüşüm adımla çarpılır. Skor iki sigmoidin çarpımıdır. Skor eşiği 0,001, sınıf başına NMS IoU eşiği 0,55 ve üst sınır 100 tahmindir. Bu eşik eğitim bittikten sonra doğrulama kümesinde 0,40–0,70 arasından seçildi. Teslim edilen ağırlıklarda dönem seçimi de 0,55 ile yapıldı. IoU ≥ 0,5 eşleşmelerinden 101 noktalı AP hesaplanır. %95 aralıklar aynı görüntü örnekleriyle 1.000 bootstrap tekrarının yüzdelikleridir. Sınıfı eksik tekrarlarda ilgili AP ve ortalama tanımsızdır. Geçerli sayılar ayrıca yazılır.
- `gain_net.onnx` için lowres [1,3,160,160] → gain [1,3,640,640], `detector.onnx` için image [1,3,640,640] → p8/p16/p32 [1,7,80/40/20,80/40/20]. Girişler float32 RGB 0–1, ham kanallar tx,ty,tw,th,obj,cls0,cls1 sırasındadır. Opset 11 kullanılır. BN katlanır. `onnx.json` işlem listesini, evrişim GMAC toplamını, IR sürümünü ve CPU sayısal farklarını içerir. Kart derlemesi ve TIDL hızlandırma oranı ayrıca ölçülmelidir.

## Bulunan dört hata ve düzeltmeleri

### 1. Kayıp maskesi çok genişti

İlk koşuda doğrulama mAP50 11. dönemde 0,460 ile tepe yaptı, 34. dönemde 0,198'e düştü. En iyi dönemde bile insan AP50 0,779 iken araç AP50 0,141 kaldı. 400 doğrulama karesinde 0,2 güvenin üzerinde, gerçek araçla örtüşmeyen 11.896 araç tahmini vardı.

Eksik doğrulanmış karelerde bütün arka plan ve karşı sınıf kaybı kapatılıyordu. Bu karelerde ağ yanlış tespit için ceza almıyor, insan kutusunun araç olmadığını da öğrenmiyordu. Maske yalnız şüpheli bölgelere daraltıldı, sınıf kaybı her karede açıldı, kırpma ve dengeli örnekleme eklendi. İkinci koşu (`--dakika 182`) bulanık doğrulama kümesinde 0,655'e çıktı.

### 2. Ağ insanı değil, gizlilik bulanıklığını öğrenmişti

Gizlilik için eğitim, doğrulama ve test karelerinin hepsinde kişilerin baş bölgesi bulanıklaştırılmıştı. İkinci koşunun yüksek insan başarımı bundan geliyordu. Aynı test karelerinin bulanıksız asıllarında insan AP50 0,781 yerine 0,015 çıktı. Ağ, kişiyi başına konan bulanık dikdörtgenden tanıyordu. Doğrulama kümesi de aynı işlemden geçtiği için hata orada görünmedi.

Düzeltme üç parçadır:

- `asil_kareler.py` eğitim ve doğrulama karelerini bulanıksız asıllarıyla değiştirir. Model seçimi artık bulanıksız karelerle yapılır.
- `ortak.py` içindeki `bulanik_ornek` eğitim sırasında kişi başlarının %30'unu bulanıklaştırır, karelerin %30'unda da ilgisiz yerlere sahte bulanık bölge koyar. Böylece bulanıklık tek başına insan işareti olmaz.
- O sürümde test sonucu hem yayımlanan (bulanık) hem asıl (bulanıksız) karelerde ölçüldü. Güncel test seti doğrudan bulanıksız karelerden oluşur.

Üçüncü koşu ikinci koşunun algılayıcısından ve kazanç ağından başladı. Komutu `--algilayici tiny --dakika 115 --parti 12` ile verildi. a aşaması 11, c aşaması 6 dönem, toplam koşu 93 dakika sürdü (tek T4).

| Bulanıksız doğrulama, 400 kare, FP32 | Insan | Arac | mAP50 |
|---|---|---|---|
| Üçüncü koşu, a aşaması 1. dönem | 0,200 | 0,448 | 0,324 |
| Üçüncü koşu, a aşamasının en iyisi | 0,371 | 0,495 | 0,433 |
| Üçüncü koşu, c aşaması (o sürümün modeli) | 0,381 | 0,494 | 0,438 |

Bu sürümün test kareleri bulanıktı ve insan sonucunu olduğundan iyi gösteriyordu. Güncel test setinde bulanıklaştırılmış kare yoktur.

### 3. Hazır modeli önce ölçmemiştik

Kendi modelimizi üç kez eğittikten sonra TI'nin hazır YOLOX-S-Lite modelini aynı doğrulama karelerinde denedik. Hiç eğitilmeden bizim 0,438 değerimizi belirgin biçimde geçti. Bu yüzden eski ağ bırakıldı ve eğitim bu modelden yeniden başlatıldı. `hazir_olc.py` artık akışın ilk adımıdır.

### 4. Eğitim ile test aynı fotoğrafçıları paylaşıyordu

Veri büyütülürken eklenen kareler test ve doğrulama fotoğrafçılarına göre elenmemişti. Aynı kişinin benzer kareleri iki tarafa da düşmüş, sonuçlar olduğundan iyi çıkmıştı. O koşunun sayıları geçersizdir ve yayımlanmadı. 34.877 karelik temiz listeyle eğitim baştan yapıldı. `veri_genislet.py` artık ortak fotoğrafçıları kendisi eler, testleri `test_ayirma.py` içindedir.
