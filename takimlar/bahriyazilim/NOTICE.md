# STABIL · Kaynaklar ve kapsam

Kökteki MIT bildirimi ekibin yazdığı yazılım içindir. Şu bileşenler için ayrı kaynak ve izin bilgileri geçerlidir.

- [Pohang Canal Dataset](https://github.com/dhchung/pohang_canal_dataset), Dongha Chung, Jonghwi Kim, Changyu Lee ve Jinwhan Kim, KAIST MORIN Lab, 2023. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Dönüşümler](test-seti/README.md) pencereleme, açısal hız ve yönelim özetlerini içerir. Test kesiti, data/gyro dosyaları, panellere gömülü seyir kesitleri ve türetilmiş etiketler bu kaynaktan gelir. Kaynak sahiplerinin projeyi onayladığı ima edilmez.
- Model ağırlıklarına ve TI derleyici çıktılarına MIT kapsamında ek hak vermiyoruz. Takımın sıfırdan eğittiği modeller ve türetilmiş veriler ticari olmayan araştırma için paylaşılıyor. Üreticiye ait derlenmiş TIDL çıktıları dahil edilmedi.
- [ICM sürücüsü](docs/ICM-LICENSE.txt) kendi telif bildirimiyle birlikte gelir. Python bağımlılıklarının lisansları ilgili dağıtımlardadır.
- Claude ile yapılan STABIL V0.1 teknik incelemesinden alınan ve uyarlanan parçalar canlı akış koruması, ofset deneyi, karşı testler ve yapay stres senaryolarıdır. İncelemeye ait Word dosyası bu pakete dahil edilmemiştir.

## V0.5 bağımsız gemi ölçümü

R/V Gunnerus, 31 Ekim 2023. NTNU, Jisang Ha ve Henrique M. Gaspar tarafından düzenlenen [hareket ölçümleri](https://github.com/shiplab/gunnerus/tree/16dec166a19ec117e75a6ac2a108a2309b4c294c/operational/wave-shielding-2023) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Wang T., Skulstad R., Holmeset F.T., Halse K.H., Hildre H.P., Zhang H. (2025). [Full-scale experimental research on wave shielding effect of RV Gunnerus for offshore operations](https://doi.org/10.1016/j.oceaneng.2024.120189), Ocean Engineering 320, 120189. Bu projede Seapath akışından konum ve mutlak zaman çıkarıldı. Göreli zaman, yalpa, baş-kıç açısı ve yön grubu saklandı. Tahminler ve kıyaslar STABIL ekibine aittir. Veri sahiplerinin onayı ima edilmez. Bu tarihsel deneye ait ham dosyalar V1.0 paketine dahil edilmedi.

## CANOE • V0.7

Canadian Aquatic Navigation for Observation of the Environment, University of Toronto Institute for Aerospace Studies, Autonomous Space Robotics Lab. [Arşiv](https://registry.opendata.aws/canoe/) · [Veri tanımı](https://github.com/utiasASRL/pycanoe/blob/main/DATA_REFERENCE.md) · [Kaynak lisansı](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Üç IMU akışının ilk 30.000 satırından konumsuz, göreli zamanlı, onar örnekte bir ortalama jiroskop ve RMS kesitleri türettik. Kullanılan hareket kesitlerinin kaynak bilgileri [seyir listesinde](docs/sources08.json) bulunur. Açısal hız birimini rad/s kabul ettik. Belgede açık birim yok. 90.000 örnekte dereceye çevrimden sonra 1/131,072 °/sn adımla uyum ve 10 ms ortanca örnekleme aralığı kontrol edildi. Ölçeğe bağlı sonuçlar bu varsayıma koşulludur. Kaynak sahiplerinin onayı ima edilmez.

## V0.8

[CANOE](https://www.canoedataset.com/), UTIAS Autonomous Space Robotics Lab. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). İlk üç sefer ve beş ek sefer için konumsuz jiroskop ortalamaları, RMS hedefleri ve göreli zamanlar türetildi. Ek olarak sol kamera keskinlik göstergeleri, karelerin içerik özetleri ve NovAtel kamera anındaki açısal hız normları hesaplandı. Görüntüler ve konum sütunları dağıtılmıyor. Kaynak seferler ve parçaların SHA256 değerleri docs/sources08.json dosyasındadır. Kaynak sahibinin onayı ima edilmez. Kamera ile IMU'nun farklı donanım saatleri ve zaman eşleştirme sınırı yorumda dikkate alınmalıdır.

## V0.9
CANOE kaynağı ve birim varsayımı V0.8 ile aynı. Dört seferin daha ileri zamanlarındaki konumsuz jiroskop, dönüş yolu ve açı toplamları kullanıldı. Aralıklar ve özetler docs/suffix09.json içinde.

[DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d/test), Matko Batoš ve Đula Nađ, H2OmniX ASV. [DMIAN: Deep learning-based Multi-IMU fusion for enhanced marine aided navigation](https://doi.org/10.1016/j.conengprac.2026.106991), Control Engineering Practice 173 (2026) 106991. [Apache 2.0](docs/DMIAN-APACHE.txt). Değişikliklerimiz: Beş test seyrinden 100 ms bloklar, konumsuz jiroskop kesitleri, bağıl zamanlar, ikinci ve üçüncü IMU büyüklükleri, referans dönüş hızı, yatay DVL farkı ve eşleme sırası çıkardık. Mutlak zaman veya konum yok. Birimler rad/s ve m/s varsayılmıştır. Kaynakta birim açıkça yazılmadığından mutlak değerlere ihtiyatla yaklaşılmalıdır. Bu çalışma veri sahipleri tarafından onaylanmış değildir.

## V1.0

CANOE verisinin aynı dört seyrinden daha sonraki zaman aralıklarını [ayrı bir kayıt listesiyle](docs/sources10.json) kullandık. UTIAS ASRL [kaynak lisansı](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) CC BY 4.0. Jiroskobu derece/saniyeye dönüştürdük, konum ve mutlak zamanı çıkardık, onlu bloklara ayırdık ve RMS hedeflerini hesapladık. Ek 481 görev ana değerlendirme setine dahil değildir. Ağırlıklar ve üreticiye özgü çıktılar hakkında önceki kapsam sınırları geçerlidir. Şablon MIT lisansı takım koduna aittir.

## V1.1 · Ek DMIAN kayıtları

Yukarıdaki DMIAN atfı, [Apache 2.0 lisansı](docs/DMIAN-APACHE.txt) ve birim varsayımları bu bölüm için de geçerlidir. Kaynak sürümü 2b26499bfd121d593760a967046e34332720411d. 06–09 eğitim, 10–11 geliştirme, 12–13 son doğrulama, 01–05 önceki deneylerle kıyas içindir. Türetilen kesitlerde bağıl zamanlar, yerel hız bileşenleri, jiroskop özetleri, referansa göre hata ve yerel örnek sıraları bulunur. Konum ve mutlak zaman içermez. Ham kayıtlar ve TI derleme aracı dağıtılmaz. Yeni model ekibin çalışmasıdır.

## Seyir bazında ek denetim

DMIAN 01–11 kayıtlarını aynı atıf ve Apache 2.0 hükümleriyle kullandık. docs/juri/folds11 altındaki ağırlıklar her defasında bu seyirlerden onuyla hesaplandı. 06–09 numaralı ek kısımlar data altında yer alır. Aynı teknenin arşivlerini içerirler. Konum, mutlak zaman ve ham iz paylaşılmamıştır. Resmî ana test setine yeni eğitim kayıtları eklenmedi.

## V1.2 · IMU 1 hareket özetleri

DMIAN 01–13 için yukarıdaki kaynak, sürüm ve Apache 2.0 lisansı geçerlidir. Matko Batoš ve Đula Nađ'ın H2OmniX kayıtlarından göreli blok sonları, 20 ve 50 ms ortalama açısal hız vektörleri ile 50 ms hız RMS değerleri türetildi. GPS, cihaz kimliği, mutlak saat ve 100 Hz ham kayıt dağıtılmaz. IMU 2 ve 3 sonradan denetimde kullanılır.

## V1.3 · Karşılaştırma ve donanım kayıtları

data/replay13 içindeki CANOE özetlerinde V1.0'ın dört kesitini sürekli göreli bloklara çevirdik. Aynı UTIAS ASRL kaynağı, birim varsayımı ve CC BY 4.0 geçerli. DMIAN 01–13 için ek değerlendirme dizileri hız büyüklüğü, referans aralığı ve pencere sonu hatasından oluşur. Matko Batoš ve Đula Nađ, aynı kaynak sürümü ve Apache 2.0. Ek sıralama ağırlıkları ile iç doğrulama özetleri yalnız 01–11 kullanılarak ekibimiz tarafından üretildi. Bu ağırlıklar ana yarışma betiğinde kullanılmaz. Konum ve ham seyir dosyaları paylaşılmaz. O1-14 üzerindeki ölçümlerimizden süre, jiroskop RMS, süreç yükü, sıcaklık ve ONNX Runtime düğüm kayıtlarının ilgili bölümlerini ekledik. TI derlenmiş ikilileri, sistem kitaplıkları ve bağlantı bilgileri teslim paketinin dışındadır.

## V1.4 · Ek seyir kesitleri ve yeni tekne

- [CANOE, UTIAS Autonomous Space Robotics Lab](https://registry.opendata.aws/canoe/). Yukarıdaki CANOE atfı ve [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) geçerlidir. Aynı dört seyrin daha sonraki bölümlerinden gövde açısal hızı, göreli zaman ve RMS özetleri üretildi. Dosya konumları ve kaynak özetleri [sources.json](docs/v14/sources.json) içinde.
- Niazmand Bilandi, Rasul, Roshan, Fatemeh, Mancini, Simone ve Vitiello, Luigi (2026). [Dataset for Sea-Trial Data Processing and Manoeuvring Analysis of a Rigid Inflatable Boat (RIB) MITO 31](https://data.mendeley.com/datasets/pz37h8vtjt/1). Mendeley Data, V1, DOI 10.17632/pz37h8vtjt.1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Üç ham kayıttaki PRDID açıları ve zaman damgaları kullanılarak gövde dönüş hızları türetildi. data/mito14 altında yalnız hız özeti, RMS ve sıra numarası var. Dönüşüm ve sonuçların yorumu ekibe aittir. Kaynak yazarlar tarafından onaylandığı anlamına gelmez.
- DMIAN ve Pohang için bu belgedeki önceki atıflar ve lisanslar uygulanır. Yeni modeller kaynak kayıtların konumsuz özetleri üzerinden çalışır. Üreticiye özgü TI ikili dosyaları proje ZIP'ine dahil edilmez.

## V1.5 ve V1.6 ekleri

- **E. Shami ve M. Namvar**. *Drift-Bounded Geomagnetic Navigation Using Low-Cost Inertial Sensors and a Fluxgate Magnetometer*. [85 km yüzey teknesi deneyi, Zenodo 18390431](https://doi.org/10.5281/zenodo.18390431), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Yalnız jiroskop kullanıldı. Birimleri dönüştürdük, blok ortalamaları ve RMS hesapladık, konum içermeyen istekler hazırladık. [Kaynak ve yöntem](docs/v16/extra/extra16.md). Bu yazarlar STABIL’e onay vermiş sayılmaz.
- V1.5 ve V1.6 eğitim özetleri ile model karşılaştırmaları, yukarıda anılan Pohang ve DMIAN kayıtlarından yararlanır. Pohang için ticari olmayan kullanım kısıtı korunur. V1.6 model ve deney dosyaları için genel bir ticari izin verilmez. DMIAN kayıtlarından ivme, jiroskop ve konum içermeyen hız değerlendirmeleri türetilmiştir. [Doppler](docs/v16/doppler/README.md) ve [ek sensör karşılaştırmaları](docs/v16/predictability/README.md) bu kaynağa dayanır.
- [CANOE](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) CC BY 4.0 koşulları yeni tarih kesitleri ve 20 ms / 100 ms jiroskop özetleri için de geçerlidir. [Bayt aralıkları](docs/v16/cuts.json), [son iki kesit](docs/v16/fast/cuts.json) ve [zamanlama deneyi](docs/v16/pace/plan.md) dönüşümleri belgeler. [MITO 31](https://data.mendeley.com/datasets/pz37h8vtjt/1) verisinden türetilen karşılaştırmalar için önceki CC BY 4.0 atfı ve [yöntem](docs/v16/mito/README.md) geçerlidir.
- Başka ekiplerin kodu, ağırlıkları ve görsel materyalleri eklenmedi. Kullanılan TI araçlarına ve çalıştırma ortamına üreticinin koşulları uygulanır. Demo için ek olarak Node.js, yerel Playwright ve H.264 dönüştürmesinde FFmpeg kullanıldı.

## V1.7

[CANOE, UTIAS Autonomous Space Robotics Lab](https://registry.opendata.aws/canoe/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Beş eski takip parçası eğitim veya geliştirmeye ayrıldı. İki yeni son parçadan göreli zaman ve hareket özetleri çıkarıldı. DMIAN ve CANOE'nin seçili kesitlerinden jiroskop ve ivme pencereleri türetildi. DMIAN'ın yukarıdaki kaynak ve Apache 2.0 koşulları, Pohang'ın ticari olmayan kullanım koşulları geçerlidir. [Veri ayrımı](docs/v17/sources.json) · [Hareket kesitleri](data/confirm17/manifest.json)

Aleksander Chernyavskiy, 2022. [Realistic GPS and IMU data, Zenodo](https://doi.org/10.5281/zenodo.6557994) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Üç açısal hız sütunu derece/saniyeye çevrildi. Konum, mutlak zaman ve teknenin rota bilgileri çıkarıldı. [Kapsam, dönüşüm ve sınırlamalar](docs/v17/blind/README.md). İşlem ve yorumlar STABIL ekibine aittir. Kaynak sahiplerinin desteği ima edilmez.

O1-11 araştırma denemesinde kullanılan ONNX Runtime 1.16.3 ve NumPy 1.26.4 sistemden ayrı geçici dizindeydi. Bunların kurulum dosyaları veya kart erişim bilgileri pakette yer almaz.

## V1.8

Anum Pirkani (2024), veri toplama Dillon Kumar, University of Birmingham. [STREAM · Maritime Environment, Side-looking Perspective](https://doi.org/10.5281/zenodo.14174138), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Valkyrie VI üzerine sabitlenen PC4 Xsens cihazının üç eksenli açısal hızları derece/saniyeye çevrildi. Konumsuz ve göreli zamanlı IMU pencereleri, kararlar ve paneli Bahriyazılım ekibi üretti. [Hazırlama, dönüşümler ve doğrulama](docs/v18/novel/README.md). Kaynak sahiplerinin projeyi onayladığı ima edilmez.

V1.8 eski kaynaklardan türetilmiş test pencereleri ve önceki sürümlerin modellerini de kullanır. Bunların yukarıdaki lisans ve kullanım koşulları devam eder. Kartın geçici bağımlılıkları paketlenmedi.

## V2.0 için ek kaynaklar

- [DIMDA, DTU, sürüm 1](https://doi.org/10.11583/DTU.35249317.v1). Morgan Pierre André Louédec, Dimitrios Dagdilelis, Mogens Blanke, Rasmus H. Andersen ve Roberto Galeazzi. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). IMU ölçümleri birleştirildi. Her dört tam örneğin ortalaması alındı. Zaman başlangıca göre, jiroskop °/s cinsinde saklandı. Konum ve yönelim çıkarıldı. Türetilen dosya ve değişiklikler [veri bildiriminde](data/dimda20/manifest.json).
- [Shipborne Heave Measurement Dataset for Multi Antenna GNSS and IMU Fusion](https://doi.org/10.17632/wv5bwx694m.1), Pengfei Sun, Shengli Wang, Ranshuo Zhao, Mendeley Data. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Yalnız açık deniz IMU kaydı ek eğitimde kullanıldı. Kesintilerde ayrılan bölümler ve yorumlanan birimler [veri bildiriminde](docs/v20/sources/heave.json). Kaynak dosyalar bu pakette dağıtılmıyor.
- [Pohang Canal Dataset](https://github.com/dhchung/pohang_canal_dataset), Dongha Chung, Jonghwi Kim, Changyu Lee ve Jinwhan Kim. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). 00–02 kayıtlarının altı ham ekseni jiroskop birim dönüşümüyle ek eğitimde kullanıldı. [Dönüştürücü](training/import_train20.py) ve [özetler](docs/v20/sources/pohang.json) sağlandı.

## V2.1 için ek kaynak

Daniel Filipe Campos, INESC TEC (2020), [ROAM@CRAS](https://doi.org/10.25747/66gt-m481), SENSE aracının harbor0 kaydı. [Araştırmacının arşivi](https://github.com/danielfbcampos/ROAM-CRAS) ve arşiv koşulları uyarınca türetilen hareket kesiti [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) kapsamındadır. Bahriyazılım ekibi ilk bölümden altı IMU eksenini seçti, jiroskop birimlerini derece/saniyeye çevirdi, ikişer okumayı ortaladı ve göreli zaman kullandı. Konum ve görüntüler dahil edilmedi. [Kaynak ve dönüşüm](data/sense21/KAYNAK.md) · [Kesit bilgileri](data/sense21/manifest.json)

## V2.1 ek karşılaştırmalar

- Kristopher Krasnosky, Christopher Roman ve David Casagrande. [Pontoon of Science, Beach Pond · Seaward Science](https://seaward.science/data/pos/) ve [IJRR makalesi](https://doi.org/10.1177/02783649211044749). IMU ve Norbit sonar kayıtlarından hareket kararları ve yerel geometrik sapma karşılaştırmaları üretildi. Ham kayıtlar ve yeniden örneklenmiş sensör dizileri dağıtılmıyor. [Dönüşüm ve sınırlamalar](docs/final21/quality/README.md).
- jclboeng. [Sualtı görüntü, IMU ve sonar arşivi](https://huggingface.co/datasets/jclboeng/underwater-img-imu-sonar-datasets/tree/96385ed27da0eb6802a0538cf47de1da04e755d8). [Apache License 2.0](docs/DMIAN-APACHE.txt) kapsamında, dörder satırdan ortalama ve göreli saatle altı eksene dönüştürülen [GX-MTI verisi](data/sea_final/KAYNAK.md). Su üstü seyri olarak tanımlanmadı.

## Öneri denetimi için ek CANOE kesitleri

UTIAS Autonomous Space Robotics Lab, [CANOE](https://registry.opendata.aws/canoe/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ağustos 2025’e ait dört seyrin [on aralığından](data/onay/sources.json) jiroskop ölçümlerini aldık. Radyanları dereceye çevirdik, onar örneği ortalayıp RMS hedeflerini ve göreli zamanları hesapladık. [Pencereler](data/onay/) ve [iki sürekli kesit](data/akis/) aynı kaynaktan türetildi. Mutlak saat, konum ve görüntü kullanılmadı. Bu türevlerde aynı veri lisansı geçerlidir. Kaynak kurumun onayı ima edilmez.
