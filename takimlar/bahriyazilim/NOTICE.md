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
