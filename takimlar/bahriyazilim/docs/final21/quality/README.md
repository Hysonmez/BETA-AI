# STABIL V2.1 · Ölçüm kalitesi ve beklemenin bedeli

[Ön plan](plan.md) · [Girdi özetleri](plan.sha256) · [Sonar eşleme ayrıntıları](sonar-plan.md) · [Doppler dökümü](dvl/doppler.csv) · [İstekler](dvl/paired.csv)

## H2OmniX · Yedi eski seyirde Doppler hız ölçümü

**Temkinli V2.1’in erken öneri verdiği isteklerde, ilk fırsata göre Doppler ile referansın yatay hız farkı ortalama %13,72 azaldı. Sabit dört blok bekleme karşısında ise %9,71 arttı.** Ölçüm kalitesinde genel bir üstünlük gösteremedik.

[Matko Batoš ve Đula Nađ’ın DMIAN kayıtları](https://huggingface.co/datasets/matkodu/dmian-dataset) 100 Hz IMU, 5 Hz Doppler hız ölçer (DVL) ve 10 Hz referans içeriyor. Hızlar araç eksenlerinde. Hız birimini m/s kabul ettik. Referansın DVL’den bağımsızlığını doğrulayamadık. [Atıf ve kullanım koşulları](../../../NOTICE.md) · [Kaynak araştırması](https://doi.org/10.1016/j.conengprac.2026.106991)

Yedi seyirde 355 istek vardı. Temkinli profil 91’inde erken ölçüm önerdi, 264’ünde çekimser kaldı. Bu 91 isteğin 89’unda ilk fırsatla karşılaştırma için geçerli eşleşme vardı. Aşağıdaki satırlarda karşılaştırılan iki yöntemin de aynı istekte geçerli paketi bulunması gerekiyor. Bu nedenle satırların kapsamı farklı.

| Karşılaştırma | Eşlenen | Karşılaştırma ortalaması | STABIL ortalaması | Farkta azalma | Ek bekleme |
|---|---:|---:|---:|---:|---:|
| İlk fırsat | 89 / 91 | 0,08443 | 0,07285 | +%13,72 | +304 ms |
| Sabit dört blok bekleme | 87 / 91 | 0,06446 | 0,07072 | −%9,71 | −94 ms |
| İlk fırsat, çekimser zamanlar dahil | 323 / 355 | 0,11343 | 0,12086 | −%6,56 | +646 ms |

Son satır, çekimser kalınan zamanlarda da bir paket kullanılsaydı ne olacağını gösteriyor. Olumlu önerilerin sonucu tüm isteklere genişletilemez.

- **Dağılım.** İlk fırsatla 89 eşleşmede 33 daha iyi, 23 aynı paket ve 33 daha kötü sonuç var. Eşli farkın ortancası sıfır. Sonradan yapılan uç değer denetiminde bir tek çift toplam net kazancın yaklaşık %48’ini oluşturdu. Bu çifti çıkarmadık.
- **Zaman.** Paketteki ortalama 304 ms ek beklemenin 293 ms’si seçilen hazırlık anlarından kaynaklanıyor. Paket gecikmesinin fazladan kısmında 95. yüzdelik 763 ms. İki ölçümde ilk pakete göre 900 ms aşıldı. Yalnızca 44/89 paket hedef hareket bloğuna yetişti. Hareket için konulan 900 ms sınırı Doppler paketinin teslimini garanti etmiyor.
- **Seyirler.** İlk beş seyrin toplam 173 isteğinden 6 öneri ve 5 geçerli çift çıktı. Son iki seyrin 182 isteğinden 85 öneri ve 84 geçerli çift çıktı. 89 çiftin 84’ünün yalnız iki seyirden gelmesi belirsizliği artırıyor. Altı katkı veren seyri 5.000 kez eşli yeniden örnekleyince ortadaki %95’lik aralık ilk fırsata göre +%7,13 ile +%18,46, sabit beklemeye göre −%13,00 ile +%22,16 oldu. Bu aralıkların başka teknelerde geçerliliği sınanmadı.
- **Öğrenmenin payı.** [Ortak olumlu kararlar](dvl/common.csv) üzerindeki 90 geçerli çiftten her birinde temkinli V2.1 ile V2.0 aynı Doppler paketine ulaştı. Temkinli sabit profil de aynı paketleri seçti. İlk fırsata göre görülen fark çevrimiçi öğrenmeye atfedilemez.
- **Duyarlılık.** [Paket bekleme sınırı](dvl/sensitivity.csv) 200 ms’ye indiğinde ortalama farkta azalma %7,21’e düştü. 400 ms’de %13,31 oldu. 300 ms sınırı altında referans saati ±50 ve ±100 ms kaydırılınca azalma %13,02 ile %14,24 arasında değişti.

### Yeniden çalıştırma

Önce [kaydedilmiş V2.1 kararları](../../v21/replay/cautious/requests.csv) IMU sırası ve çıktılarıyla eşleştirilir. Ardından [önceki çalışmanın DVL matrisi](../../v16/benefit/README.md) okunur. Her adımda bir hazırlık bloğunun kesin bitişinden sonra yalnızca ilk paket alınır. En geç 300 ms içinde gelmeli ve referans zaman aralığı en çok 200 ms olmalıdır. Geriye dönük paket seçimi yok. Hız karşılaştırması her paketin kendi saatinde iki yatay vektör arasındaki Öklid uzaklığına dayanır. Tekne ya da sensör üzerinde fiziksel müdahale yapılmadı.

Takım klasöründen ve yeni bir çıktı diziniyle çalıştırın.

```sh
python3 -B -m training.quality_final run/quality_dvl
python3 -B -m unittest discover -s tests -p 'test_quality_final.py'
```

## Pontoon of Science · Yeni teknede sonar kontrolü

[Kaynak sayfası](https://seaward.science/data/pos/) · [Kaynak çalışma](https://journals.sagepub.com/doi/10.1177/02783649211044749) · [Sabitlenen eşleme](sonar-plan.md) · [Girdi kimlikleri](pond/source.json) · [Sonuç tablosu](pond/summary.csv) · [Eşlemeler](pond/paired.csv)

Kristopher Krasnosky, Christopher Roman ve David Casagrande’nin Pontoon of Science araştırma teknesiyle Rhode Island’daki Beach Pond tatlı su gölünde yaptığı tarama kullanıldı. Bu araç daha önceki H2OmniX sonuçlarından ayrıdır. Araştırmacılar GPS, PPS ve NTP ile saatleri eşlediklerini bildiriyor. İki akışta da ROS mesajının kendi saatini aldık, ilk IMU zamanını ortak başlangıç yaptık. Saatleri sonuçlara göre kaydırmadık.

MicroStrain 3DM-GX5-45 cihazının 100 Hz ham ivme ve açısal hızları karar girişidir. Jiroskobu rad/s’den °/s’ye çevirdik. Norbit sonarının nokta bulutları seçim girdilerine katılmadı. İstek başına tek erken kararı, bunun ardından on hazırlık örneğini ve hazırlıktan kesin olarak sonraki ilk sonar paketini kullandık.

Bu kontrol **paket içi tutarlılığı** ölçer. Her sonar kesitinde yatay uzaklığı derinliğinin yarısını geçmeyen geçerli merkez noktalarını aldık. En az on noktaya yatay yayılımı en geniş yönde bir doğru uydurduk. Noktaların bu doğruya göre mutlak düşey sapmalarının ortancasını hesapladık. Daha küçük değer, taranan kesitin bir doğruya daha yakın olduğunu gösterir. Gerçek zemin pürüzleri, bitki, ışın kırılması ve teknenin farklı anda farklı yeri taraması aynı göstergeyi etkileyebilir. Bağımsız derinlik referansı olmadan bu hesabı mutlak sonar doğruluğuna çeviremeyiz.

**50 dakika 4,747 saniyelik kesintisiz girişte** 300.479 IMU örneği vardı. Örnek aralıkları 9–10 ms. [Dış seyir kararları](../pos/requests.csv) 601 isteğin 392’sinde erken öneri verdi. Hareket sınırını aşan sekiz öneri de dahil olmak üzere tüm olumlu kararları değerlendirmeye aldık.

**Sonar saatindeki kesinti** yalnız eşzamanlı ölçüm analizini etkiledi. 33.807 paketin 1.792’si orta bölümde farklı bir saat başlangıcına geçti. [Saat sorunu ve ek denetim](clock-note.md) sonuçları eşleştirmeden önce kayda geçti. Bu bölümdeki paketler ile düzelme sonrasındaki ilk paket kullanılmadı. 99 olumlu öneri için geçerli eşleşme yoktu, kalan 293 çiftte 290 seçili paket hedef bloğa yetişti.

| Karşılaştırma | Çift | Karşılaştırma ortalaması | STABIL ortalaması | Sapmada azalma | Ek bekleme |
|---|---:|---:|---:|---:|---:|
| İlk fırsat | 293 | 0,020748 | 0,020991 | −%1,17 | +316 ms |
| Sabit dört blok bekleme | 293 | 0,024521 | 0,020991 | +%14,40 | −84 ms |

- İlk fırsatla 106 çiftte sapma daha düşük, 66’sında aynı, 121’inde daha yüksek. 39 zaman bloğu üzerinden eşli örnekleme aralığı −%4,13 ile +%1,39. Bekleme farkının 95. yüzdeliği 813 ms. Hiçbir çiftte 900 ms aşılmadı.
- Sabit dört blokla karşılaştırmanın örnekleme aralığı −%2,01 ile +%35,66. [Saat sorununun öncesi ve sonrası](pond/periods.csv) ayrıldığında sabit beklemeye göre sapma ilk 171 çiftte %20,21 azaldı, sonraki 122 çiftte %0,62 arttı. Genel bir iyileşme kanıtı oluşmadı.
- Temkinli profil ile onun sabit sürümü 293 geçerli ortak istekte aynı paketi aldı. Bu profilde sonar açısından öğrenmeye özgü bir katkı ölçülmedi.

### Beach Pond verisini hazırlama

[ROS arşivinin](https://seaward.science/files/pos-datasets/bag/beach_pond.tar.gz) başından 740.294.656 bayt kullanıldı. Dosyanın tamamı varsa okuyucu aynı sınırda durur. Arşivin ilk bölümünün SHA-256 özeti [kaynak kaydında](pond/source.json) yer alıyor. Son eksik ROS parçası işlenmiyor. Veri sitesinde açık bir yeniden dağıtım izni doğrulanamadığı için ham veri ve dönüştürülmüş sensör dizileri pakette yer almıyor. Komutlar takım klasöründe, boş çıktı yollarıyla çalıştırılır. Gerekli sürümler NumPy ve ONNX Runtime içeren ana çalışma ortamındaki sürümlerdir.

```sh
mkdir -p run
python3 -B -m training.quality_final_pond beach_pond.tar.gz run/beach.npz --mib 706
python3 -B -m training.final21 run/pos --external run/beach.npz
python3 -B -m training.quality_final_clock beach_pond.tar.gz run/beach.npz run/sonar.npz
python3 -B -m training.quality_final_sonar run/beach.npz run/pos run/sonar.npz run/quality_pond
```
