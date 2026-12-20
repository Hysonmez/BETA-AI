# Teslim kararı: yeni kasis sürümü

## Seçim ve kapsam

Seçilen çıkarım/model: `93f61a70f308eea340e74e1401eaac2c2df7b4b3`; başlangıç ana sürümü `1ba781830e8b1cc496bdf12de86a9b546e937bd3`. Yayın öncesi salt okunur remote kontrolünde `origin/main` yine bu başlangıç commit'iydi. `2a5343c9ecdc9fb27ab33a953288ba3cfa33eec0` belge anlık görüntüsü temel alınarak yalnız MediMotion kapsamındaki teslim değişiklikleri yerel commit için hazırlanır; önceki iki yerel commit korunur. Nihai yerel commit kimliği haricî denetim raporunda ve Git geçmişinde bulunur. Push veya PR yapılmış olduğu iddia edilmez.

**493 ve 666 iç veri sonuçları teslim sürümü seçiminde kullanılmıştır.** Ağırlık/epoch geliştirme seçimi ile daha sonra yapılan teslim sürümü seçimi farklı aşamalardır. Bu iç sonuçlar ikinci aşamaya girdi verdiğinden bağımsız nihai kanıt olarak kullanılamaz. Seçim sonrası yeni bağımsız saha/son kör test yoktur; sekiz görüntülük pilot da daha önce incelenmiştir.

Yeni sürüm seçildi: kaynağa göre ayrımı iyileştirilmiş tanı alt kümesinde iki yol sınıfının AP50'si yükseldi, küçük pilot kazancı tekrarlandı ve araç AP50 0,3751 → 0,3846 oldu. 666 havuzunda toplam yol mAP50 farkı yalnız 0,00057'dir; bu fark güçlü bir üstünlük değildir. Hız kaybı belirgindir. Şartname md.5 doğruluğa odaklanan projede hızı ikincil referans kabul eder; puan ağırlığı, asgari FPS veya finalistlik garantisi uydurulmadı.

Ana sürüm, 30 FPS gibi ölçülmemiş/varsayımsal bir kamera hedefi veya düşük gecikmenin öncelikli olduğu başka bir kullanım için alternatif olarak korunur. Mevcut 3 FPS demo girdisinden 30 FPS kamera başarımı çıkarılamaz.

## Geliştirme ölçümü ve teslim seçiminin kronolojisi

19 Aralık 2026 için TSİ saatleri, Git commit zamanları ve kaydedilmiş koşu zamanlarından alınmıştır:

- 13.05.59: `93f61a7` model/iki görünüm çıkarım sürümünü sabitledi.
- 13.07.59–13.08.11: resmî pilot koşusu, `commit_disi_degisiklik: false` ile `93f61a7` sürümünü ölçtü.
- 13.11.53: `2a5343c` sonuç belgelerini ekledi. Bu iki commit arasında `src/` veya `model/` değişikliği yoktur.
- 13.23.36–13.26.53: ana–kasis–kasis–ana karşılaştırması çalıştı. Daha sonra bunun çıktılarından 493 tanı alt kümesi değerlendirildi ve teslim sürümü kararı verildi.

İlk aşamada ölçülen artefaktların sabit olması, sonraki teslim seçiminin veriden bağımsız olduğunu göstermez. **493/666 iç sonuçları nihai sürüm kararında kullanıldı; bağımsız nihai kanıt değildir.** Kaynaklar [resmî koşu özeti](olcumler/kasis-v2-juri-ozet.json) ve [ABBA günlüğüdür](teslim-kanitlari/kart-karsilastirma.log).

## Aynı koşullardaki yöntem

- Aynı fiziksel O1, Ubuntu 24.04, Python 3.12, EdgeAI 11.0 / TI ORT 1.15; yeni yazılım yüklenmedi. Root altında ağ ad alanı yalıtıldı. Kartta paralel eğitim veya başka çıkarım işi çalıştırılmadı.
- Sıra ana–kasis–kasis–ana; veri başına üç ısınma karesi. İki tekrarın sınıf skorları birebir aynı çıktı. Tekrarlar yeni veri örnekleri veya bağımsız istatistiksel deneyler değildir.
- Aynı görüntü/etiket özetleri, skor tabanı 0,05, COCO IoU 0,50 ve en fazla 100 tespit/sınıf. Model, kalibrasyon, görüntü dönüşümü ve NMS sürüm farkının parçasıdır; bunlardan yalnız birinin etkisi diye yorumlanmadı.
- Eski yol, özgün tam kare letterbox matematiğini; yeni yol, üretimdeki `tam_kare.infer_full_frame` kodunu kullanır. Üç sınıfı aynı ortak betikle kaydetmek için [karşılaştırma betiği](../training/teslim_karsilastirma.py) kullanıldı. Bu çalışma paket kuran `olcum/calistir.py` kurulum aşamasını yeniden çalıştırmadı.
- İşlem zamanı görüntü hazırlandıktan sonra başlar; önişleme, bütün TIDL çağrıları ve son işlemeyi kapsar. IO, UI/HTTP, JPEG yayını ve IMU kapsam dışıdır. Bu nedenle bu FPS'ler önceki resmî yürütücü FPS'siyle tek bir seri gibi karıştırılmaz. Önceki temiz resmî pilot koşusu ayrıca arşivdedir.
- Ham çıktılar, ortam/sıcaklık kayıtları, model SHA256, 0,30 eşiğinde precision/recall, per-frame zamanlar ve bütün üç sınıfın tahminleri [kanıt dizininde](teslim-kanitlari/karsilastirma.json) bulunur. Skorlar yalnız bu etiketlere göredir.

## 666 görüntülük mevcut havuz

| Ölçüm | Ana sürüm | Yeni kasis sürümü |
|---|---:|---:|
| Çukur/kasis mAP50 | 0,6496 | 0,6502 |
| Çukur AP50 | 0,3784 | 0,4011 |
| Kasis AP50 | 0,9209 | 0,8993 |
| Araç AP50 | 0,3751 | 0,3846 |
| İşlem FPS, iki koşunun ortalaması | 51,30 | 27,51 |

Bu havuz 655 çukur, 258 kasis ve 318 araç kutusu içerir. Farklı kaynaklar yalnız kendi hedef sınıfları için etiketlenmiş olabilir; örneğin araç kaynağındaki yol kusurları eksiksiz etiketlenmiş varsayılmaz. Mutlak precision/AP bu eksik etiket riskinden etkilenebilir. Ortak protokol iki sürümü aynı etiketlerle karşılaştırır.

Kasis AP50 düşüşü yaklaşık 2,16 yüzde puandır. Araç AP50 ek tanıdır; trafik yoğunluğu başarımı değildir.

## Veri kökeni ve 493 görüntülük tanı alt kümesi

Kullanıcının notebook/veri arşiviyle ilk 4.984/996/666 ayrımı yeniden oluşturuldu. İlk eğitim bölümünde 666 test görüntüsünden **31'inin birebir dosya içeriği** bulundu. 173 kasis test görüntüsünün eğitimde aynı kaynak dosya adına sahip adayları vardı; bunların 151'inde 64×64 gri ton küçük resim MSE≤20 (yatay çevirmeye izinli) bulundu. Bu son sayı görsel benzerlik tanısıdır; tek başına bütün resimlerin aynı kimlikte olduğunu ispatlamaz. Örnek bir yatay ayna çifti ayrıca gözle doğrulandı; 151 çiftin tamamının elle incelendiği iddia edilmez.

493 tanı alt kümesi, ilk eğitim dosya içerikleriyle ve kasis kaynak adı adaylarıyla çakışan örnekler çıkarılarak oluşturuldu; tahmin veya başarıya göre örnek seçilmedi. 361 çukur, 52 kasis, 80 araç pozitif görüntüsü; 655/57/318 ilgili kutu bulunur. Ham veri/test etiketleri değiştirilmedi. FPS alt kümedeki kayıtlı kare sürelerinden türetildi; ayrı bir 493-kare kart koşusu yapılmış gibi sunulmaz.

| Ölçüm | Ana sürüm | Yeni kasis sürümü |
|---|---:|---:|
| Çukur/kasis mAP50 | 0,6139 | 0,6323 |
| Çukur AP50 | 0,3787 | 0,4017 |
| Kasis AP50 | 0,8491 | 0,8629 |
| Araç AP50 | 0,3751 | 0,3846 |
| İşlem FPS, iki koşunun ortalaması | 50,46 | 25,88 |

Yeni ince ayar eğitimindeki doğrudan dosya örtüşmeleri daha önce çıkarılmış olsa bile iki model de ilk checkpoint bilgisini taşır. Kaynak adı çakışması ilgisiz aynı adlı örnekleri de dışlayabilir; farklı adlı yakın kopyalar, ülke/sahne korelasyonu ve ilk ön eğitimin etkileri kalabilir. Dolayısıyla **666 ve 493 setlerinin hiçbiri yeni bağımsız saha testi sayılmaz**. [Köken kaydı](teslim-kanitlari/veri-koken-denetimi.json).

## Sekiz görüntülük pilot

| Ölçüm | Ana sürüm | Yeni kasis sürümü |
|---|---:|---:|
| Çukur/kasis mAP50 | 0,1353 | 0,4409 |
| Çukur AP50 | 0,2706 | 0,4059 |
| Kasis AP50 | 0,0000 | 0,4760 |
| İşlem FPS, iki koşunun ortalaması | 47,17 | 15,81 |

Beş çukur ve üç kasis kutusu, iki açık negatif kare vardır; araç AP'si bu pilotta ölçülmedi. 0,30 eşiğinde iki sürüm de açık negatif karelerde toplam bir tespit üretti; yanlış pozitiflerin giderildiği iddia edilmez. Pilot daha önce incelendiğinden yeni kör test değildir. Eski model kasis AP50=0 iken yeni model 0,4760 verdi; yalnız üç kasis kutusundan geniş saha genellemesi çıkarılmaz.

## Etiketsiz örnek video ve hız

1280×720 kayıtlı klip, 38 kare ve kaynak 3 FPS. Üst sınır 180 istenmişti; klip 38 karede bitti. Ham JSON'daki `video180` anahtarı bu üst sınırı adlandırır; 180 kare ölçüldüğü anlamına gelmez. İki sürüme aynı 38 çözülmüş kare verildi; içerik özetleri eşleşti.

| İşlem FPS | Ana | Kasis |
|---|---:|---:|
| İki koşu ortalaması | 41,41 | 14,86 |
| Koşular arası aralık | 40,76–42,06 | 14,84–14,88 |

Video kutu etiketleri olmadığı için doğruluk, recall veya yanlış pozitif oranı verilmedi. Bu hız ölçümü tarayıcı yayını, gerçek kamera, sensör füzyonu veya araç hareketini kapsamaz. Kullanıcının kartta `gst-discoverer` ile bildirdiği 3 FPS kaynak hızı, dosya metaverisiyle de uyumludur. Akış kaynak hızına göre zamanlandığından tam kare gösterimi de bu kaynakta en fazla 3 FPS'tir. Yüksek FPS kaynakta uçtan uca akış hızı ölçülmedi.

## Açık sınırlamalar ve teslim sınırı

- Ubuntu 22.04 referans kartında temiz kurulum bu oturumda denenmedi; kullanıcı kurulum yapılmamasını istedi. Paketlerin bu kartta kurulu olması, başka karta kurulumun doğrulandığı anlamına gelmez.
- Seçilen sürüm için yeni kesintisiz 30–90 saniyelik demo/YouTube eşleşmesi doğrulanmadı. Mevcut YouTube bağlantısı arşiv olarak tutuldu.
- Gerçek ambulans/bağımsız sürüş, klinik yarar, trafik yoğunluğu ve füzyon ablation başarımı ölçülmedi. Demo IMU'su yapaydır.
- İlk checkpointin dosyaya özgü yeniden dağıtım hakkı ve tüm görsel/video kişisel veri/lisans kontrolleri kesinleştirilmedi.
- Yayın öncesi hazırlığın kapsamı yalnız yerel commit'tir; push, PR, form teslimi veya yazılım kurulumu yapılmaz. Şartname v1.3'ün upstream PR gerekliliği [yayın planında](yayin-plani.md) gelecekteki kullanıcı adımı olarak listelendi.

## Yeniden ölçme

Hazır kart ortamında `training/teslim_karsilastirma.py --team TAKIM_KLASORU --variant main|kasis --corpus COCO_TEST_KLASORU --pilot PILOT_KLASORU --video VIDEO --out YENI_CIKTI` komutu kullanılır. Kaynak/model sürümleri, aynı veri ve IO kapsamı korunmalıdır. 666 ham görüntüleri teslim reposuna eklenmedi; yalnız etiket/tahmin/özetler verildi. AP tekrar hesabı bu kayıtlarla yapılabilir; FPS yeniden üretimi için aynı görüntü içerikleri gerekir.
