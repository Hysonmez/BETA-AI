> Arşiv kaydıdır. Güncel seçim, kaynak örtüşmesi bulguları ve ölçüm kapsamı için [teslim kararına](teslim-karari.md) bakın. 666 seti bağımsız saha doğruluğu sayılmaz.

> Aşağıdaki ağırlık/görünüm geliştirme aşamasından sonra, teslim edilecek sürümün kararı 493/666 iç sonuçlarından da yararlanmıştır. Bu sonuçlar seçim sonrası bağımsız nihai kanıt değildir.

# MediMotion kasis iyileştirmesi — kart sonucu

19 Aralık 2026. Test edilen kod/model commit'i: `93f61a70f308eea340e74e1401eaac2c2df7b4b3`. Dal: `codex/medimotion-speed-bump-fix`.

| Sabit 8 görüntülük jüri pilotu | Önce | Sonra |
|---|---:|---:|
| mAP@0,5 | 0,1353 | 0,4409 |
| Çukur AP50 | 0,2706 | 0,4059 |
| Kasis AP50 | 0,0000 | 0,4760 |
| FPS | 39,17 | 15,15 |
| Ortalama gecikme (ms) | 25,53 | 66,01 |
| p95 gecikme (ms) | 36,97 | 75,22 |

Jüri pilotundaki mAP artışı 30.56 yüzde puandır. İki görünüm, görüntü başına iki ağ çağrısı gerektiriyor: yeni koşuda toplam 16 TIDL çağrısı doğrulandı. Hızdaki düşüş gerçek bir maliyettir; FPS ön işleme, iki görünüm ve son işlemeyi kapsar.

## Aynı testin doğrulanması

- `olcum/calistir.py --takim medimotion` root ve internetsiz değerlendirmede başarıyla tamamlandı; `commit_disi_degisiklik: false`.
- Resmî ölçüm betiği, sekiz pilot görüntüsü ve etiketleri başlangıç commit'ine göre değişmedi. IoU=0,50, çukur/kasis sınıf ortalaması ve 0,05 sonuç filtresi korundu. Takımın çıkarım kodu ve modeli değişti.
- Her ağ çağrısında TIDL çalışma zamanları denetlendi; CPU'ya sessiz geri dönüş kabul edilmedi.
- Kart Ubuntu 24.04 / Python 3.12 / EdgeAI 11.0 kullanıyor. Yarışmanın Ubuntu 22.04 referans ortamıyla birebir eşdeğerlik iddia edilmiyor.
- [Önceki jüri sonucu](olcumler/kasis-v2-juri-once.json), [yeni jüri sonucu](olcumler/kasis-v2-juri-sonra.json), [resmî ortam/commit kaydı](olcumler/kasis-v2-juri-ozet.json).

## 666 görüntülük iç testte gerileme kontrolü

| Ölçüm | Önce | Sonra |
|---|---:|---:|
| mAP@0.5 | 0,6496 | 0,6502 |
| Çukur AP50 | 0,3784 | 0,4011 |
| Kasis AP50 | 0,9209 | 0,8993 |
| FPS | 47.90 | 27.56 |

Toplam iç test mAP'si hemen hemen aynı kaldı. Kasis AP50 yaklaşık 2,16 yüzde puan geriledi; çukur AP50 yükseldi. Bütün veri dağılımlarında veya her sınıfta iyileşme iddia edilmiyor. Bu ölçüm aynı takım değerlendirme koduyla yapılan ek gerileme kontrolüdür; sekiz görüntülük resmî pilot koşusundan ayrıdır. [Önce](olcumler/kasis-v2-ic-test-once.json), [sonra](olcumler/kasis-v2-ic-test-sonra.json).

666 görüntü 663 benzersiz dosya içeriği içeriyor; yeniden oluşturulan test içerikleri karttaki içeriklerle eşleşiyor. Yeni 12 turluk ince ayarın eğitim bölümünde bunlarla aynı dosya içeriği yoktur. Ancak daha sonra yeniden kurulan ilk eğitim ayrımında 31 birebir test kopyası bulundu; iki sürüm de o başlangıç checkpoint'inin bilgisini taşır.

Bu arşivdeki ilk ölçüm aşamasında model ve iki görünüm kodu `93f61a7` ile 19 Aralık 2026 13.05.59 TSİ'de sabitlenmişti. Resmî pilot koşusu 13.07.59–13.08.11 TSİ'de bu temiz commit'i ölçtü; `2a5343c` 13.11.53 TSİ'de sonuç belgelerini ekledi ve bu iki commit arasında model/çıkarım dosyaları değişmedi. Bu dar aşamada artefaktların değişmemesi, iç verilerin sonraki bütün seçimlerden bağımsız olduğu anlamına gelmez.

**Daha sonraki nihai teslim sürümü seçimi 493/666 iç sonuçlarını kullandı.** ABBA karşılaştırması 13.23.36–13.26.53 TSİ'de yapıldı; 493 tanı alt kümesi ve teslim kararı bu karşılaştırmanın ardından değerlendirildi. Dolayısıyla bu sonuçlar nihai seçim açısından bağımsız kanıt değildir; seçim sonrası bağımsız nihai/kör test yapılmadı. [Güncel seçim bağlamı](teslim-karari.md).

## Yapılan değişiklikler

- İlk 50 epoch'luk checkpointten 12 tur ince ayar; geliştirme COCO AP'sine göre 4. tur checkpoint'i seçildi. Eğitim 8. tur kaydından bir kez devam ettirildi. Üç sınıfın genel COCO AP'si başlangıca göre yükselmedi; seçilen yeni modelin geliştirme kasis AP50'si yükseldi. Ayrıntılar `model/yolox/training-record.json` içinde.
- Eğitim/doğrulama/test arasında kaynak adı ve dosya içeriğine göre muhafazakâr ayırma; yalnız eğitim kasis görüntülerine geniş en-boy oranı artırması.
- Geniş karelerde letterbox ve kareye ölçekleme görünümlerini özgün koordinatlarda birleştirme; sınıf bazında NMS. Kare görüntüler tek çağrı kullanır. Canlı arayüz ve değerlendirme ortak çıkarım kodunu kullanır.
- ONNX/TIDL güven ve NMS eşikleri 0,01/0,65 olarak eşlendi; AM67A INT8 yeniden derlendi. Yalnız eğitimden 40 görüntü / 62 görünüm, 10 kalibrasyon turu kullanıldı.
- Canlı pencere modunda farklı çözünürlüklere ölçekleme, sağ/alt kenarın kapsanması, kutuların kırpılması ve sınıf bazında birleştirme düzeltildi. Arayüzdeki TIDL süresi bütün çağrıları toplar.
- Sekiz regresyon testi geçti. Model dosyalarının SHA256 listesi hem PC'de hem kartta doğrulandı.

Geliştirme karşılaştırmasında aynı FP32 ONNX/güven/NMS koşulları kullanıldı. Normal 884 görüntüye ek olarak 224 kasis geliştirme görüntüsünün yatay genişletilmiş kopyasıyla geometrik dayanıklılık ölçüldü. Bunlar yeni gerçek yol görüntüleri değildir. Önceki checkpoint mevcut veri bilgisini taşıdığından geliştirme sonuçları bağımsız genelleme kanıtı sayılmaz. [Geliştirme önce](olcumler/kasis-v2-baseline-onnx-development.json), [sonra](olcumler/kasis-v2-candidate-onnx-development.json).

## Kartta ve PC'de kullanılan kopyalar

Yeni sürüm: `/home/gemstone/medimotion-juri-codex.0oYJXGi1/candidate-v2-offline`.

Başlangıç test kopyası ve kullanıcının `/home/gemstone/challenge-01` dizini korundu. Yeni sürüm ayrı klasörde test edildi. Bu arşivdeki sonuçlar yukarıdaki model/çıkarım commit'ine aittir; sonraki sürümlerle ilişkisi model ve kod özetleri üzerinden ayrıca belirtilmelidir.

PC'deki `checkout` bu dalı içerir. Ham veri arşivleri repoya eklenmedi. Eğitim/derleme betikleri `training/iyilestirme/` altında kullanılan yerel yollarla kaydedildi. Kaynaklar ve lisanslar ana README'de bulunur.
