# Önceki sürümün deneyleri

Bu sayfadaki görsel ve FP32 sonuçları iki ayrı ağ kullanan sürüme aittir. Birleşik modelin kart sonuçları [ölçüm dizinindedir](olcumler/README.md).

![Ham ve aydınlatılmış kareler](ornek.jpg)

Önceki iki modelli sürümden örnekler. Solda girdi, sağda kartta INT8 ile aydınlatılmış kare ve 0,40 eşiğindeki tespitler. Kareler test setinden, yalnız etiketlere bakılarak seçildi (iki sınıfı da içeren en karanlık iki yatay kare). Üstte sürücüye iki kutu çıktı, altta araç kaçırıldı. Fotoğraflar: Fabio Hossri ve aaronisnotcool, CC BY 2.0 ([atıflar](atif.csv)).

| 85 test karesi | Insan AP50 | Arac AP50 | mAP@0.5 |
|---|---|---|---|
| **Birleşik model, kart, TIDL INT8** | 0,7824 | 0,7864 | **0,7844** |
| İki ayrı ağ, kart, TIDL INT8 | 0,804 | 0,787 | 0,796 |
| İki ayrı ağ, dizüstü, FP32 | 0,825 | 0,787 | 0,806 |
| Önceki modelimiz, kart, TIDL INT8 | 0,450 | 0,507 | 0,479 |

Aşağıdaki FP32 analizleri ve boyuta göre ölçümler birleşim öncesindeki iki ayrı ağa aittir. Birleşik model dolgu piksellerine de kazanç uygular. FP32 sonucunun %95 güven aralığı 0,735–0,880'dir (1.000 bootstrap tekrarı). Set küçük olduğu için aralık geniştir. Aynı model 400 doğrulama karesinde 0,742 verdi. Test setinde yakından görünen kişiler az olduğundan sahadaki başarım farklı olabilir.

## Hazır modelle düşük ışık karşılaştırması

Aynı kareler, FP32, mAP@0.5. Işık doğrusal RGB'de azaltıldı, foton ve okuma gürültüsü eklendi. "Hazır model", TI'nin COCO ağırlıklarıdır. Araç sınıfları en yüksek skorla birleştirildi, eğitim yapılmadı.

| Kalan ışık | Hazır model, test | **Bizim sistem, test** | Hazır model, doğrulama | **Bizim sistem, doğrulama** |
|---|---|---|---|---|
| Tamamı (gerçek kare) | 0,799 | **0,806** | 0,706 | **0,742** |
| 1/4 | 0,680 | **0,772** | 0,660 | **0,727** |
| 1/16 | 0,543 | **0,714** | 0,535 | **0,680** |

Gerçek karelerde hazır model bize çok yakındır, testte aradaki fark yalnız 0,007'dir. Işık azaldıkça hazır modelin başarımı hızla düşer, bizim sistem daha yavaş kaybeder. 1/16 ışıkta mAP farkı testte 0,171, doğrulamada 0,145'tir. Eğitimde ışığı azaltılmış kareler kullanılması bunun olası nedenidir, bunu ayrı bir deneyle sınamadık.

## Aydınlatma ağının etkisi

Birleşim öncesindeki aynı algılayıcıyla ham ve aydınlatılmış görüntü karşılaştırıldı (FP32, mAP@0.5).

| Kalan ışık | Doğrulama, ham | Doğrulama, aydınlatılmış | Test, ham | Test, aydınlatılmış |
|---|---|---|---|---|
| Tamamı | 0,741 | 0,742 | 0,800 | 0,806 |
| 1/4 | 0,720 | 0,727 | 0,765 | 0,772 |
| 1/16 | 0,670 | 0,680 | 0,736 | 0,714 |

Aydınlatmanın tespite **anlamlı bir katkısı gösterilemedi**. Doğrulamada en karanlık koşulda 0,010 önde (farkın %95 aralığı −0,000 ile 0,021), testte aynı koşulda 0,022 geride (−0,053 ile 0,008). Tüm karşılaştırmalarda farkın güven aralığı sıfırı içerir. Önceki sürümde aydınlatma tespiti belirgin biçimde bozuyordu, iki ağı birlikte eğitince bu büyük kayıp ortadan kalktı. Ağın asıl işi operatörün karanlık sahneyi görebilmesidir.

## Bilinen sınırlar

- Uzak ve küçük kişiler sık kaçırılır. Doğrulama karelerinde 0,40 eşiğinde, 640 piksellik karede boyu 32 pikselden kısa kişilerin %12'si, 96–256 piksel arasındakilerin %86'sı bulundu.
- Aynı eşikte doğrulamada insan tahminlerinin %71'i, araç tahminlerinin %72'si etiketli bir hedefle örtüştü. Yanlış alarm beklenmelidir.
- Test kareleri fotoğraftır, arama kurtarma görüntüsü değildir. Yüzü seçilebilen yakın kişiler gizlilik nedeniyle test setinde azdır.
- Işığın azaltıldığı ölçümler yapaydır. Gerçek kamera gürültüsü farklı olabilir.
- Ölçümler v2026.3 imajında alındı.
