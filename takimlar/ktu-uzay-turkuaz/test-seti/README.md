# test-seti/

Jüri Heyeti'nin modeli test etmesi için gereken test verisi (şartname md. 5). Görev türü: az örnekli görsel anomali tespiti. Biçim, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sayfasındaki "Diğer" sınıfına girer.

## İçerik

5 ürün × (20 referans + 35 sağlam sorgu + 35 kusurlu sorgu) = **450 görüntü**.

| Klasör | MVTec AD kategorisi | Kusur türleri |
|---|---|---|
| `ornekler/vida/` | `screw` | manipulated_front, scratch_head, scratch_neck, thread_side, thread_top |
| `ornekler/somun/` | `metal_nut` | bent, color, flip, scratch |
| `ornekler/ilac/` | `pill` | color, combined, contamination, crack, faulty_imprint, pill_type, scratch |
| `ornekler/transistor/` | `transistor` | bent_lead, cut_lead, damaged_case, misplaced |
| `ornekler/sise/` | `bottle` | broken_large, broken_small, contamination |

- `etiketler.csv`: `dosya_adi,urun,bolum,etiket`. `bolum` = `referans` (hafızaya verilen sağlam örnekler) ya da `sorgu` (puanlanan görüntüler). `etiket` = 0 sağlam, 1 kusurlu.
- `kaynak.csv`: her dosyanın MVTec AD'deki asıl dosyası ve kusur türü. Kusur türü dosya adında değil, bu dosyada.

## Nasıl seçildi

Seçim kuralı sabittir ve tekrarlanabilir (betik: `training/build_testset.py`):

- **Referans:** kategorinin `train/good` dosyalarından ada göre ilk 20.
- **Sağlam sorgu:** kategorinin tüm `test/good` dosyaları (35'ten fazlaysa ilk 35). Yetmezse eksik kısım, referanslarda kullanılmamış `train/good` dosyalarından ada göre tamamlandı (`metal_nut` 13, `pill` 9, `bottle` 15 dosya).
- **Kusurlu sorgu:** `test/` altındaki kusur türleri arasında sırayla dönülerek 35 görüntü. Her kusur türü temsil edilir.
- Görüntüler 640×640 piksele küçültülüp JPEG (kalite 95) olarak kaydedildi. Model girişi 320×320 olduğu için bu sonucu etkilemez.

## Eğitimden ayrılık

Gönderilen model hiç eğitilmemiştir: ImageNet ağırlıklı WideResNet50-2 + sabit rastgele izdüşüm. INT8 kalibrasyon görüntüleri yalnızca VisA veri setinden seçilmiştir. MVTec AD hiçbir aşamada (eğitim, kalibrasyon, model seçimi) kullanılmamıştır. Model seçimi VisA'nın ayrılmış kategorilerinde yapılmıştır.

## Kaynak ve lisans

Görüntüler **MVTec AD** veri setinden alınmıştır: <https://www.mvtec.com/company/research/datasets/mvtec-ad>. İndirme, aynı verinin HuggingFace kopyası `foersben/mvtec-ad` üzerinden yapılmıştır.

- Lisans: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). Bu klasördeki görüntüler bu lisansla paylaşılır ve ticari amaçla kullanılamaz. Reponun kendi lisansı bu klasördeki görüntüleri kapsamaz.
- Değişiklik: seçim, 640×640'a küçültme, JPEG'e çevirme, yeniden adlandırma.
- Telif: Copyright 2019 MVTec Software GmbH.
- Kaynak gösterimi (veri setinin `readme.txt` dosyasındaki istenen atıf): Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger, "A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

Test verisi kişisel veri ya da kişiyi tanımlayabilecek bilgi içermez (şartname md. 8).
