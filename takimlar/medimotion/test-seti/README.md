# Teslim değerlendirme seti: 493 görüntü

Bu klasör resmî `olcum/calistir.py --takim medimotion` yürütücüsünün kullandığı test verisidir.

| Kaynak / etiket | Pozitif görüntü | Kutu |
|---|---:|---:|
| RDD2022 D40 / çukur | 361 | 655 |
| Speed Bump v3 / kasis | 52 | 57 |
| COCO val2017 / araç | 80 | 318 |
| Toplam | 493 | 1.030 |

Görseller `images/`, kutular `annotations.json` içindedir. Yerel değerlendirici COCO biçimini okur; sınıf kimlikleri 0 çukur, 1 kasis, 2 araçtır. Ana metrik yalnız çukur ve kasis AP50 ortalamasıdır. Mevcut resmî takım betiği araç AP50 üretmez; araç etiketleri korunmuştur. Kaynaklar kendi hedef sınıflarına göre etiketlendiğinden diğer sınıfların eksiksiz etiketlendiği varsayılmaz. Araç görselleri yol sınıfları bakımından doğrulanmış negatif örnekler değildir.

## Seçim ve denetim

666 görüntülük dondurulmuş havuz, daha önce kaydedilmiş 493 içerik SHA256 izin listesiyle süzüldü. Bu liste ilk eğitimle birebir içerik örtüşmelerini ve kasis kaynak adı çakışmalarını dışlar; model skoru veya tahmin başarısına göre yeni örnek seçilmedi. Görsellerin baytları, görüntü kimlikleri ve COCO etiket kayıtları değişmedi. 493 içerik birbirinden farklıdır; tüm görüntüler çözümlenmiş, boyutları ve kutu sınırları denetlenmiştir. Yeni ince ayarın kaynak manifestiyle birebir içerik kesişimi bulunmadı.

Bu set daha önce nihai sürüm seçiminde kullanılmıştır; **yeni bağımsız/kör test veya saha doğruluğu kanıtı değildir**. Yakın kopyalar, sahne korelasyonu ve ön eğitim etkileri tamamen dışlanmadı. Tüm kutuların elle yeniden etiketlenmesi ve bütün görüntülerin kişisel veri denetimi yapılmadı. Yeni kart FPS/AP ölçümü bu hazırlık sırasında yapılmadı.

- [Denetim raporu](../docs/teslim-kanitlari/test493-hazirlama-denetimi.json)
- [Önceki veri köken kaydı](../docs/teslim-kanitlari/veri-koken-denetimi.json)
- [Dosya bazlı kaynak, lisans ve SHA256](kaynaklar.json)
- [İçerik doğrulama listesi](sha256.txt)
- [Tekrar hazırlama betiği](../training/teslim_testi_hazirla.py)

Doğrulama, bu klasörde: `sha256sum -c sha256.txt`.

## Kaynaklar ve lisanslar

- **RDD2022:** Arya ve diğerleri, [RDD2022 veri kaynağı](https://doi.org/10.6084/m9.figshare.21431547.v1), CC BY 4.0. Yalnız D40 etiketleri çukur sınıfına dönüştürülmüştür; bu pakette yeniden görsel dönüşümü yapılmamıştır.
- **Speed Bump v3:** Road Safety / Roboflow kullanıcısı, [v3 kaynağı](https://universe.roboflow.com/road-safety/speed-bump-tonyt/dataset/3), CC BY 4.0. Dışa aktarma kaydı 640×640 germe ve yatay çevirme varyantları içerir. Kaynak lisans/ön işleme bildirimi [burada](speed-bump-kaynak.txt) korunur.
- **COCO val2017:** [COCO](https://cocodataset.org/#termsofuse). Görüntüler tek bir ortak lisansa tabi değildir. Özgün görüntü kimliği, Flickr URL'si, kaynak URL'si ve lisans numarası/adresi `kaynaklar.json` içinde özgün COCO metadatasıyla korunur. 80 görselin 59'unda NonCommercial, 20'sinde NoDerivs koşulu vardır (kümeler örtüşür). Bunlar MIT veya CC BY 4.0 olarak yeniden lisanslanmamıştır. Tam üretici atıfları ve dosya bazlı yeniden dağıtım uygunluğu ayrıca tamamlanmalıdır; metadata kaydı tek başına hak temizliği değildir.

Bu yerel hazırlık, tüm görseller için yayın hakkının veya kişisel veri uygunluğunun kesinleştirildiği anlamına gelmez. Bu kontroller tamamlanmadan açık depoya yayın yapılmamalıdır.
