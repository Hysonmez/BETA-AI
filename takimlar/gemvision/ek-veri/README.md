# ek-veri/

Test setinde (`test-seti/`) yer almayan **etiketsiz** ek örnekler ve modelin bu örneklerde seçtiği iniş noktaları. Etiket (maske) bulunmadığından bu klasörde mIoU hesaplanmaz; `olcum/calistir.py` ve `degerlendir.sh` bu klasörü kullanmaz.

- `goruntuler/`: 100 kare (`ek_001.jpg` ... `ek_100.jpg`). 62'si `test-seti/` ile aynı kaynaktan gelen fotoğraflar (takım üyeleri ve arkadaşlarının Aralık 2026'da bina pencere ve balkonlarından çektiği), 38'i ise bir takım arkadaşının izniyle kullanılan 7 drone videosundan alınan karelerdir. Bu videolar test setindeki 4 drone karesinin de kaynağıdır; bu nedenle ek örnekler test setinden tamamen bağımsız değildir. Gizlilik amacıyla uzun kenar en fazla 1280 piksele küçültülmüş ve kamera bilgileri (EXIF) silinmiştir; dükkân ya da apartman tabelası okunabilen 5 fotoğraf sete alınmamıştır. Yapay zekâ ile iyileştirilmiş görüntü yoktur. Bu örneklerin hiçbiri eğitimde kullanılmamıştır.
- `inis_sonuclari.csv`: her kare için modelin iniş noktası (`x`, `y`, `yaricap`, bu klasördeki görüntü boyutunda piksel) ve gözle kontrol sonucu (`gozle_karar`).
- `inis_kontrol/`: kırmızı daire = modelin seçtiği iniş noktası; kare numarasının yanında gözle kontrol sonucu.

## Gözle kontrol yöntemi

Etiket bulunmadığından her karede seçilen daire görüntü üzerinde gözle incelenmiştir:

- `dogru`: dairenin tamamı düz zemin ya da çim üzerinde, engel yok.
- `yanlis`: daire pervaz, duvar, çatı, balkon gibi inilemeyecek bir yüzeyde ya da uzak/puslu bir alanda.
- `belirsiz`: görüntüden karar verilemedi (çoğunlukla gece ve çok karanlık).
- `nokta_yok`: model güvenli nokta bulamadı.

Bu inceleme **nitel bir değerlendirmedir, nicel bir ölçüm değildir**; piksel düzeyinde etiketli `test-seti/` sonucunun (iniş dairesi tamamen güvenli: 27 karenin 20'si) yerine geçmez, onu tamamlar.

## Sonuç

| | Fotoğraf (62) | Drone video karesi (38) |
|---|---|---|
| Nokta bulundu | 57 | 38 |
| Daire gözle doğru yerde | 37 (bulunanların %65'i) | 38 (%100) |
| Daire yanlış yerde | 16 (%28) | 0 |
| Belirsiz | 4 | 0 |
| Nokta bulunamadı | 5 | 0 |

Hatalı seçimlerin büyük çoğunluğu aynı türdendir: kameraya çok yakın pervaz, duvar ve çatı gibi düz gri yüzeyler zemin olarak sınıflandırılmaktadır. Bu durum, fotoğrafların drone yerine bina pencerelerinden çekilmesinden kaynaklanır; gerçek bir drone kadrajında bina pervazı bulunmaz. Drone video karelerinde seçilen dairelerin tamamı açık tarla ya da boş arazi üzerindedir. Ancak 38 video karesi yalnızca 7 videodan alındığı için birbirine oldukça benzerdir; bu nedenle %100 oranı 38 bağımsız gözlem olarak yorumlanmamalıdır.
