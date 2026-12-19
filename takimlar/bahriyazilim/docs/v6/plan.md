# Ölçüm planı · da234c8 ile karşılaştırma

- Yalpalama. Tek yatay çizgiye karşı 10 şeritte yerel seviye hatası (cm). Sabit ve hareketli eğik yüzeylerde aynı yapay görüntüler, eksik tahminde yatay temel, okuma kaybı ayrıca. Eğim görüntü düzlemindedir.
- Öngörü. Aynı 10 saniyelik geçmişten hesaplanan mevcut sabit hız tahmini ile zaman serisi modelinin gerçekleşen geçişlere göre mutlak süre hatası. Durmalarda yanlış yakın geçiş sayısı ayrıca. Hiçbir model eksik çıktılarla avantaj sağlamayacak.
- Kamera. Donma tespit gecikmesi, bozulmalarda yakalanan olay ve sağlıklı sahnede yanlış kesinti sayısı. Önceki sabit görüntü süresi 3 sn.
- Açıklama. Aynı kayıt üzerinde, 10 şeridin sonucunu ve ret nedenini açıkça sunan ölçümlerin sayısı.
- Panel ve pompa. Aynı giriş dizisinde pompa geçişleri, kayıt ve alarm ayrımı, kayıp veride davranış. Yeni işlevlerde önceki değer sıfırsa yüzde değişim tanımsızdır.
- O1. Aynı 849 ölçümde 3 tur CPU ve TIDL8, ilk 10 ısınma karesi sürelerden hariç. Çıkarım ve tüm akış gecikmesi ayrı. Ölçümler O1-11 ve önceden kaydedilmiş görüntülere ait.
