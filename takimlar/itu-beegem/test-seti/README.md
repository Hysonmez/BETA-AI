# test-seti/

Biçim, Test Seti Biçimleri sayfasındaki sınıflandırma biçimiyle aynıdır: videolar `goruntuler/<sınıf>/<video>.mp4`
yolundadır, sınıf sırası `siniflar.txt` dosyasındadır. 19 kelime ve `isaret_yok` sınıfından toplam 380 video.

Videolar takımdan dört kişinin kendi kayıtlarıdır (sessiz, uzun kenar 512 piksel). Dosya adındaki `kisi1`–`kisi4`
kişiyi gösterir. Kayıtlardaki dört kişinin de yazılı açık rızası vardır ve hepsi 18 yaşından büyüktür. **Buradaki hiçbir klip model eğitiminde kullanılmadı.**

| Kişi | Klip | Eğitimle ilişkisi |
|---|---|---|
| kisi1 | 46 | Aynı çekimden başka klipleri eğitimde kullanıldı ve `--yok-kayma` değeri seçilirken bu 46 klibe de bakıldı; sonuçları iyimser olabilir |
| kisi2 | 105 | Kayıtları eğitimde hiç kullanılmadı |
| kisi3 | 93 | Kayıtları eğitimde hiç kullanılmadı |
| kisi4 | 136 | Kayıtları eğitimde hiç kullanılmadı |

`kisi2` ve `kisi3` için `nasil` ile `tesekkur` klipleri test setine alınmadı: ikisi de bu iki işareti eğitim
verisindekinden (AUTSL) farklı biçimde yapıyor ve model bu biçimi tanımıyor.
