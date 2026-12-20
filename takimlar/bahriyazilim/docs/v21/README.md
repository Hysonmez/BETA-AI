# STABIL V2.1 · Teknenin hareketinden öğrenmek

[Karar paneli](../../STABIL-V21.html) · [Toplu sonuçlar](comparison.csv) · [İstek kayıtları](replay/adaptive/requests.csv) · [Deney planı](plan.md) · [Kaynak dosya özetleri](locked.sha256)

**Tekneye uyumun net katkısı 2 ek doğru öneri ve 2 daha az hatalı öneri.** Karşılaştırmada iki yöntem de aynı adayları arayabiliyor. V2.0’a göre daha büyük farkı hafif harekette açılan ek arama sağladı. Sert hareketin baskın olduğu 173 istekteki sonuç değişmedi. V2.1 bir yerel araştırma sürümüdür. Yeni ölçümleri [ek raporda](../final21/README.md) izleyebilirsiniz.

## Hangi istekte ne değişti?

Her hücre **doğru / hatalı erken öneri** sayısını verir. Fırsat, dokuz adaydan en az birinin süre ve hareket koşullarını karşıladığı istektir. Sistem öneri vermeyebilir. Sonradan seçilen pasif kayıtlar bu sayılara girmez.

| Kayıt | İstek | Fırsat | V2.0 | V2.1 sabit | V2.1 öğrenen | V2.1 temkinli öğrenen |
|---|---:|---:|---:|---:|---:|---:|
| H2OmniX 01–05 | 173 | 19 | 5 / 1 | 5 / 1 | 5 / 1 | 5 / 1 |
| H2OmniX 12–13 | 182 | 146 | 85 / 0 | 98 / 0 | 102 / 0 | 85 / 0 |
| CANOE | 1.032 | 930 | 533 / 7 | 628 / 15 | 626 / 13 | 550 / 7 |
| DIMDA | 1.268 | 674 | 132 / 2 | 140 / 3 | 140 / 3 | 132 / 2 |
| **Toplam** | **2.655** | **1.769** | **755 / 10** | **871 / 19** | **873 / 17** | **772 / 10** |

- **Öğrenme açık ve kapalı.** H2OmniX 12–13’te dört ek doğru öneri geldi. CANOE’da dört yeni doğru öneri geldi, altı doğru öneri kaybedildi, iki hata önlendi. Diğer iki grupta doğru, hatalı ve çekimser sonuçları değişmedi.
- **Öneri sayısı ve hata bedeli.** V2.0’a göre ana profil 118 doğru ve 7 hatalı öneri daha verdi. Temkinli profilde 17 ek doğru öneriyle toplam hata sayısı 10’da kaldı. [Temkinli sabit profil](replay/cautious_fixed/metrics.json) de 772 / 10 verdi. Bu artışı çevrimiçi öğrenmeye bağlayamayız. Hatalı öneri maliyetliyse kartta ilk olarak temkinli profili sınayacağız.
- **Ölçümün anlamı.** Hareket ölçütü hedefteki on jiroskop örneğinin vektör büyüklüklerinin kareli ortalama kareköküdür. Sınır 1,50 °/s, zaman sınırı ilk hedefe göre 900 ms. Algılayıcının bilimsel ölçüm kalitesine veya deniz aracının güvenliğine dair doğrudan bir sonuç çıkarılamaz.

## Öğrenme nasıl işliyor?

1. [Karar kodu](../../src/upgrade21.py) son iki saniyede 100 Hz hızla gelen altı ekseni kullanır. Onar örneklik yirmi bloğun açısal hızları için ortancayı alır. 3 °/s ve üzerini sert hareket olarak izler. Bu ayrım yalnızca hareket ölçüsüne dayanır. Tekne kimliğini veya deniz durumunu tanımaz.
2. [Bellek](../../src/adapt21.py) son 48 tamamlanmış isteği kapsar. İstek boyunca kalibrasyon sabittir. Hedefleri gözlendikten sonra seçilmeyen adayların da tahmin hatası hesaplanır. Her istek bir hareket grubuna en çok bir kez katkı verir. Bir sonraki istekte yeni bilgi kullanılabilir.
3. Bir grupta altı geçmiş istekten sonra teknenin alışılmış hareket düzeyini ve hata payını kullanır. En az 12 geçmiş istekten sonra açısal hız ve olasılık düzeltmelerini ayrı ayrı değerlendirir. Her düzeltme yalnız daha önce verdiği deneme tahminleri hata ölçütünü yeterince iyileştirdiyse uygulanır. İki ardışık güvenli görünen tahmin yanlış çıkarsa öneri koşullarını sıkılaştırır. Sinir ağı ağırlıkları ve fiziksel sınır sabit kalır.
4. Önceki zamanlayıcının erken onayını korur. Hafif harekette önceki zamanlayıcı çekimser kaldıktan sonra ek fırsat arar. Son iki blok ve belirsizlik üst sınırı da denetlenir. Temkinli profil ek fırsat için en az 0,97 birleşik puan ve üç ayrı modelden en az 0,90 ister. Tek istekte en çok bir erken onay verilir.
5. Veri kesintisi veya geçersiz sıra belleği temizler. Uygulama tekne ya da seyir değişiminde `change_vessel()` çağırmalıdır. Bellek diske yazılmaz. Üç eksenli girişte eski kararlar korunur.

`src.upgrade21.Delivery()` ana deney profilidir. `Delivery(adapt=False)` aynı ek aramayı ve ilk altı istek beklemesini kullanır. `Delivery(cautious=True)` temkinli profildir. `calibration()` her grubun destek sayısını ve düzeltmelerini gösterir. Canlı akışta `push_imu` ve tek kullanımlık `take` için [zamanlama örneğine](../../training/clock21.py) bakın.

## Kazanç nerede sınırlı?

En yüksek puanlı tek adaydan öğrenen ilk deneme, dört grupta da hız hatasını artırdı. Son yöntemde adayları istek bazında topladık. [Aynı adaylardaki karşılaştırmada](replay/adaptive/metrics.json) en az altı geçmiş istek bulunan 9.157 tahminde ortalama mutlak hata 0,33063’ten 0,32573 °/s’ye, olasılığın karesel hatası (Brier) 0,11306’dan 0,11179’a indi. Grup ortalamaları `warmed.n` ile ağırlıklandırıldı. Bir isteğin adayları birbiriyle ilişkili. Dört kayıt grubu geliştirme sırasında görüldü. Bu sayılar bağımsız doğrulama veya istatistiksel üstünlük kanıtı sağlamıyor.

**173 istek.** Yalnız 19 istekte uygun hedef vardı. 154 istekte erken öneri vermek kaçınılmaz olarak hatalı olacaktı. Hiçbir isteğin başlangıcında hafif hareket için altı geçmiş örnek birikmedi. Sert hareket için bu koşul 116 istekte sağlandı. Öğrenen profil 14 fırsatı kaçırdı. [Aynı kayıtları 500 farklı başlangıçla kaydırınca](shifts/summary.json) 84.005 örtüşen istekte doğru sayısı 1.884’ten 1.847’ye, hatalı sayısı 764’ten 757’ye indi. Benzersiz hatalı hedef sayısı her iki sürümde de 158. Sert hareket için ilerleme gösteremedik.

**DIMDA.** 1.268 istek, içinde en az bir tam istek bulunan 247 kesintisiz bölüme ayrıldı. Bellek her bölüm başında sıfırlandı. Hafif hareket için 195, sert hareket için 51 isteğin başında en az altı geçmiş örnek vardı.

**Yeni tekne.** Kurallar sabitlendikten sonra [SENSE](../../data/sense21/KAYNAK.md) için 707 örneklik kısa bir kesit işlendi. [Tek tam istekte](sense/requests.csv) uygun aday yoktu ve erken öneri verilmedi. Öğrenme başlayamadığı için bu kayıt yukarıdaki toplama girmedi. Yeni ve uzun bir seyir hâlâ gerekli.

## Yeniden çalıştırma

Takım klasöründe NumPy ve ONNX Runtime bulunan Python ortamını kullanın. Her kayıt komutu için yeni bir çıktı dizini seçin. İlk denetim kaynakları ve kayıtları kontrol eder. İkinci komut dört profili yeniden çalıştırır. Üçüncü komut [üç eksenli ana testi](local/sonuc.json) ölçer. 3.286 istekte 2.231 doğru ve 18 hatalı öneriyle %14,65 hareket azalması alındı. Bu girişte altı eksenli ağ hiç çağrılmadı.

```sh
python3 -B -m training.check21
python3 -B -m training.check21 --full
bash degerlendir-v21.sh
python3 -B -m training.replay21 run/comparison21 --groups prior seen holdout new
python3 -B -m training.phases21 run/shifts21 --jobs 4
python3 -B -m training.clock21 run/budget21 --dimda
python3 -B -m training.clock21 run/cautious21 --dimda --repeats 3 --cautious
```

[Yerel zamanlama deneyi](clock/summary.json) kayıt zamanlarını koruyarak işlemci yoğunluğundan gelen beklemeyi hesaba kattı. Mac işlemcisinde 1.441 istek kapandı. 149 erken önerinin hepsi süre denetiminden geçti. Seçim yapılan bloklarda işlem süresinin 95. yüzdeliği 0,615 ms, en yüksek değer 0,994 ms oldu. Bu ölçüme fiziksel sensör erişimi veya sakin anı bekleme süresi dahil değildir.

O1 üzerinde önce kayıtları aynı komutlarla sınayın. Kartın IMU’su uygun ve erişim ayrılmışsa aşağıdaki komut temkinli profille iki dakika fiziksel veri toplar. SPI için python-periphery gerekir. Kimlik veya zaman denetimi başarısız olursa canlı sonuç raporlamayın. Sabit duran kart erişimi ve işlem süresini sınar. Tekne hareketini doğrulamak için gerçek seyir kayıtları gerekir.

```sh
python3 -B -m training.sensor_final21 run/live21 --seconds 120
```
