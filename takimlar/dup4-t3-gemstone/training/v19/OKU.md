# DUP4 • V19 YOLO11n

V19, V18 ağırlıklarından başlayan iki turluk ek eğitimdir. Giriş 320×320. İlk 15 katman sabit, AdamW başlangıç öğrenme oranı 0,000055. Son turun ağırlıkları v19.pt ve v19.onnx dosyalarındadır.

Depoda bu klasörün yalnız betikleri ve belgeleri durur. `veri/`, `ek/`, ağırlıklar ve CSV çıktıları yereldedir; video paylaşım izinleri doğrulanmadığı için yayımlanmaz. Jüri ağırlığı `model/v19_best.onnx`, test görüntüleri `test-seti/` içindedir.

## Hızlı kontrol

Python 3.12 ortamında V19 klasörü içinden çalışır. Windows'ta etiket yolu `images`/`labels` eşlemesi `kutu.py` içindedir; ölçüm anahtarları POSIX yol kullanır.

    python -m pip install -r requirements.txt
    python yolo.py veri/images/test/s59_v8_kare_0055.jpg
    python aday.py veri/images/test/s59_v8_kare_0055.jpg

yolo.py tek V19 ağını kullanır. aday.py önceki V11 modelini ve V19'u geometri kontrolleriyle birlikte çalıştırır. accepted nesne tahminlerini, review ek inceleme gerektiren adayları gösterir. Tek bir görüntü montaj sırasını veya segmanın yuvasına oturduğunu kanıtlamaz.

## Veri ve değişiklikler

2.026 farklı eğitim görüntüsü, 172 doğrulama ve 301 test görüntüsü. Altı ek kontrol resmi ek/images altında. Dosya özetleri kontrol edildi. Sonuçları daha önce incelenen kontrol ve test kareleri yeni çekimlerdeki başarıyı tek başına göstermez.

Segman ve kapak karışıklığı için tur başına 160 yakın plan eklendi. Eğitim havuzundaki 20 segman, 20 kapak ve dört çok parçalı görselden etiketli bölge örnekleri üretildi. Etiket koordinatları yeni görüntü sınırlarına dönüştürüldü. Kaynak görseller korunur. Yeni kırpımlar ayrı özgün çekim sayılmaz. Tur başına tekrarlar dahil 2.718 eğitim girdisi vardır. ornekler.csv kaynak eşlemesini, tur.csv model girdilerini, kapsam.csv her kaynağın kullanımını gösterir. Kırpımlar eğitim esnasında yakin.py tarafından tekrar üretilir.


## Rulman çalışması

Gözden geçirilen son_036.png eğitim etiketinde rulman kutusu aşağı kaymıştı. Dikey merkez 0,6190'dan 0,5310'a ve yükseklik 0,1619'dan 0,1571'e düzeltildi. V18 ve V19 eğitim örnekleri aynı düzeltilmiş etiketle tekrar puanlanır. Önceki V18 raporuyla bu satırda fark olabilir. Kontrol ve test etiketleri değişmedi.

Önceki 160 yakın plan örneğinin yanında beş eğitim görüntüsündeki rulmanlardan 16'şar ek örnek kullanıldı. rulman.py etiketli nesneyi değişen boyut ve en-boy oranlarında, aynı kaynaktan türetilen sade bir zemin üzerinde farklı konumlara yerleştirir. Bu 80 sentetik örnek yeni kamera çekimi değildir. ornekler.csv dosyasında 240 artırılmış girdi vardır.

## Tek ağırlıkla ek açı kontrolü

    python tek_ag.py veri/images/test/s59_v8_kare_0055.jpg
    python tek_ag_test.py 18 19
    python cakisma.py

tek_ag.py yalnızca v19.onnx yükler ve gerektiğinde farklı açılarda birden fazla çıkarım yapar. Bu seçenek ek işlem süresi gerektirir. ekaci18.csv ve ekaci19.csv bu yöntemi karşılaştırır. Tek geçiş ölçümleri tek.py dosyasından gelir. Çakışma filtresi yalnız iki kutulu yakın planda, segman ve kapak IoU en az 0,80, kesişim alanı toplam karenin en az %35’i ve güven farkı en az 0,25 ise daha düşük puanı ayırır. Bu filtre eğitim sonrası çalışır.

Hata analizi için kullanılan 0013 ve 0055 dahil geliştirme kareleri yeni veri değildir. Sabit test sonuçları gerçek montaj başarısı ya da kural motorunun F1 puanı anlamına gelmez.

## Tekrarlanabilirlik

    python kontrol.py
    python kapsam.py
    python -m unittest test_geometri test_tekrar
    python tek.py 18 19
    python el_test.py 18 19
    python tara.py 18 19
    python sinif.py
    python hassasiyet.py
    python olc.py

Yeniden eğitim için temiz kopyada torch 2.7.1+cpu, torchvision 0.22.1+cpu, ultralytics 8.3.200 ve onnx 1.18.0 ile python egit.py çalışır. Bu işlem v19.pt ve v19.onnx üzerine yazar. python kontrol19.py eğitim sırasında üretilen örnekleri kontrol eder. Ölçümler CPU üzerinde OpenCV DNN ile yapıldı. O1 kamera ve bellek ölçümü yok. Video paylaşım izinleri doğrulanmadı. Ultralytics ağırlıkları AGPL-3.0 kapsamındadır. LICENSE proje kodu içindir.

## Model seçimi

Tek ağ için önerilen v19_best.pt ve v19_best.onnx ilk turun çıktılarıdır. yolo.py varsayılan olarak bunlardan ONNX dosyasını kullanır. v19.pt ve v19.onnx ikinci turun son ağırlıklarıdır. aday.py ve tek_ag.py ikinci turu kullanır. Her iki turda da aynı iki rulman tek geçişte kaçtı. İlk turda kapak karışıklığı giderildi, ancak yesil.png üzerinde bir fazla mil kutusu görüldü. Sonuçlar turlar.csv içinde karşılaştırılabilir. siniflar.csv ve hatalar.csv içindeki 19 ikinci turdur.

İlk turu tekrar dışa aktarmak için eğitimden sonra python eniyi.py, python tek.py 19_best ve python tur_karsilastir.py çalıştırılır. Sonrasında python olc.py raporu yeniler. Görsel karşılaştırma V18, V19 ilk tur ve ikinci turun geometri destekli akışını gösterir.
