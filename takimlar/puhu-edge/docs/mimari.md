# Kartta çalışma akışı

## Dosya düzeni

| Konum | Sorumluluk |
|---|---|
| [kurulum.sh](../kurulum.sh) | Arşivi geçici dizine açar. Deneme çıkarımı başarılı olursa modeli kurar. |
| [degerlendir.sh](../degerlendir.sh) | Yarışmanın ölçüm aracından gelen dizinleri Python uygulamasına aktarır. |
| [model](../model) | Tek ONNX modeli ve ona ait TIDL arşivi |
| [src](../src) | Kartta ön işleme, çıkarım, değerlendirme ve kamera yayını |
| [training](../training/README.md) | Veri hazırlama, ince ayar ve dışa aktarma |
| [training/tidl](../training/tidl/README.md) | Birleştirme, kalibrasyon ve derleme |
| [test-seti](../test-seti) | Görüntü, YOLO etiketi ve sınıf sırası |
| [tests](../tests) | Kart uygulamasının CPU üzerinde çalıştırılabilen testleri |
| [olcumler](olcumler/README.md) | Test sonuçları ve canlı sayaç kayıtları |

## Bir karenin izlediği yol

1. [kamera.py](../src/kamera.py) UVC kameradan bir BGR kare okur. [ortak.py](../src/ortak.py) en uzun kenarı 640 piksele ölçekler. Görüntü sol üst köşede kalır. Sağ ve alt boşluklar 114 ile doldurulur. Kanallar RGB sırasına çevrilir.
2. GainNet, iki ortalama havuzlama adımından sonra her renk kanalı için kazanç hesaplar. Model haritayı büyütür, görüntüyle çarpar ve sonucu 0 ile 1 arasına sınırlar. Dolgu alanına da kazanç uygulanır.
3. YOLOX-S-Lite üç ölçekte tahmin üretir. C7x oturumu üç tahmin tensörünü ve gösterim için küçük kazanç haritasını döndürür.
4. CPU nesne ve sınıf olasılıklarını çarpar. Kutuları dolgusuz görüntüye taşır. Aynı sınıftaki örtüşen kutuları NMS ile eler. NMS IoU eşiği 0,55’tir.
5. [demo_live.py](../src/demo_live.py) ham kareyi ve kazanç haritasıyla aydınlatılan kareyi yan yana gösterir. Yalnız sağ görüntüye kutu çizilir. Sol tarafta ikinci bir tespit modeli çalışmaz.

## Paralel çalışma ve gecikme

[boru.py](../src/boru.py) iki C7x oturumuna farklı kareler dağıtır. Canlı akışta bir kuyruk dolarsa bekleyen eski kare yenisiyle değiştirilebilir. Bu yüzden kayıtlı denemede sıfır kayıp görülmesi her koşul için garanti vermez. Dosya değerlendirmesinde tüm kareler işlenir ve sıra korunur.

[degerlendir.py](../src/degerlendir.py) üç ısınma çıkarımından sonra süreleri ölçer. Ardışık FPS, tek kare ortalama süresinin tersidir. Paralel FPS için test dizini dosya okuma dahil ikinci kez işlenir. JPEG sıkıştırma ve tarayıcı gecikmesi bu ölçümlere girmez.

## Canlı gösterim

Kartta [README’deki](../README.md) yayını başlatın. İzleme bilgisayarından aşağıdaki komutta kullanıcı ve adresi değiştirin.

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 kullanici@kart-adresi
```

Tarayıcıda `http://127.0.0.1:8080/` adresini açın. Yayın kartın yerel arabiriminde kalır. Uygulama kartta video kaydetmez.

| Parametre | Değer | Kullanım |
|---|---:|---|
| Değerlendirme puan eşiği | 0,001 | AP eğrisi için düşük puanlı adayları tutar |
| Varsayılan canlı eşik | 0,40 | Kayıtlı hız denemesi |
| Çekimdeki canlı eşik | 0,65 | Masadaki yanlış kutuları azaltır, kısmen görünen kişileri kaçırabilir |

Çekimde ters monte edilen kameranın karesi, ayrı demo kopyasında modelden önce 180° çevrildi. Depodaki uygulama kameranın düz takılmasını bekler. Model dosyaları ve değerlendirme yolu aynıdır.

## Sorun giderme

- **Görüntü gelmiyor.** USB kameranın UVC desteğini ve başka bir işlemin kamerayı kullanıp kullanmadığını kontrol edin. Denediğimiz v2026.3 imajında `kernel-module-uvcvideo` ayrıca kuruldu.
- **TIDL oturumu başlamıyor.** Edge AI ortamının yüklendiğini ve karttaki ONNX Runtime sürümünün TIDL sağladığını doğrulayın. Kartta PyPI sürümünü kurmayın. İkinci C7x çekirdeğiyle iletişim kurulamadığında `sudo /opt/vision_apps/vx_app_arm_remote_log.out` çıktısını inceleyin. Denemelerimizde yeniden başlatma sorunu giderdi. Temel nedeni doğrulayamadık.
