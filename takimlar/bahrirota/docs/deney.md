# Modeli ve sonuçları tekrar üretme

## Eğitim ve dışa aktarım

Eğitimde Python 3.12, PyTorch 2.13.0, NumPy 2.5.2 ve CPU kullanıldı. CNN girdileri için 371, ağırlıklar için 37 tohumu kullanıldı. [Eğitim kaydı](cnn-egitim.txt) 1.500 görüntü üzerinde 18 dönemi gösterir. Renkli ve bulanık suyu temsil eden basamaklar, menisküs çizgileri, eğim, kısmi örtme, parlak şerit, gölge ve çizgisiz görüntüler [eğitim üreticisinde](../training/cnn.py) tanımlıdır. Satır hedefi 1,45 satır genişlikli yumuşak bir tepedir. Şerit görünmüyorsa hedef sıfırdır.

Takım klasöründe eğitim ortamıyla `python3 training/cnn.py agirlik.npz` çalıştırılır. Sonra Python 3.11, NumPy 1.26.4, ONNX 1.17.0 ve ONNX Runtime 1.21.0 ortamında `python3 training/aktar.py agirlik.npz` sabit ONNX grafiğini üretir. Kontrol edilen 8 örnekte PyTorch ile en büyük mutlak fark 0,0000086 civarındaydı. Model dosyasını değiştirirseniz eski TIDL çıktıları geçersiz olur. Yeniden derleyin.

## Derleme ve öykünüm

AM67A için daha önce hazırlanan x86-64 Linux TI 11.0 araç ortamı kullanıldı. Python 3.10, TI ONNX Runtime 1.15.0, NumPy 1.26.4, SOC=am67a, TIDL_TOOLS_PATH ve LD_LIBRARY_PATH tanımlı olmalı. Yeni bir hedef dizini ve yazılabilir geçici alan kullanın. Komutları ayrı süreçler halinde çalıştırın.

```bash
python3 training/tidl.py yeni-derleme 8
python3 training/tidl.py yeni-derleme 8 --compare
```

40 yapay eğitim örneği kalibrasyona ayrıldı. C7x sürüm ayarı 11_00_00_00. Aynı süreçte derleme sonrası öykünüm ilk denemede takıldı. Ayrı süreçte öykünüm tamamlandı. GraphViz görselleştiricisi çalışmadı. Ağ ve giriş-çıkış dosyaları ile düğüm listesi üretildi. [Derleme özeti](derleme.txt) 9 düğüm ve 1 alt grafiği gösterir. ONNX modelini ve birlikte üretilen dört dosyayı (iki .bin ve iki .txt) birlikte kullanın. Paket bunları model/tidl8 altında içerir.

TI x86 öykünümünde `python3 training/tidl_sina.py` aynı 320 girdi için takip öncesi CPU ve int8 seviyelerini karşılaştırır. 310 görünür karede fark bir satırı (16/192 cm) geçmedi, 10 kapalı karede iki yöntem de ölçüm vermedi. Bu ham çizgi karşılaştırmasını filtrelenmiş seviye hatasıyla karıştırmayın.

## Testler

```bash
python3 -B -m unittest discover -s tests
python3 -B training/dayaniklilik.py
python3 -B training/kiyas.py karsilastirma
```

İlk iki komutun çalışması için eğitim paketleri gerekmez. Klasik kenar, lojistik regresyon ve CNN aynı takip algoritmasını kullanır. V2 arşivindeki [sinyal testleri](stres.json) hareketli gölge, şeffaf menisküs, dalga ve örnek kaybını içerir. Yavaş eğilim deneyi doğrudan seviye dizisini besler. Kamera bu kadar küçük değişimi gerçekten ayırabiliyor mu, henüz bilinmiyor. Gürültülü 0,2 cm/sn dolumda durum geçişleri sürüyor. Eşik çevresinde alarmı temizlemek için 0,25 cm altına inme ve 1,5 saniye bekleme uygulanır. V4 [olay puanlaması](v4.md) son uygun uyarıyı tek bir geçişle eşler. 15 saniye içinde sonuçlanmayan son kısa pencere açık sayılır. Yeterli geçmiş yoksa geri sayım hatası raporlanmaz.

## Açık kalanlar

Ağ yapay görüntülerle eğitildi. [Gerçek kayıtlarda geliştirme ölçümleri](o1-03/README.md) elde edildi. Bağımsız saha doğrulaması bekliyor. Canlı panelde iki nokta kullanılır. Video modunda etiket JSON dosyası ile dört köşe kullanılabilir. Kamera yer değiştirme, bulanıklık ve her tür yansıma otomatik olarak güvenilir biçimde tanınmıyor. Genel Kalman filtresi ve otomatik pompa kontrolü uygulanmadı. Cam veya suya özgü ipucu bulunmadığında bir tek görüntüden gölgeyi kesin ayırmak mümkün olmayabilir.
