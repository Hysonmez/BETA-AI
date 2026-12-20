# MSG-NöroPL · Tek RGB kameradan metrik derinlik

[T3 Gemstone O1 üzerinde canlı demoyu izle](https://youtu.be/Dl8qOyMGkO8)

Bir USB kameranın her karesi için metre cinsinden uzaklık haritası üretir. Kullanıcı, iki görüntünün aynı noktasına tıklayarak o bölgenin tahmini uzaklığını okuyabilir.

## Problem ve kullanım senaryosu

İç mekânda çalışan bir robotun yakındaki engelleri ayırt edebilmesi için yalnızca renk bilgisi yeterli olmayabilir. NöroPL, ek bir derinlik sensörü kullanmadan sahnenin yaklaşık geometrisini çıkarır. Kart üzerindeki işlem görüntüyü bir sunucuya göndermeden çalışır. Tek kamera tahminleri ışığa ve görünüşe duyarlıdır. Bağımsız bir güvenlik sensörü olarak kullanılmamalıdır.

## Donanım düzeneği

T3 Gemstone O1 (AM67A), USB UVC kamera, YUY2 640 × 480, hedef giriş hızı 30 kare/sn. Karanlıkta otomatik pozlama kamera hızını düşürebilir. USB cihazı varsayılan olarak /dev/video2 üzerinden açılır. Bilgisayar yalnızca yerel önizlemeyi gösterebilir. Çıkarım O1 üzerindedir.

## Kurulum ve çalıştırma

Hedef ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve t3-gem-o1-edgeai 11.0. Sistem paketleri kullanılır. Standart onnxruntime paketiyle TI sürümünü değiştirmeyin. Depo kökünde aşağıdaki komutları çalıştırın.

```bash
python3 olcum/kontrol.py --takim msg-noropl
sudo python3 olcum/calistir.py --takim msg-noropl
```

Jüri testi kamerayı açmaz. Kurulumda model dosyalarının SHA-256 özetleri kontrol edilir. Değerlendirme internet kullanmaz ve CIKTI_DIZINI altında sonuc.json üretir. TIDL sağlayıcısı yoksa kart testi hata verir.

Canlı çalıştırmak için başka bir kamera uygulamasını kapatıp depo kökünden başlayın.

```bash
cd takimlar/msg-noropl
source /opt/t3-edgeai-env
bash kurulum.sh
sudo -E env NOROPL_CAMERA=/dev/video2 python3 -Bu src/noropl.py --canli
```

Kartın terminalinde görünen yerel adresi açın. Ayrı bilgisayarda görüntüleme için önce SSH bağlantısında 8765 numaralı yerel portu kartın 127.0.0.1:8765 adresine yönlendirin. Kamera kaydı alınmaz. Ctrl+C ile çıkılır.

## Model

- **Mimari ve görev.** FastDepth tabanlı tek görüntü derinlik regresyonu. 224 × 224 RGB NCHW giriş, 0–1 normalizasyon, 224 × 224 metre çıkışı. Çıktı, canlı görünümde 640 × 480 boyutuna doğrusal olarak ölçeklenir.
- **Dosyalar.** model/fd.onnx ve model/fd altında TI derleyici çıktıları. Eğitim bilgisayarına, özel GitHub oturumuna veya ağdan indirilen örneklere çalışma sırasında ihtiyaç yoktur.
- **Eğitim.** NYU Depth V2 iç mekân RGB ve hizalı derinlik çiftleri. Yerel bölmede 795 eğitim ve 128 doğrulama karesi kullanıldı. Önceden eğitilmiş T30 ara modelinin son 20 evrişim katmanı RTX 4060 Laptop GPU üzerinde PyTorch ve AdamW ile güncellendi. Başlangıç öğrenme oranı 0,000015, grup boyutu 8. En iyi doğrulama adımı 4. dönemdi. Toplam 9 dönem çalışıldı. İnce ayar betiği önceki ara ağırlığı ve yerel bölme dosyasını gerektirir. Bu dosyalar jüri testinde kullanılmaz.
- **Hızlandırma.** TI TIDL 11 ile INT16, sekiz kalibrasyon karesi, bir yineleme, tek çekirdek. Derleme kayıtlarında derinlik ağının 85 düğümü tek alt grafikte listelenir. CPU görüntüyü boyutlandırır, normalleştirir, veriyi aktarır, sabit kalibrasyon farkını uygular ve metrikleri hesaplar. Kartın aktarım kayıtları fiilî yürütme için ayrıca incelenmelidir.
- **Sürüm farkı.** Canlı prototipte ayrıca asenkron YOLO11n-seg maske düzeltmesi denenmiştir. Bu paketin ölçtüğü temel sistem global derinlik modelidir. İsteğe bağlı segmentasyon ağırlıkları pakete dahil değildir. Tam prototipin kare hızı bu ölçüme ait değildir.
- **Test verisi.** test-seti/oda.npz, her biri 320 × 240 olan 24 sentetik sahne içerir. training/sahneler.py, 1207–1230 tohumlarıyla odadaki düzlem ve kutuların kamera ışınıyla ilk kesişimini hesaplar. RGB uint8 ve optik eksen derinliği milimetre cinsinden uint16 saklanır. Eğitim ve kalibrasyonda bu sahneler kullanılmadı. Veri dağılımı gerçek kameradan farklıdır.
- **Ana ölçüt.** δ1, geçerli piksellerde tahmin ile referansın oranı 0,8 ile 1,25 arasında kalanların payıdır. Farklı uzaklıklarda göreli doğruluğu aynı ölçekte gösterir. Büyük mutlak hataları görünür kılmak için MAE ve RMSE metre cinsinden, AbsRel birimsiz raporlanır. Sıfır veya negatif tahminler başarılı sayılmaz.

## Sonuçlar

Kartın resmî ölçümü henüz alınmadı. Ayrı bir x86 CPU denetiminde 24 sentetik sahnede δ1 0,1410, MAE 1,329 m, RMSE 1,493 m ve AbsRel 0,360 bulundu. Sentetik ortamda ölçek hatası yüksektir. Bunlar gerçek kamera sonuçları veya kart ölçümü olarak yorumlanmamalıdır.

Süre ölçümü bir ısınma karesinden sonra başlar. Giriş hazırlama, model ve harita ölçekleme dahildir. Dosya okuma, metrik hesabı ve tarayıcı aktarımı hariçtir.

## Demo videosu

[MSG-NöroPL LIVE 02 · USB kameradan gerçek zamanlı derinlik tahmini](https://youtu.be/Dl8qOyMGkO8)

## Bu yarışmadaki katkı

Derinlik modelinin son katmanlarını iç mekân geometrisine uyarladık. O1 için INT16 çıkarım, yeniden kullanılabilir giriş ve çıkış tamponları, USB kamera akışı ve etkileşimli mesafe gösterimi geliştirdik. İkinci deneyde eski veya hareketli karelere ait maskeleri reddeden bir kenar düzeltmesi denedik.

## Kullanılan yapay zekâ araçları

ChatGPT ve Codex, deney tasarımı, kod geliştirme, hata ayıklama, test ve belgelemede kullanıldı.

## Takım ve lisans

- Takım adı MSG-NöroPL. Kaptan ve tek üye MSDG25. Danışman yok.
- Takım kaynak kodu ve takımın ürettiği sentetik test sahneleri için [MIT lisansı](LICENSE) geçerlidir.
- [FastDepth](https://github.com/dwofk/fast-depth) kaynak kodu MIT, © 2019 Diana Wofk. [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) kaynak veri seti bu depoda dağıtılmaz ve takımın MIT lisansına dahil değildir.
- [NumPy](https://numpy.org/) BSD-3-Clause, [OpenCV](https://opencv.org/license/) 4.5 ve sonrası Apache-2.0, [ONNX](https://github.com/onnx/onnx) Apache-2.0, [ONNX Runtime](https://github.com/microsoft/onnxruntime) MIT, [PyTorch](https://github.com/pytorch/pytorch) BSD tarzı, [GStreamer](https://gstreamer.freedesktop.org/) ve PyGObject LGPL. TI Edge AI çalışma ortamı üreticinin lisansına tabidir.
- [Ultralytics YOLO11](https://www.ultralytics.com/license) deneysel maske modeli AGPL-3.0 koşullarına tabidir. Bu modelin ağırlıkları dağıtılmamıştır.
