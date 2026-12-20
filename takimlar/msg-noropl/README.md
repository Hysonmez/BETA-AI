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
bash kurulum.sh
sudo env NOROPL_CAMERA=/dev/video2 bash canli.sh
```

Önizleme kartta 127.0.0.1:8765 üzerinden sunulur. USB ağındaki bilgisayardan `ssh -N -L 8765:127.0.0.1:8765 gemstone@192.168.7.2` çalıştırın. Kartın yazdırdığı tam adresi bilgisayarda açın. Kamera yolunu gerektiğinde değiştirin. Çıkış için Ctrl+C kullanın.

## Model

- **Mimari ve görev.** FastDepth tabanlı tek görüntü derinlik regresyonu. 224 × 224 RGB NCHW giriş, 0–1 normalizasyon, 224 × 224 metre çıkışı. Çıktı, canlı görünümde 640 × 480 boyutuna doğrusal olarak ölçeklenir.
- **Dosyalar.** [İki model, kaynaklar ve dönüşümler](model/README.md). Test sırasında ağ, özel GitHub hesabı veya eğitim arşivi gerekmez.
- **Eğitim.** NYU Depth V2 iç mekân RGB ve hizalı derinlik çiftleri. Yerel bölmede 795 eğitim ve 128 doğrulama karesi kullanıldı. Önceden eğitilmiş T30 ara modelinin son 20 evrişim katmanı RTX 4060 Laptop GPU üzerinde PyTorch ve AdamW ile güncellendi. Başlangıç öğrenme oranı 0,000015, grup boyutu 8. En iyi doğrulama adımı 4. dönemdi. Toplam 9 dönem çalışıldı. İnce ayar betiği önceki ara ağırlığı ve yerel bölme dosyasını gerektirir. Bu dosyalar jüri testinde kullanılmaz.
- **Hızlandırma.** TIDL 11 INT16 için derinlikte çekirdek 1 ve segmentasyonda çekirdek 2 istenir. Derinlik derlemesi 85 düğümlü bir alt grafik içerir. Segmentasyon dağılımı model/seg/fd/allowedNode.txt içinde kayıtlıdır. CPU görüntüyü hazırlar, derinlik ofsetini uygular, maskeleri çözer, nesne sınırlarını düzeltir ve önizlemeyi üretir.
- **LIVE 02.** Canlı mod YOLO11n-seg maskelerini asenkron üretir. 200 ms sınırını geçen, boş veya hareket kontrolünü geçemeyen maskeler atlanır. Bağımsız test sahnelerinde iki ağ sırayla aynı 640 × 480 kareyi işler. Test FPS değeri tarayıcı önizlemesini veya canlı akış hızını göstermez.
- **Test verisi.** test-seti/oda.npz, her biri 320 × 240 olan 24 sentetik sahne içerir. training/sahneler.py, 1207–1230 tohumlarıyla odadaki düzlem ve kutuların kamera ışınıyla ilk kesişimini hesaplar. RGB uint8 ve optik eksen derinliği milimetre cinsinden uint16 saklanır. Eğitim ve kalibrasyonda bu sahneler kullanılmadı. Veri dağılımı gerçek kameradan farklıdır.
- **Ana ölçüt.** δ1, geçerli piksellerde tahmin ile referansın oranı 0,8 ile 1,25 arasında kalanların payıdır. Farklı uzaklıklarda göreli doğruluğu aynı ölçekte gösterir. Büyük mutlak hataları görünür kılmak için MAE ve RMSE metre cinsinden, AbsRel birimsiz raporlanır. Sıfır veya negatif tahminler başarılı sayılmaz.

## Sonuçlar

Kendi O1 kartımızda resmî betikle 24 sentetik sahne üzerinde δ1 0,1346 ve 8,17 FPS ölçtük.

Süre ölçümü bir ısınma karesinden sonra başlar. Giriş hazırlama, model ve harita ölçekleme dahildir. Dosya okuma, metrik hesabı ve tarayıcı aktarımı hariçtir.

## Demo videosu

[MSG-NöroPL LIVE 02 · USB kameradan gerçek zamanlı derinlik tahmini](https://youtu.be/Dl8qOyMGkO8)

## Bu yarışmadaki katkı

Derinlik ağını iç mekân geometrisi için uyarladık. USB kamera akışında derinlik ve segmentasyonu ayrı görevlerde çalıştırdık. Nesne sınırlarında yerel derinlik düzeltmesi ve etkileşimli mesafe gösterimi geliştirdik.

## Kullanılan yapay zekâ araçları

ChatGPT ve Codex, deney tasarımı, kod geliştirme, hata ayıklama, test ve belgelemede kullanıldı.

## Takım ve lisans

- Takım adı MSG-NöroPL. Kaptan ve tek üye MSDG25. Danışman yok.
- MSG-NöroPL tarafından yazılan kod ve sentetik test sahneleri [MIT](LICENSE) ile sunulur. YOLO11n-seg içeren birleşik uygulama [GNU AGPL-3.0](LICENSE-AGPL-3.0) kapsamında dağıtılır. Üçüncü taraf bileşenler kendi lisanslarına tabidir.
- [FastDepth](https://github.com/dwofk/fast-depth) kaynak kodu MIT, © 2019 Diana Wofk. [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) kaynak veri seti bu depoda dağıtılmaz ve takımın MIT lisansına dahil değildir.
- [NumPy](https://numpy.org/) BSD-3-Clause, [OpenCV](https://opencv.org/license/) 4.5 ve sonrası Apache-2.0, [ONNX](https://github.com/onnx/onnx) Apache-2.0, [ONNX Runtime](https://github.com/microsoft/onnxruntime) MIT, [PyTorch](https://github.com/pytorch/pytorch) BSD tarzı, [GStreamer](https://gstreamer.freedesktop.org/) ve PyGObject LGPL. TI Edge AI çalışma ortamı üreticinin lisansına tabidir.
- [Ultralytics YOLO11](https://www.ultralytics.com/license), AGPL-3.0. [Dönüşüm betikleri](build/) ve [model kaynakları](model/README.md) bu sürüme dahildir.
