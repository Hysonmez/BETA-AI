# Colab ve Drive kuralları

## Rol

Google Colab ortak model eğitim ortamıdır. Google Drive veri ve eğitim çıktılarının saklandığı yerdir. Colab, kart üzerindeki çıkarımın yerine geçmez.

## Ortak notebook

- Notebook'lar takım klasöründe `training/notebooks/` altında durur.
- Dosya adı işi söyler ve sıra öneki taşıyabilir: `00_environment_setup.ipynb`.
- Notebook, çalıştığı oturumun sürümlerini yazdırabilir. Yazdırılan sürüm, kilitlenmiş bir ortam değildir.
- Ortak eğitimde kullanılacak paketler, ihtiyaç doğunca sürümüyle yazılır. Yazılmadan "kurulu olan yeter" denmez.
- Eğitim betikleri Python 3.10 ile de çalışacak sözdiziminde tutulur. Colab oturumunun daha yeni bir Python göstermesi bu kuralı kaldırmaz.
- Hücre çıktısı, özellikle `nvidia-smi` dökümü, commit edilecek kopyada temizlenir.
- Notebook'un üst verisinde belirli bir GPU istenmesi, o GPU'nun her oturumda verileceği anlamına gelmez.

Eğitim yığını PyTorch, Ultralytics ve YOLO'dur. TensorFlow, Keras ve TFLite bu eğitimin parçası değildir.

10 Aralık 2026 tarihli bir Colab oturumunda görülen değerler anlık görüntüdür: Python 3.13.18, TensorFlow 2.21.0, Keras 3.15.1, Tesla T4. Bu liste seçilen yığın değildir, karttaki çalışma zamanı değildir ve sonraki oturumlar için söz değildir.

## Drive

Mevcut notebook şu yolu kullanır:

`/content/drive/MyDrive/DUP4-T3-GEMSTONE`

Bu yol, Colab'a giriş yapan hesabın kişisel Drive'ıdır. `drive.mount` o hesabın Drive'ını açar.

Ekip erişimi:

1. Klasör sahibi `DUP4-T3-GEMSTONE` klasörünü üyelerin Google hesaplarıyla paylaşır.
2. Her üye klasörü kendi Drive'ına kısayol olarak ekler.
3. Üye, kendi hesabıyla Colab açıp Drive bağlar.
4. Aynı yol kısayol sayesinde çözülür.

Hesap parolası paylaşılmaz. Ortak disk kullanılmasına toplantıda karar verilirse yol belgede güncellenir. Veri seti, checkpoint ve büyük model dosyası git deposuna konmaz.

## Kart çizgisi

Referans kart Ubuntu 22.04 kullanır. Edge AI paket sürümü repoda `t3-gem-o1-edgeai` 11.0 olarak yazar ve 20 Aralık 2026'ya kadar değişmeyeceği belirtilir. Karttaki model biçimi ONNX'dir. Hızlandırıcı yolu TIDL'dir. Bu aktarım O1 üzerinde henüz koşulmadı. Koşulmadan Colab sürümü kartla uyumlu ilan edilmez.
