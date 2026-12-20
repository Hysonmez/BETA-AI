# Colab yönetimi

## Skill adı

`colab-management`

## Açıklama

Ortak Colab notebook'larının ve Drive klasörünün düzenini korur. Oturumda görülen sürümü kilitli ortamdan ayırır. Eğitim ile karttaki çıkarımı birbirine karıştırmaz.

## Kullanım koşulları

- Notebook eklenecek veya gözden geçirilecekse
- Drive yolunun ekipçe nasıl açılacağı anlatılacaksa
- Bir Colab çıktısındaki sürümler kartla karşılaştırılacaksa

Model eğitmek, veri seti üretmek ve karta model derlemek bu becerinin işi değildir.

## Görev kapsamı

- Notebook'un `training/notebooks/` altında ve anlaşılır bir adla durduğunu kontrol eder.
- Sürüm yazdıran hücrenin anlık görüntü mü, kilitlenmiş gereksinim mi olduğunu belirtir.
- Drive yolunun kişisel `MyDrive` mi, kısayol mu, ortak disk mi olduğunu yazar.
- Üyelerin kendi hesaplarıyla bağlanıp klasör kısayolunu kullanacağını hatırlatır.
- Commit kopyasında hücre çıktısının temiz olmasını ister.
- Python 3.10 ile uyumlu sözdizimini eğitim kodu için referans alır.

## Çalışma prensipleri

- Kural metni `rules/colab.md` dosyasındadır.
- Hesap parolası ve erişim anahtarı notebook'a yazılmaz.
- Veri, checkpoint ve büyük model git deposuna konmaz.
- Eğitim yığını PyTorch, Ultralytics ve YOLO'dur. TensorFlow, Keras ve TFLite bu yığına dahil edilmez.
- 10 Aralık 2026 oturumundaki Python 3.13.18, TensorFlow 2.21.0, Keras 3.15.1 ve Tesla T4 değerleri yalnızca o oturumun kaydıdır.
- Bu değerler `t3-gem-o1-edgeai` 11.0 ile uyumlu diye sunulmaz. Seçilen aktarım ONNX ve TIDL'dir. Uyumluluk, bu aktarım kartta denenince yazılır.
- Mevcut açık pull request'teki notebook, kaptan istemeden yeniden yazılmaz.
