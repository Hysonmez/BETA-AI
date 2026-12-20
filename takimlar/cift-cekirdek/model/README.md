# Model Dosyaları

- Proje: Sessiz Hayatlar
- Takım: Çift Çekirdek
- Kurum: Manisa Bilim ve Sanat Merkezi

## YAMNet

- Geliştirici: Google
- Sürüm: TensorFlow 2 - Version 1
- Mimari: MobileNet
- Lisans: Apache 2.0
- Kaynak: https://www.kaggle.com/models/google/yamnet/tensorFlow2/yamnet/1
- Orijinal kaynak: https://tfhub.dev/google/yamnet/1
- Lisans metni: YAMNet-LICENSE.txt
- Model klasörü: yamnet/

YAMNet modeli değiştirilmeden kullanılmıştır.
Model, ortam seslerinden öznitelik çıkarmak
amacıyla kullanılmaktadır.

## Özel sınıflandırma modeli

- Dosya: alarm_model.pkl
- Geliştirici: Çift Çekirdek Takımı
- Algoritma: Lojistik Regresyon
- Görev: Alarm ve normal ortam seslerinin sınıflandırılması.
- Eğitim kütüphanesi: scikit-learn
- Lisans: MIT

YAMNet tarafından çıkarılan ses öznitelikleri,
projeye özel sınıflandırma modeli tarafından
değerlendirilmektedir.

## Model ön değerlendirme sonuçları

| Başarım göstergesi | Sonuç |
|---|---:|
| Test kayıt sayısı | 15 |
| Doğru sınıflandırma | 15/15 |
| Doğruluk | %100 |
| F1 skoru | 1.00 |

## Çalışma ortamı

Model dosyaları yerel olarak kullanılmaktadır.
Çıkarım sırasında internet bağlantısına veya
harici bilgi işlem kaynaklarına ihtiyaç duyulmamaktadır.

Gemstone O1 üzerinde model çıkarımı, gerçek
zamanlı alarm algılama ve çevrim dışı çalışma
başarıyla doğrulanmıştır.

YAMNet ve özel sınıflandırma modeli CPU üzerinde
çalışmaktadır.

## Otomatik değerlendirme

Yarışmanın bağımsız test veri seti üzerinden
F1 skorunun hesaplanması ve sonuc.json dosyasının
oluşturulması için otomatik değerlendirme
betikleri hazırlanmıştır.
