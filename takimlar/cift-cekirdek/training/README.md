# Model Eğitim Süreci

- Proje: Sessiz Hayatlar
- Takım: Çift Çekirdek
- Kurum: Manisa Bilim ve Sanat Merkezi

## Veri Seti

Başlangıçta 66 ses dosyası toplanmıştır.
SHA-256 yöntemiyle yapılan kontrolde birebir aynı
olan 5 dosya veri setinden ayrılmıştır.

Güncel veri seti:

- Alarm: 33 ses dosyası
- Normal: 28 ses dosyası
- Toplam: 61 ses dosyası

## Eğitim Yöntemi

YAMNet modeli ile ses özellikleri çıkarılmıştır.
Logistic Regression algoritması kullanılarak
ikili sınıflandırma modeli eğitilmiştir.

Veriler kayıt bazında eğitim ve test gruplarına
ayrılmıştır.

## Ön Test Sonuçları

| Metrik | Değer |
| --- | --- |
| Test örneği | 15 |
| Doğru sınıflandırma | 15 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1 skoru | 1.00 |
| Doğruluk | %100 |

Yeni model bilgisayar ortamında canlı seslerle
de denenmiştir.

Bu sonuçlar bilgisayar ortamındaki ön testlere
aittir. Gemstone O1 performans sonuçları henüz
elde edilmemiştir.

Farklı biçimlerdeki benzer ses kayıtlarının
kontrolü henüz tamamlanmamıştır.
