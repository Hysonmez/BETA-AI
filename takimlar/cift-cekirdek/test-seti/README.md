# Test Seti

## Çift Çekirdek - Sessiz Hayatlar

Test seti, tahliye alarmı algılama sisteminin
başarımını değerlendirmek amacıyla hazırlanmıştır.

## Veri dağılımı

| Sınıf | Kayıt sayısı | Etiket |
| --- | ---: | ---: |
| Alarm | 8 | 1 |
| Normal ortam sesi | 7 | 0 |
| Toplam | 15 | |

## Veri ayrımı

Toplam 61 ses kaydından okunabilen 59 kayıt
değerlendirmeye alınmıştır.

44 kayıt eğitim, 15 kayıt test için ayrılmıştır.

Veri ayrımında random_state=42 ve sınıf dengeli
ayırma yöntemi kullanılmıştır.

Test grubu, önceki eğitimde kullanılan ayırma
yöntemiyle yeniden oluşturulmuştur.

## Değerlendirme

Başarım metriği F1 skorudur.

Bilgisayar ortamındaki ön değerlendirmede
15 kaydın tamamı doğru sınıflandırılmıştır.

Gemstone üzerinde bağımsız test seti F1 ölçümü
henüz gerçekleştirilmemiştir.

## Veri kaynakları ve lisans

Ses kayıtlarının kaynak ve kullanım koşulları
kontrol edilmektedir.

Yalnızca yeniden paylaşım izni bulunan kayıtlar
açık kaynak depoya eklenecektir.

## Teknik özellikler

- Örnekleme hızı: 16000 Hz
- Kanal: Mono
- Sınıflandırma: Alarm ve normal ortam sesi
- Başarım metriği: F1 skoru
