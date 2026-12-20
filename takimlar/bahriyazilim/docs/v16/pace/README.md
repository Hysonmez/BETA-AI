# Dört kayıtlı seyir, tek işlem kuyruğu

[Ölçüm planı](plan.md) · [Yeniden oynatma kodu](../../../training/pace16.py) · [Teslim süresi kontrolü](../guard/README.md)

Kayıt saatine göre bir blok daha gelmeden jiroskop değerini uygulamaya vermiyoruz. Her kayıt kendi geçmişini ve hata payını güncelliyor. Tekne kaydından seçilen ilk 20 blok ve hedefler, dondurulmuş kesitlerle birebir karşılaştırılıyor. Dört seyrin tamamını ölçeklenmemiş zamanla yeniden oynatmak yaklaşık 36 dakika sürüyor. Blok zamanları gerçek kayıttan gelir. Dört akışın birlikte çalıştırıldığı düzen bir yük testidir.

```sh
python3 -B -m training.pace16 --out run/sanal-saat
python3 -B -m training.pace16 --paced --out run/cihaz-saati
```

İlk komut fiziksel bir hız ölçümü yapmaz. İkinci komutta ilk iki kısa seyir tamamlandıktan sonra diğer iki akış devam eder. Sonuç klasörleri yeni olmalıdır.

## O1-14 sonucu

20 Aralık 2026, 05.22–05.58 TSİ. Kayıt saatleriyle 2.153,10 saniyede 51.524 blok işlendi. Sol taraftaki canlı sensör süreci 90 dakikalık testini yapıyordu. Başlangıçta TIDL16 ardışık denetiminin ikinci turu da çalışıyordu. Bu yüzden süreler birlikte çalışma koşulunu gösterir.

| Kayıt | İstek | Önceki zaman ve öneri ile eşleşti | İptal | Öneri | Zamanında doğru | Sınır üstü |
|---|---:|---:|---:|---:|---:|---:|
| 20-16-07 | 86 | 86 | 0 | 38 | 34 | 4 |
| 20-18-07 | 429 | 429 | 0 | 268 | 264 | 4 |
| 21-11-31 | 86 | 86 | 0 | 25 | 15 | 10 |
| 21-14-08 | 431 | 430 | 1 | 97 | 91 | 6 |
| **Toplam** | **1.032** | **1.031** | **1** | **428** | **404** | **24** |

21-14-08, istek bloğu 1819, ikinci ek adımda kayıt kuyruğunda 0,826 ms, çağrıda 21,313 ms harcadı. Son bloktan teslim anına kadar 22,139 ms geçmişti. Hazırlık payı için 20 ms sınırı gerektiğinden işlem iptal edildi. Nominal kararda da bu istek çekimserdi. İptali eşleşme hanesine eklemedik.

Tamamlanan seçimlerde son bloktan teslim anına süre ortancası 5,56 ms, p95 6,56 ms ve en yüksek 18,45 ms. İsteğin başlangıcından itibaren p95 707,26 ms, en yüksek 818,46 ms. Verilen 428 önerinin hiçbiri 900 ms sınırını aşmadı. 24 önerinin gerçek hareketi sınır üzerindeydi. Süre kontrolü tahmin hatalarını ortadan kaldırmıyor.

[Özet](report.json) · [Tüm isteklerin süreleri ve kararları](trace.jsonl) · [Kaynak kayıt aralıkları](../cuts.json)
