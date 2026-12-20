# STABIL · Jürinin tekrarlayabileceği üç kontrol

## 1. En yavaş paketi seçmek yeterli olur mu?

**Her zaman işe yaramıyor.** Aynı teknedeki 11 seyrin her birini sırayla dışarıda bırakıp ağı diğer 10 seyirde sıfırdan eğittik. 629 ortak istekte ağın ortalama yatay hız hatası en düşük hızı seçen kurala göre %9,42, doğrusal modele göre %4,84 daha düşük çıktı. En düşük hız kuralı 09, 10 ve 11 numaralı seyirlerde önde.

| Aynı istekte karşılaştırılan yöntem | Ortalama hata | Tam ağın göreli hata azalması | Tam ağın önde olduğu seyir |
|---|---:|---:|---:|
| İlk paket | 0,16619 | %17,52 | 11/11 |
| Son paket | 0,16442 | %16,63 | 11/11 |
| En az açısal hareket | 0,16204 | %15,41 | 11/11 |
| Yatay medyana en yakın | 0,15285 | %10,32 | 11/11 |
| En düşük yatay hız | 0,15132 | %9,42 | 8/11 |
| Doğrusal model | 0,14404 | %4,84 | 9/11 |
| Jiroskop girdisi çıkarılarak eğitilen ağ | 0,13779 | %0,52 | 7/11 |
| Tam ağ | **0,13707** | — | — |

Her istek eşit ağırlıkta. En düşük hız kuralı karşısında 230 kez daha iyi, 144 kez daha kötü, 255 kez eşit. Seyirlere eşit ağırlık verirsek ortalama hataların göreli farkı %13,37. 632 isteğin üçünde geçerli veri penceresi oluşmadı. Hız birimi m/s varsayıldı.

| Seyir | Ortak istek | En düşük hız kuralına göre hata azalması |
|---|---:|---:|
| 01 | 18 | %20,4 |
| 02 | 49 | %23,3 |
| 03 | 28 | %28,8 |
| 04 | 44 | %31,9 |
| 05 | 34 | %16,0 |
| 06 | 58 | %10,0 |
| 07 | 133 | %4,4 |
| 08 | 101 | %2,1 |
| 09 | 104 | −%5,1 |
| 10 | 34 | −%5,5 |
| 11 | 26 | −%14,6 |

Penceredeki medyan yatay hızın eğitim ortancasının altında veya ona eşit olduğu 330 istekte ağın ortalama hatası bu kurala göre %8,14 daha düşük. Üstündeki 299 istekte fark %10,07. Eşik yalnız eğitim seyirlerinden hesaplandı.

Bütün seyirleri eşleşmiş biçimde 10.000 kez yeniden örnekleyince yaklaşık %95 aralık basit hız kuralına göre %4,23–18,24, doğrusal modele göre %2,12–9,01. Eğitim kümeleri örtüşüyor. Aralıklar bu seyirlerdeki değişkenliği tarif eder. Farklı teknelerde aynı kazanımın elde edileceği söylenemez.

## 2. Jiroskop ne katıyor?

Ana GRU sadece hareket verisinden **ölçüm öncesinde** zaman öneriyor. Ayrı kalite ağı **ölçüm sonrasında** 900 ms boyunca birikmiş Doppler paketlerinden birini saklıyor. Bu ikinci işte jiroskobu çıkardığımızda elde edilen %0,52 farkın yaklaşık %95 aralığı −%0,53 ile +%2,81. Dolayısıyla jiroskobun ek yararı belirsiz. İki görevdeki kazanımları birbirine eklemiyoruz.

Bu analiz 11 farklı eğitim içerir ve aynı tekne üzerindeki önceki verilere dönük bir kontroldür. Teslimdeki tek sabit ağın daha önce ayrılmış 12–13 numaralı iki seyirdeki sonucu ayrıca korunmuştur. O ağın ilk pakete göre kazancı %29,88, en düşük hız kuralına göre farkı %1,26 ve ikinci farkın aralığı sıfırı içeriyor. [Sabit modelin sonuçları](../deney11.md)

## 3. Veriler eksik veya gecikmişse ne olur?

[İsteğe bağlı akış kontrolü](../../src/stream11.py) 5 Hz Doppler ölçümünü zaman uyumlu IMU özetleriyle alır. En az üç paket, en çok 400 ms boşluk, 0–60 ms IMU yaşı ve 900 ms pencere sonunda en çok 100 ms işlem gecikmesi bekler. Bu deneysel sınırlar donanım üreticisi garantisi taşımaz. Kayıt saklanırsa özgün zaman damgası, hız ve örnek yaşı korunur.

182 özgün kayıttan 181'i geçti. İki paket içeren bir istekte sistem seçim yapmadı. Her geçen kayıtta sırasıyla boş pencere, iki paket, tekrarlı veya ters sıralı zaman, geçersiz hız veya jiroskop, gecikmiş veya gelecekteki IMU, geç paket, erken veya geç kapanış ve model arızası denendi. **2.172 yapay hata denemesinin tamamında kayıt reddedildi.** Bunlar yazılım sınamalarıdır. Kayıtlı özetler hizalı kabul edilmiştir. Gerçek ağ gecikmesi ölçülmedi. Sabit model tablosu hâlâ 182 isteğin tamamını içerir.

## Tek komutla doğrulama

Takım klasöründe NumPy ve ONNX Runtime kurulu Python 3.10 veya üstüyle çalışır. İnternet, ham seyir dosyaları, PyTorch veya kart gerektirmez.

```bash
python3 -B -m training.jury11
```

Dosya bütünlüğü kontrol edilir ve birim testleri çalışır. 3.286 zamanlama kararı yeniden üretilir ve önceki O1 kaydıyla tek tek kıyaslanır. 182 istek için sabit ağ çalıştırılır. Ayrıca kaydedilmiş 11 çift ağın ve doğrusal modellerin kararları girdi verilerinden tekrar hesaplanır. Her katın tahminleri kayıtlarla karşılaştırılır. Çıktı run/juri11/rapor.json altında. Resmî degerlendir.sh ana zamanlama deneyini çalıştırmaya devam eder.

Yeniden eğitim için ayrı bir kopyada training/requirements.txt ortamıyla aşağıdaki komutları çalıştırın. Kaynak indirme internet gerektirir. Torch eğitim sonuçları run/folds11 altına yazılır. 12–13 hiçbir katın eğitiminde bulunmaz.

```bash
python3 -B -m training.fetch11 prior
python3 -B -m training.fetch11 fit
python3 -B -m training.folds11
python3 -B -m training.audit11 --folds run/folds11
```

[Plan](plan.md) · [Her seyir için sonuçlar](oof11.json) · [Hata kontrolü](guard11.json) · [Kaynak ve izinler](../../NOTICE.md)

İlk eğitim kodu initial.py.txt olarak saklandı. Ağ parametrelerini dışa aktarmak için kayıt adımı eklendi ve eğitim tekrarlandı. İki çalışmanın seçim dosyaları birebir eşleşti. Yöntem ve sabit kontrol ağının ağırlıkları değişmedi.
