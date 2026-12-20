# Altı eksenle tam süreli tahmin deneyi

**Altı eksenli ağ, H2OmniX 01–05'te güvenilir ek öneri sağlamadı.** İlk 173 istekte dokuz adaydan birinin uygun olduğu 19 istek vardı. Ayarla seçilen iki kuralın ikisi de bu isteklerde susuyor. Tek başına olasılık alt sınırını 0,50'ye çekmek 7 doğru ve 6 yanlış öneri verir. Wave17 ve HF19 da aynı anda olumlu görüş bildirdiğinde 3 doğru ve 1 yanlış kalır. Bu deneyde üçlü uyuşma izleme amaçlıdır, ölçüm izni vermek için önerilmiyor. Aşağıdaki sayılar bileşenin ayrı sınamasına aittir.

## Başlangıç zamanları sabitken

Her hücre **doğru / yanlış** öneri sayısıdır. Kural, ilk uygun gördüğü adımda kararını kesinleştirir. Bir istek bir kez sayılır. Uygun bir hedefin varlığı yalnız değerlendirme sırasında hesaplandı.

| Veri ve istek sayısı | Ulaşılabilir | Temel | Hareket koşulu | İkili ayar | Üçlü izleme |
|---|---:|---:|---:|---:|---:|
| DMIAN 01–05, 173 | 19 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 1 |
| DMIAN 12–13, 182 | 146 | 81 / 1 | 95 / 1 | 81 / 1 | 127 / 11 |
| CANOE, 1.032 | 930 | 436 / 5 | 474 / 8 | 439 / 6 | 761 / 108 |
| Ek CANOE kesitleri, 516 | 454 | 165 / 1 | 166 / 2 | 165 / 1 | 360 / 65 |

Sınır 1,50 °/s. Her adımda son 200 IMU paketi kullanılır. Örneğin ilk aday 0–199'u okur, 200–209 hazırlık için ayrılır, 210–219 arasındaki on jiroskop vektörünün kare normlarının ortalamasının karekökü tahmin edilir. Son aday 80–279'u okur ve 290–299'u hedefler. Yerleştirme motoru en fazla sekiz adet 10 paketlik blok bekler. Bekleme, seçilen hedefin bitişi ile ilk aday hedefin bitişi arasındaki kayıt zamanı farkıdır. 900 ms'yi geçen öneri olmadı. Onuncu hedef, yalnızca eski ölçümlerle karşılaştırma sütununda bulunur. Onu da saysaydık 01–05'te 20 istek uygun olurdu.

- **Temel** için merkezin ve üst tahminin 1,50'yi geçmemesi, olasılığın en az 0,99 olması gerekir.
- **Hareket koşulu** temeli korur. Aynı son 200 paketteki 20 jiroskop blok ortalamasının RMS değeri 1,50'yi geçerse, merkez en çok 1,50 ve olasılık en az 0,91 olduğunda da kabul eder.
- **İkili ayar** temeli korur. Aynı hareket koşulunda hem HF19 hem altı eksen merkezi en çok 1,50, her iki olasılık en az 0,50 ve ortalamaları en az 0,98 ise de kabul eder.
- **Üçlü izleme** için aynı adımda Wave17, HF19 ve altı eksen merkezleri en çok 1,50, son iki modelin olasılıkları en az 0,50 olmalıdır. Ayrıca hareket koşulu veya temel istenmez. Bu ayrı karşılaştırmada hiçbir model daha erken ya da daha geç bir adımda verdiği tahminle oy kullanamaz.

[İlk deney sonuçları](replay/summary.json) · [Karar satırları](replay/calls.csv) · [Ek karşılaştırma](agreement/replay.json)

## Karar neden seyrek

01–05'te 1.557 aday üzerinde tahmin edilen en yüksek uygunluk olasılığı 0,849954 oldu. 0,91 ve 0,99 sınırlarına ulaşılmadı. Bu grubun hareket koşulları yeterince temsil edilemiyor. Düşük olasılık sınırındaki yanlışlar nedeniyle yalnız bir puan değişikliğiyle güvenilir iyileşme bekleyemiyoruz.

İsteklerin başlangıcını 0–49 arası birer blok kaydırdığımızda aynı deniz hareketi tekrar tekrar ölçülür. Bu sayılar bağımsız görevler gibi toplanamaz. 01–05'teki 8.513 örtüşen istekten hareket koşulu 36 öneri üretti. Yalnız dört farklı hedef vardı, ikisi yanlıştı. Üçlü izleme 157 kez tetiklendi. 23 farklı hedefin sekizi hatalıydı. Aynı seferlerin diğer iki IMU'sunda üçlü izleme için ayrı ayrı 24 farklı hedefte sekizer hata görüldü. Her IMU kendi kayıt başlangıcı ve kendi hedef değerleriyle incelendi. Aynı anda yeni bir tekne deneyi yapılmadı.

[50 başlangıç ve üç IMU](phase/summary.json) · [Kayıt ve başlangıca göre](phase/groups.csv) · [Üçlü izleme ve ikili ayar](agreement/shifts.json)

## Model, veriler ve sınırlar

İki ayrı başlangıçla eğitilen ağın her birinde 85.839 öğrenilebilir parametre bulunuyor. 200 örnekten çok ölçekli ortalamalar ve son 80 örnekten yerel eğimler çıkarıldı. İvme kanalından kısa dönemin ortalaması çıkarıldı. Eğitimde sabit düşey eksen etrafında yön ve genlik değişimleri uygulandı. 116.588 örtüşen eğitim penceresi ve 11.566 geliştirme penceresi kullanıldı. Her model logaritmik hız dağılımını, uygunluk olasılığını ve dört yarım blok için yardımcı hız hedeflerini öğrenir. Yardımcı hedefler eğitimde kullanılır. ONNX çıkarımı iki ağın merkez, üst tahmin ve olasılık ortalamalarını döndürür. Üst tahmin 0,90 düzeyi için öğrenildi. Yeni teknelerde sabit kapsama garantisi vermez.

1. [İlk plan](plan.md) ve [ek koşul](conditional-plan.md) gereği 06–09'un ilk %70'i eğitim için üç IMU'ya aynı zaman sınırıyla ayrıldı. IMU1'in sonraki %5'i eğitim turu seçimine, son %25'i ayara girdi. 10–11 için ilk ve ikinci çeyrek ile [CANOE takip kesitleri](../../v17/sources.json) de plandaki bölünmeyle kullanıldı. İki modelin seçilen turları [12](1101.json) ve [22](1102.json). [Temel ayar](calibration.json) yüksek harekette yalnız altı farklı hedefi seçti. [Ek koşul](context.json) 21 farklı hedefte iki hata yaptı.
2. Bu kararları dondurduktan sonra değerlendirme sırasında iki aşırı düşük olasılıkta float32 yuvarlamasıyla sıfırın yaklaşık 0,000000045 altına inildi. Çıkarım doğrulaması en fazla 0,000001 sapmayı 0–1 aralığına kırpıyor. Model ve karar eşikleri aynı kaldı. [İlk dosya](pre-rounding.txt) ve [yeni özet](rounding.sha256) denetimde birlikte kontrol edilir.
3. İlk deneyden sonra [ikili ayar planı](agreement-plan.md) yazıldı. HF19'un eğitim bölümü nedeniyle bu kez 06–09'un yalnız son %20'si kullanıldı. [Ayar tablosunda](agreement/cal.csv.gz) her satır tek bir aday içerir. `end_exclusive` ayar kesitindeki ilk okunmayan örnek, `actual` değerlendirme hedefi, `watch` üçlü izleme sinyalidir. [Seçilen olasılık sınırı](agreement/policy.json) yalnız HF19 ve altı eksen skorlarına dayanır. Wave17 daha önce 06–09'un tamamıyla eğitildi ve 10–11'in ilk yarısıyla geliştirildi. Wave17 içeren ayar karşılaştırmaları bu yüzden bağımsız doğrulama sayılamaz.
4. 01–05 ve 12–13 ile CANOE testleri eski sürümlerde incelenmişti. Eşik aramasına dahil edilmediler. CANOE geliştirme ve sınama kayıtları aynı seferlerde birbirinden ayrılmış zaman dilimleri. Yeni bağımsız tekne veya canlı kart sonucu iddia edilmiyor.

[Matko Batoš ve Đula Nađ, DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d) verileri Apache 2.0, [UTIAS Autonomous Space Robotics Lab, CANOE](https://registry.opendata.aws/canoe/) verileri CC BY 4.0 kapsamındadır. Kaynak ve lisanslar [bildirimde](../../../NOTICE.md), CANOE sınama aralıkları [kesit listesinde](../../v16/fast/cuts.json) bulunur. Ekip, IMU hareket pencerelerini seçti, jiroskobu derece/saniyeye çevirdi, konum ve mutlak saat paylaşmadan hız hedefleri ve zaman farkları çıkardı. Kaynak sahiplerinin desteği ima edilmez.

## Tekrarlama

[Çıkarım](../../../src/refine110.py) tek çağrıda (200, 6) boyutlu jiroskop XYZ (°/s) ve ivme XYZ (m/s²) girdisi alır. Aşağıdaki komutları takım klasöründen, çıktı için yeni dizin adları kullanarak çalıştırabilirsiniz. ONNX Runtime CPU ve NumPy yeterlidir. İlk komut iki ağın kaydedilmiş tekli çıktılarıyla toplu kararlarını, eşik kayıtlarını, girdi doğrulamasını ve ikili ayar tablosunu kontrol eder.

```sh
python3 -B -m training.audit_refine110
python3 -B -m training.replay_refine110 /tmp/six-replay
python3 -B -m training.agreement_refine110 /tmp/six-replay
python3 -B -m training.continuous110 --check
```

[Kesitler](../../../data/refine110/manifest.json) her istek için 280 okumayı içerir. Ağ her adımda yalnız geçmişte kalan 200 okumayı görür. [Sürekli akış](../../../training/continuous110.py), [ilk beş seferdeki jiroskop ve kayıt saatlerini](../../v19/flow/data.md) aynı IMU'nun [ek ivme sütunlarıyla](../../../data/continuous110/manifest.json) birleştirir. 85.500 satırın zamanı ve jiroskobu kaynak dönüşümüyle, 173 isteğin ilk 280 satırı kesitlerle birebir eşleşti. Dokuz adayın göreli saat farkları 1 ns'den küçük yuvarlama hatası gösterdi. Aradaki paketler korundu.

Ham DMIAN IMU ve CANOE bayt aralıkları varsa 50 başlangıç deneyi yeniden çalıştırılabilir. `DMIAN` içinde `1-imu1.npy` biçimindeki dosyalar, `WAVES` içinde kesit listesindeki anahtarla adlandırılan `.raw` dosyaları kullanılır. İki ek kesitte `fast-` ön eki bulunur.

```sh
python3 -B -m training.replay_refine110 /tmp/six-shifts --phase DMIAN WAVES
python3 -B -m training.audit_refine110 --phase DMIAN WAVES --dest /tmp/six-shifts
```

Yeniden eğitim için [eğitim](../../../training/fit_refine110.py), [ilk ayar](../../../training/cal_refine110.py), [koşullu ayar](../../../training/context_refine110.py) ve [ikili ayar](../../../training/agreement_refine110.py) betikleri mevcuttur. Bunlar PyTorch, ONNX ve kaynak arşivlerini gerektirir. Eğitim ve ilk iki ayar mevcut dosyaların üzerine yazacağı için yalnız ayrı bir kopyada çalıştırılmalıdır. Denetim betiği arşivdeki özgün kilitleri sınar.
