# STABIL 1.1 · Ölçüm kalitesi ve tekneye uyum

**Ne zaman işe yarar?** Kamera gibi bir cihazın ölçümden önce karar beklediği görevlerde V1.0 GRU öneri verir. Sürekli veri üreten sensörlerde artık hangi kaydı saklayacağımızı da seçebiliyoruz. İki yeni seçenek ayrı çalışır. Biri Doppler hız kayıtlarına, diğeri tamamlanmış hareket bloklarına bakar. İkisinin yüzdeleri toplanamaz.

[182 kararı incele](../STABIL-V11.html) · [Önceden belirlenen deney planı](plan11.md) · [Dosya özetleri](plan11.sha256) · [Kaynak](https://huggingface.co/datasets/matkodu/dmian-dataset/tree/2b26499bfd121d593760a967046e34332720411d)

## 1. Gerçek Doppler ölçümleri

H2OmniX üzerindeki DVL cihazı yaklaşık 5 Hz'de hız kaydediyor. Model 900 ms boyunca gelen gerçek paketleri karşılaştırıp birini kendi zaman damgasıyla saklıyor. Kararın verildiği andaki hızı kestirmiyor. Paketin kendi anındaki yatay hız vektörü ile aynı zamana doğrusal olarak taşınan referans hız arasındaki Öklid uzaklığı ölçülüyor. Her 5 saniyede bir istek var. Birimler kaynakta açıkça yazılmadığı için m/s varsayımı kullanılıyor.

H2OmniX 06–09 üzerinde 1.959 pencere ve 8.562 paketle 5.249 parametre eğitildi. 24 girdi işarete göre ayrılarak 48 kanala dönüştürüldü. DVL hızları, pencere içindeki ortalama ve medyandan sapma, büyüklükler ve paketten hemen önceki jiroskop RMS değeri kullanıldı. 64 ve 32 birimli iki gizli katman, ReLU ve doğrusal çıkış ile log(1+10×hata) ve paketler arasındaki puan farkları öğrenildi. Kayıp Smooth L1, AdamW, 30 tur, tohum 1100. Referans hız, konum, zaman ve seyir numarası model girdisi olamaz. Seçim için bir pencerenin tamamı gerekir. Anlık tetiklemede kullanılamaz.

10–11 geliştirme seyirlerinde ilk pakete göre ortalama hata %39,61 azaldı. En düşük yatay hızı seçen basit kural %42,91 ile daha iyiydi. 01–05 daha önce görülmüştü. Orada ortalama azalma %26,94. Önceki GRU'nun 142 ortak istekteki %0,57 kötüleşme bulgusu geçerlidir. Yeni deney farklı bir soruyu yanıtlar.

### Son kontrol

12–13 numaralı seyirler indirilmeden önce model ve protokol sabitlendi. Bu, aynı teknenin iki yeni seyriyle yerel doğrulamadır. Kaynağın val bölümünü kullandık. Haricî denetçi veya üçüncü bir tekne yok.

| Yöntem | Ortalama hata | İlk pakete göre azalma |
|---|---:|---:|
| İlk paket | 0,07451 | — |
| Son paket | 0,06615 | %11,21 |
| En az açısal hareket | 0,06461 | %13,29 |
| Yatay medyana en yakın | 0,05767 | %22,59 |
| En düşük yatay hız | 0,05291 | %28,99 |
| Doğrusal model | 0,05407 | %27,43 |
| STABIL kalite ağı | **0,05224** | **%29,88** |

816 paket ve 182 istek. Her iki seyirde de eksik istek yok. Seyir 12'de 56 istek için %26,44, seyir 13'te 126 istek için %31,09 azalma var. İlk pakete göre 104 daha iyi, 39 eşit, 39 daha kötü. Seçilen paketin yaşı karar anında ortalama 419 ms. Güncelliğin öncelikli olduğu bir görevde bu bedel kabul edilemeyebilir. Ölçümün fiziksel doğruluğu değişmiyor. Amaç arşive alınan örneklerin hatasını azaltmak.

Beş istekli dairesel bloklarla her seyir içinde 5.000 kez eşleşmiş yeniden örneklemede azalma için yaklaşık %95 aralık %22,18–%37,43. En güçlü basit kurala göre azalma %1,26, aralık −%5,6 ile +%8,0. Ağın bu kurala karşı üstünlüğü kesinleşmedi. Seçim hız dağılımını değiştirebilir. Başka araçlarda ya da aynı andaki hızın doğruluğu için garanti verilmez.

[Ham seçimler](evidence11/quality11-confirm-cpu-probes.json) · [İki seyir](evidence11/quality11-confirm-cpu.json) · [Önceki beş seyir](evidence11/quality11-prior-cpu.json) · [Geliştirme](evidence11/quality11-dev-cpu.json)

## 2. Tekneye uyum ve tamamlanmış hareket kontrolü

Sürekli kayıt açıkken ilk uygun hedef bloktan itibaren en fazla 900 ms ve 10 tamamlanmış blok incelenir. İlk 1,5 °/s ve altı RMS kaydı saklanır. Kayıt yoksa, zaman bozuksa veya sınır aşılırsa örnek önerilmez. İlk IMU karar verir. Diğer iki IMU aynı platformda en yakın 60 ms içindeki eşleşmeyi denetler. Aynı harekete baktıkları için bağımsız temel gerçek sayılmazlar.

| Kesit | İstek | GRU ön onayı / hatalı | Saklanan | IMU 2 ve 3'te sınır içinde |
|---|---:|---:|---:|---:|
| 01–05 | 173 | 0 / 0 | 20 | 18 ve 17 |
| 10–11 | 60 | 27 / 0 | 51 | 50 ve 51 |
| 12–13 | 182 | 76 / 3 | 146 | 141 ve 136 |

Önceki beş seyirdeki 21 nominal fırsattan biri, gerçek zaman damgasına göre 900 ms dışında kaldı. Yeni iki seyirde 36 istekte kayıt tutulmadı. Saklanan 146 örneğin 70'i GRU ön onayı bulunmayan isteklerdendi. Bunlar işlem bittikten sonra seçildi. 01–05 üzerinde önden onay verme sorunu sürüyor. Bu modun çalışması için sürekli kayıt şart. Canlı örnek kodu yalnız kartın IMU verisini işaretler, DVL bağlanmış gibi davranmaz.

[Arşiv 01–05](evidence11/archive11-prior.json) · [Arşiv 12–13](evidence11/archive11-confirm.json)

## 3. Hızlandırıcıya uygun yürütme

- Kalite ağının üç 1×1 evrişimi ve iki ReLU düğümü TI 11.0 derleyicisinde tek alt grafa aktarıldı. En fazla 16 paket farklı hücrelere yerleşir. Boş hücrelerin puanı seçime giremez. 96 kalibrasyon girdisinde eğitim seferlerinin katman uç değerleri de kullanıldı.
- TI x86 emülatöründe 182 istekte TIDL16, ONNX CPU ile aynı paketleri seçti. 816 puanın mutlak fark ortalaması 0,00004468. TIDL8'de 32 seçim değişti. Azalma %28,68'e geriledi. Birinci aday TIDL16.
- Ayrı bir deneyde eski öğrenci ağının 4×4 girişindeki tekrarlar, farklı isteklerin o ana kadarki geçmişleriyle değiştirildi. Mac CPU'da 3.286 seçim aynı kaldı ve çalışma 13.397 çağrıdan 842 çağrıya indi. Toplu işleme, geçmiş kayıtların yeniden değerlendirilmesine uygundur. Tek canlı istek için bu kazanç beklenmez.
- Öğrenci ağının emülatördeki TIDL16 seçimleri CPU'dan 33 yerde farklıydı. En yakın iki seçeneğin maliyet farkı geçmiş ölçeğin %1'i içindeyse ilgili karşılaştırma CPU'da yinelendi. 13.402 pencerenin 1.940'ı tekrar kontrol edildi ve fark 3 isteğe düştü. Bu ek yöntem geliştirmede görülen eski kayıtlar üzerinde sınandı. TIDL8'de 634 fark var. Birincil GRU'nun resmî puanı bu deneye bağlı değildir.

[Karşılaştırma](evidence11/summary.json) · [CPU ölçümü](evidence11/bench11-student-cpu.json) · [TIDL16 seçimleri](evidence11/emulated-tidl16.json)

### Çalıştırma

Takım klasöründe, sistemde NumPy ve ONNX Runtime kurulu iken aşağıdaki komutlar internetsiz çalışır.

```bash
python3 -B -m unittest discover -s tests
python3 -B -m training.score11 confirm
python3 -B -m training.archive11 prior dev confirm
python3 -B -m training.bench11 quality cpu
python3 -B -m training.bench11 student cpu
python3 -B -m training.panel11
```

Yeniden eğitim için training/requirements.txt ortamında sırasıyla `python3 -B -m training.fetch11 fit`, `python3 -B -m training.fit11`, `python3 -B -m training.cal11` çalışır. Ham veriden kontrol kesitlerini kurmak için fetch11'i prior ve confirm ile de çalıştırın ve ardından `python3 -B -m training.buffers11 1 2 3 4 5 10 11 12 13` kullanın. Önceden kaydedilmiş dosya özetleri indirme sonrasında karşılaştırılır. Çalışmaları temiz bir kopyada yapın.

TI derlemesi yerel bahrirota-tidl:11.0 x86 ortamını gerektirir. `bash training/ti11.sh prior dev confirm` ve ardından `python3 -B -m training.score11 confirm --emulate` ile karşılaştırın. Öğrenci ağı için önceki TI dosyalarıyla `bash training/sim_student11.sh` kullanılabilir. Üretici ortamı, derlenmiş ikililer ve ham konum kayıtları GitHub paketinde bulunmaz.

O1-05 üzerindeki V1.0 kayıtları tarihsel kanıttır. V1.1'in yeni donanım sonuçları henüz yok. Emülatör ve masaüstü süreleri kart performansı olarak yorumlanamaz.
