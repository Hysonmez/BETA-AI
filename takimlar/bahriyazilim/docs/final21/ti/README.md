# STABIL V2.1 · Geçiş ağının TIDL karşılaştırması

**Bu tablonun kaynağı x86-64 emülasyonudur.** İki hassasiyette de 10 işlemlik çekirdek tek TIDL alt grafiğine aktarıldı. Daha sonra yapılan [O1-11 deneyi](../../o111/README.md) bu sonuçlardan ayrı raporlanır. Kartta INT8 çıktıları aynı girdi için değişti. Kartta INT16 için sınırlı sayıda ham çıktı doğrulandı. Tam bir donanım hızlanması gösterilmedi.

## Sayısal karşılaştırma

Aynı 173 geçmişin her birinde ilk aday için tek çıkarım yaptık. Bunlar daha önce kullanılan H2OmniX / DMIAN 01–05 seyirlerinden iki saniyelik, 200 × 6 boyutlu pencereler. Her yöntem 16 ısınma çağrısından sonra aynı sırayla üç tur çalıştı. Üç turda da ilgili yöntemin çıktıları aynıydı. Örnek sayısı 173. Farklar aynı girdideki asıl ONNX CPU çıktısına göredir. Ölçülen fark, gerçekleşmiş tekne hareketinin tahmin hatasını göstermez.

| Yol | Hızda ortalama mutlak fark (°/s) | Hızda en büyük mutlak fark (°/s) | Olasılıkta ortalama mutlak fark | Olasılıkta en büyük mutlak fark |
|---|---:|---:|---:|---:|
| Bölünmüş CPU | 0,0000011 | 0,0000076 | <0,0000001 | 0,0000002 |
| TIDL 8 | 0,43159 | 3,73463 | 0,002015 | 0,044898 |
| TIDL 16 | 0,00646 | 0,15501 | 0,000052 | 0,001073 |

Küçük bir sapma bile karar eşiğinin yakınında farklı sonuç verebilir. Eşikler değiştirilmedi. Deney yalnız geçiş ağını kapsıyor. Tam STABIL akışında 173 görevin tüm adaylarını, diğer ağları veya çevrimiçi belleği TIDL ile çalıştırdığı iddia edilmiyor.

## Süre ve yürütme kanıtı

Ortam, ARM geliştirme bilgisayarında linux/amd64 Docker ile çalışan TI 11.0 x86 emülatörü ve ONNX Runtime 1.15.0. Oturumlar tek iş parçacığıyla ve tek geçmişle çalıştı. İlk iki sürede ham altı eksenden dört ağ çıktısına kadar tek çağrı ölçüldü. Son iki süre yalnız çekirdeğe gidiş ve dönüşü içeriyor. Bunlar emülatöre özgü süreler. Kart hızı veya hızlanma oranı olarak kullanılmamalı.

| Yol | Toplam ortanca (ms) | Toplam p95 (ms) | Çekirdek ortanca (ms) | Çekirdek p95 (ms) |
|---|---:|---:|---:|---:|
| [CPU](cpu/summary.json) | 0,0864 | 0,1049 | — | — |
| [Bölünmüş CPU](split/summary.json) | 0,0998 | 0,1233 | 0,0233 | 0,0307 |
| [TIDL 8](tidl8/summary.json) | 0,2384 | 0,2921 | 0,1546 | 0,1887 |
| [TIDL 16](tidl16/summary.json) | 5,6528 | 6,3428 | 5,5244 | 6,1259 |

Zamanlamadan ayrı beş çağrıda ONNX Runtime düğüm izini kontrol ettik. İki TIDL yolunda da beş `TIDL_0` çağrısının beşi `TIDLExecutionProvider` üzerinde görüldü. Bu iz yalnız çekirdeği kapsıyor. Sayısal ölçümün ham satırları [asıl CPU](cpu/raw.csv), [bölünmüş CPU](split/raw.csv), [8 bit](tidl8/raw.csv) ve [16 bit](tidl16/raw.csv) dosyalarında. [Özetler](hashes.json) bu derlemenin model, pencere ve ikili dosyalarını eşleştirir. Farklı bir derlemede araçların oluşturduğu ikili dosyaların birebir aynı özete sahip olması beklenmez.

## Dönüşüm ve sınırlar

1. [Geçiş ağının](../../../model/v20/transition.onnx) doğrudan ve sabit giriş boyutlu kopyasında TI 11.0 ayrıştırıcısı topolojik sıralama aşamasında durdu. Asıl ağın SHA-256 değeri doğrulandı.
2. [Dönüştürücü](../../../training/ti_final_build.py) ön işlem ve son işlemi asıl grafikten ayırıyor. Bunlar CPU’da kalıyor. İki MLP’nin ortak giriş kullanan ilk doğrusal katmanları alt alta, sonraki katmanları blok köşegen matrislere kopyalanıyor. Her katman 1 × 1 evrişim olarak ifade ediliyor. İki dalın ara değerleri karışmıyor. Ağırlıklar, özgün Sigmoid ve çarpma işlemleri korunuyor. Yeni eğitim yok.
3. DMIAN 06–09’dan toplam 96 geliştirme penceresi kullandık. Standart TI kalibrasyonunda 16 bit geçiş ağıyla CPU arasındaki hız farkı bu 96 pencerede ortalama mutlak 0,528 °/s çıktı. Kalibrasyon için her pencerenin 548 elemanlı özellik vektörünü en büyük mutlak değeri özgün Clip sınırı olan 6’ya ulaşacak şekilde ölçekledik. Bu yapay sınır örnekleriyle aynı geliştirme karşılaştırmasında fark 0,0061 °/s oldu. Bu yalnızca kalibrasyon deneyi. TI yapılandırması seçildikten sonra kullanılan 173 ölçüm girdisine bu ölçekleme uygulanmadı. [TI nicemleme açıklaması](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/quantization.md) ve [derleme seçenekleri](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/model_compilation.md).
4. [Ölçüm aracı](../../../training/ti_final_run.py) önce asıl modelle bölünmüş modelin CPU çıktılarının yakınlığını denetler. Hatalı dosya, eksik sağlayıcı veya başarısız profil doğrulamasında özet üretmez. X86 profilinin başarılı olması fiziksel donanım çalışmasını kanıtlamaz.

## Yeniden üretim

Takım klasöründen geliştirme makinesinde çalıştırın. DMIAN kaynak dosyaları için [kayıt hazırlığı](../../../training/compile_final21.py) ve [kaynak okuyucusu](../../../training/fit_high17.py) geçerlidir. `DMIAN` dizininde 6-imu1.npy ile 9-imu1.npy arasındaki dört arşiv olmalıdır. PyTorch, NumPy, ONNX ve ONNX Runtime ile yerel TI 11.0 Docker imajı gerekir. Çıktı dizinleri yeni olmalıdır. Ağ gerekmiyor. TI ikili dosyaları ekip kaynak paketinin dışındadır.

```sh
set -eu
python3 -B -m training.compile_final21 --prepare "$DMIAN" --out run/ti-source
python3 -B -m training.ti_final_build prepare run/ti-source/cal.npy run/ti-build
for bits in 8 16
do
  docker run --rm --network none --platform linux/amd64 -v "$PWD/run/ti-build:/work" -w /work bahrirota-tidl:11.0 python3 -B build.py compile "$bits"
done
python3 -B -m training.ti_final_build package run/ti-build run/ti-kit
mkdir run/ti-x86
for mode in cpu split tidl8 tidl16
do
  docker run --rm --network none --platform linux/amd64 -v "$PWD/run/ti-kit:/work:ro" -v "$PWD/run/ti-x86:/out" -w /out bahrirota-tidl:11.0 python3 -B /work/ti_final_run.py "$mode" "/out/$mode" --environment emulation --repeats 3
done
```

Yetkili bir O1 oturumunda TI uyumlu ONNX Runtime ve NumPy hazır olduğunda `ti-kit` dizinini kullanın. Geçici bellek ayırma için yazılabilir bir çalışma dizini gerekir. Her sağlayıcı ayrı işlemde çalışır. Kaydedilen mimari adı donanım kimliğini kanıtlamaz. Kart modeli ve oturum bilgisi ayrıca kontrol edilmelidir.

```sh
set -eu
for mode in cpu split tidl8 tidl16
do
  python3 -B ti-kit/ti_final_run.py "$mode" "run/o1/$mode" --environment o1 --repeats 5
done
```
