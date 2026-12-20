# Veri ve eğitim

Eğitim, kalibrasyon ve test görüntülerini fiziksel makara, numune veya çekim oturumu bazında ayırın. Klasörlerde `temiz` ve `kusurlu` sınıflarını kullanın. Gerçek verinin lisansını ve toplama koşullarını kaydedin. `path,label,group,split` sütunlu CSV için `python training/prepare_splits.py manifest.csv /veri/ayrilmis` kullanın. Araç fiziksel grup ve dosya tekrarlarını kümeler arasında denetler.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r training/requirements.txt
python training/train_baseline.py --train /veri/egitim/goruntuler --output /veri/model
```

`--train` olmadan sentetik eğitim örnekleri deterministik olarak üretilir. `--generate-demo-test test-seti` ayrı sentetik test kümesini yeniden üretir. Etiketli test kümesini model ayarlarını seçmek için kullanmayın.

TIDL artefaktlarını J722S ile eşleşen TI Edge AI 11.0 derleme araçlarına sahip **x86_64 Linux** sisteminde hazırlayın. TI’nin `TIDLCompilationProvider` sağlayıcısını kullanan ortamı açın:

```bash
python training/compile_tidl.py --model model/baseline.onnx --calibration /veri/kalibrasyon \
  --artifacts model/tidl
```

ONNX ve artefaktları Gemstone’a aktarın. Kartta Edge AI ortamı yüklenmişken `YOUTHX_BACKEND=tidl ./degerlendir.sh` ile çalıştırın. TIDL ortamı veya artefaktı eksikse komut hata verir. Bu yol için fiziksel ölçüm ve TIDL derlemesi henüz yapılmadı.

[TI derleyici ve kart gereksinimleri](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/faq.md).

## Okuldan gelen telefon fotoğrafları

Ekip arşivindeki **Veriyi indir** seçeneği fotoğrafları ve tüm kutuları bir JSONL dosyasında verir. İçe aktarma aracı fiziksel kumaş kodlarını korur, fotoğrafları eğitim klasörlerine çıkarır ve kutuları `kusurlar.jsonl` dosyasında saklar.

```bash
python3 training/import_school.py ~/Downloads/youthx-numuneler.jsonl runs/okul-01
python3 training/train_baseline.py --train runs/okul-01/egitim/goruntuler --output runs/okul-01-model
```

Farklı fiziksel kumaşları ayırmak için içe aktarırken `--test-group K03` veya `--calibration-group K04` kullanın. Telefon görüntüleri ilk eğitimi destekler. Canlı başarıyı bağımsız Gemstone kamera görüntüleriyle ölçün.

## Canlı önizlemenin kumaş ve kusur referansları

Fotoğrafları Gemstone üzerindeki `./scripts/onizle.sh` penceresinden etiketleyin. Kumaş yüzeyi için temiz parça ve boş/yabancı yüzeyi farklı konumlarda çekin. Kusurlu parçada kusurun çevresinde dar bir kutu seçin. Bilinen yağ lekesini `Yağ lekesi` olarak, nedeni belirsiz lekeyi `Kir / renk lekesi` veya `Diğer kusur` olarak kaydedin. Yüzey referansı görüntüdeki baskın alanı, kusur referansı seçilen kutuyu kullanır.

Referansları ve değerlendirme karelerini ayrı dizinlere kaydedin. İki dizin için farklı fiziksel makara veya parça kimlikleri kullanın.

```bash
./scripts/onizle.sh --sample-dir runs/inspection-photos
./scripts/onizle.sh --sample-dir runs/inspection-test
python3 training/evaluate_inspection.py --references runs/inspection-photos \
  --test runs/inspection-test --output runs/inspection-report.json
```

Değerlendirme yabancı yüzey reddini, temiz kumaştaki yanlış alarmları ve kusur türü başına sonuçları raporlar. Bir kusurun yerinin bulunması için çizilen kutuyla örtüşme oranı en az 0,50 olmalıdır. Tek kusur etiketli her test fotoğrafında yalnız etiketlenen kutu yer ve tür ölçümüne katılır. Araç iki sette ortak kimlik veya birebir aynı görüntü bulursa ölçümü durdurur.

Sentetik örnekleri, kutulu örnek görüntüyü ve ayrı test raporunu üretin:

```bash
python3 training/inspection_demo.py --output runs/inspection-demo
```

Sentetik üretici NumPy ile görüntüleri, Pillow ile `preview.png` görselini oluşturur. Canlı uygulama gerçek kamera referanslarını kullanır. Yarışma ölçümü için gerçek kumaşı farklı makaralar, ışık ve kusur biçimleriyle ayrıca değerlendirin.
