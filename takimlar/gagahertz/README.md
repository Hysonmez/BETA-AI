# Gagahertz

Google Perch v2 ile kuş seslerini çevrimdışı sınıflandıran Edge AI prototipi. Bir MP3, WAV veya FLAC dosyasını 5 saniyelik pencerelerle işler ve her pencere için en yüksek skorlu üç tahmini terminale yazar.

## Problem ve kullanım senaryosu

Amaç, kuş çağrılarını sahadaki bir cihazda işleyip tür tahmini üretmek. Bu sürüm kayıtlı sesle çalışır. Skorlar modelin sınıflar arasındaki softmax skorlarıdır. Çıktı, kuş türlerinin yanı sıra modelin genel ses sınıflarını da içerebilir.

## Donanım düzeneği

Hedef cihaz T3 Gemstone O1. İlk sürüm, PC ve O1 üzerinde dosyadan CPU çıkarımı için hazırlanmıştır. Canlı USB mikrofon akışı ve kart üzerindeki performans ölçümü bekliyor.

## Kurulum ve çalıştırma

### Linux PC'de Python ile

Aşağıdaki komutları Linux'ta repo kök dizininden çalıştırın. x86-64 ve ARM64 için Python paketleri ayrı seçilir. PC kurulumu Python 3.10 ile doğrulandı. Kurulum, bağımlılıkları ve yaklaşık 380 MB'lık model arşivini indirir. Çıkarım için yerel ses dosyası ve model yeterlidir.

```bash
cd takimlar/gagahertz
gagahertz_venv="${XDG_CACHE_HOME:-$HOME/.cache}/gagahertz/venv"
mkdir -p "$(dirname "$gagahertz_venv")"
python3 -m venv "$gagahertz_venv"
"$gagahertz_venv/bin/python" -m pip install -r requirements.txt
"$gagahertz_venv/bin/python" src/modeli_hazirla.py
"$gagahertz_venv/bin/python" src/perch.py test-seti/girdi/gece-kusu-xc1008591.mp3
```

Kendi kaydınızı denemek için son komuttaki MP3 yolunu kendi dosyanızın yoluyla değiştirin. Model kurulum betiği arşivin SHA256 özetini [model/indir.txt](model/indir.txt) üzerinden doğrular. Modeller varsayılan olarak kullanıcı önbelleğinde tutulur. Elinizde özgün model arşivi varsa `src/modeli_hazirla.py --arsiv /yol/perch-v2-cpu-1.tar.gz` ile kullanabilirsiniz.

### Docker ile

Takım klasöründeyken PC imajını oluşturup deneme kaydını çalıştırın:

```bash
docker buildx build --platform linux/amd64 --load --provenance=false -t gagahertz-perch:pc .
docker run --rm --pull=never --network none \
  --mount "type=bind,source=$PWD/test-seti/girdi/gece-kusu-xc1008591.mp3,target=/input/ses.mp3,readonly" \
  gagahertz-perch:pc /input/ses.mp3
```

Gemstone O1 için ARM64 imajı oluşturun. x86-64 bilgisayarda Docker Buildx'in ARM64 desteği gerekir. Model ağırlıkları imajın içine derleme aşamasında alınır.

```bash
docker buildx build --platform linux/arm64 --load --provenance=false -t gagahertz-perch:arm64 .
docker save gagahertz-perch:arm64 | gzip -1 > "$HOME/gagahertz-perch-arm64.tar.gz"
```

Arşivi ve ses dosyasını karta kopyalayın. Docker kurulu kartta `docker load -i gagahertz-perch-arm64.tar.gz` komutuyla yükleyin. Ardından yukarıdaki `docker run` komutunda `gagahertz-perch:arm64` etiketini ve karttaki ses dosyasının tam yolunu kullanın.

### Jüri betiğiyle

Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0. Repo kök dizininden:

```bash
python3 olcum/kontrol.py --takim gagahertz
sudo python3 olcum/calistir.py --takim gagahertz
```

Jüri betiği, kurulumda model arşivini indirip doğrular ve `kurulum.sh` ile açar. İnternetsiz değerlendirmede `degerlendir.sh` sonucu `$CIKTI_DIZINI/sonuc.json` dosyasına, pencere tahminlerini `tahminler.json` dosyasına yazar. Bu yol doğrudan Python kullanır.

## Model

- **Mimari ve giriş:** EfficientNet-B3 tabanlı Perch v2. 32 kHz mono sesin 5 saniyelik bölümleri modele verilir. Gerektiğinde ses yeniden örneklenir. Son kısa pencere sıfırla doldurulur.
- **Model biçimi ve kaynağı:** TensorFlow SavedModel. Google Perch v2 CPU varyantı, sürüm 1, Apache 2.0. [Kaggle model kartı](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1) · [Makale](https://arxiv.org/html/2508.04665)
- **Başarım metriği:** Pencere başına ilk tahmin doğruluğu. Doğru tür ilk sıradaysa pencere doğru sayılır. Gecikme ölçümü tek pencere için model çağrısını kapsar.
- **Eğitim verisi ve süreci:** Google’ın önceden eğitilmiş modeli hazır ağırlıklarıyla kullanılıyor. Takım bu sürümde eğitim veya ince ayar yapmadı. [Modelin eğitim verileri](https://arxiv.org/html/2508.04665)
- **Test verisi:** 10 saniyelik etiketli CC0 deneme kaydı. Dosya biçimi, kaynak ve testin kapsamı [test seti belgesinde](test-seti/README.md) açıklanır.
- **Hızlandırıcı ve CPU:** Ses hazırlama ve tüm model çıkarımı CPU’da. TIDL çalışması için kartta model dönüşümü ve ölçüm gerekiyor.

## Sonuçlar

PC'de `olcum/calistir.py` çalışması `basarili` döndü. Tek çobanaldatan kaydının iki penceresi de doğru sınıflandırıldı. Pencere başına ortalama model çağrısı 760 ms sürdü. Bu çalışmada ilk çağrının başlangıç maliyeti ölçüme dahil. Bağımsız saha doğruluğu ve gerçek O1 gecikmesi için daha geniş veri ve fiziksel kart testi gerekir.

## Demo videosu

Yarışma videosu için canlı USB mikrofon düzeneği ve fiziksel O1 testi planlanıyor.

## Bu yarışmadaki katkı

Perch v2 modelinin çevrimdışı ses dosyası uygulaması, ARM64 dağıtımı ve jürinin betiğiyle çalışan ses testi bu proje için hazırlandı.

## Kullanılan yapay zekâ araçları

OpenAI Codex kaynak kodu, Dockerfile ve Türkçe kullanım belgelerinin hazırlanmasında ve prototipin denenmesinde kullanıldı.

## Takım ve lisans

- **Takım:** Gagahertz. GitHub fork sahibi `esat113`. Kaptan, üyeler ve danışman durumu başvuru öncesinde kesinleşecek.
- **Takım kodu:** [MIT](LICENSE).
- **Perch v2 ve TensorFlow:** Apache 2.0. [Model lisansı](model/LICENSE-Perch) · [TensorFlow](https://github.com/tensorflow/tensorflow)
- **NumPy, SciPy ve SoundFile:** BSD 3-Clause. SoundFile'ın paketlediği libsndfile LGPL 2.1 veya sonraki sürümler. [NumPy](https://github.com/numpy/numpy) · [SciPy](https://github.com/scipy/scipy) · [SoundFile](https://github.com/bastibe/python-soundfile) · [libsndfile](https://github.com/libsndfile/libsndfile)
- **Deneme kaydı:** CC0. [Test seti kaynak bilgileri](test-seti/README.md)
