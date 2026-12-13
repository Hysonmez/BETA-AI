# Gagahertz

Google Perch v2 ile kuş seslerini çevrimdışı sınıflandıran Edge AI prototipi. Bir MP3, WAV veya FLAC dosyasını 5 saniyelik pencerelerle işler ve her pencere için en yüksek skorlu üç tahmini terminale yazar.

## Problem ve kullanım senaryosu

Amaç, kuş çağrılarını sahadaki bir cihazda işleyip tür tahmini üretmek. Bu sürüm kayıtlı sesle çalışır. Skorlar modelin sınıflar arasındaki softmax skorlarıdır. Çıktı, kuş türlerinin yanı sıra modelin genel ses sınıflarını da içerebilir.

## Donanım düzeneği

Hedef cihaz T3 Gemstone O1. İlk sürüm, PC ve O1 üzerinde dosyadan CPU çıkarımı için hazırlanmıştır. Canlı USB mikrofon akışı ve kart üzerindeki performans ölçümü bekliyor.

## Kurulum ve çalıştırma

> **Geçiş aşaması.** Proje, Perch-only prototipten "öğretmen PC'de, öğrenci kartta" yapısına
> taşınıyor. Karta gidecek öğrenci modeli henüz yok; `degerlendir.sh` şu an bilerek hata verir.

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.
Kartta ek Python paketi gerekmez (`requirements.txt` bilerek boş; numpy ve TIDL'li onnxruntime
referans imajda hazır).

```bash
# Repo kök dizininden
python3 olcum/kontrol.py --takim gagahertz
sudo python3 olcum/calistir.py --takim gagahertz
```

### Öğretmen modeli (yalnız PC)

Perch v2 kodu [training/ogretmen/](training/ogretmen/README.md) altındadır ve karta gitmez.
Eğitim bağımlılıkları [training/requirements.txt](training/requirements.txt) içindedir.

```bash
cd takimlar/gagahertz
uv venv --python 3.12 ~/.cache/gagahertz/venv-egitim
VIRTUAL_ENV=~/.cache/gagahertz/venv-egitim uv pip install -r training/requirements.txt
py=~/.cache/gagahertz/venv-egitim/bin/python
$py training/ogretmen/modeli_hazirla.py
$py training/ogretmen/perch.py test-seti/girdi/inat1483152-0078.wav
```

## Model

- **Mimari ve giriş:** EfficientNet-B3 tabanlı Perch v2. 32 kHz mono sesin 5 saniyelik bölümleri modele verilir. Gerektiğinde ses yeniden örneklenir. Son kısa pencere sıfırla doldurulur.
- **Model biçimi ve kaynağı:** TensorFlow SavedModel. Google Perch v2 CPU varyantı, sürüm 1, Apache 2.0. [Kaggle model kartı](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1) · [Makale](https://arxiv.org/html/2508.04665)
- **Başarım metriği:** Pencere başına ilk tahmin doğruluğu. Doğru tür ilk sıradaysa pencere doğru sayılır. Gecikme ölçümü tek pencere için model çağrısını kapsar.
- **Eğitim verisi ve süreci:** Google’ın önceden eğitilmiş modeli hazır ağırlıklarıyla kullanılıyor. Takım bu sürümde eğitim veya ince ayar yapmadı. [Modelin eğitim verileri](https://arxiv.org/html/2508.04665)
- **Test verisi:** Biçim: `test-seti/girdi/*.wav` (32 kHz, mono, 16-bit, 5 sn) + `etiketler.csv` (`dosya,sinif`) + `siniflar.txt`. Şu an yalnızca uçtan uca sınama için tek bir CC0 kaydının iki klibi var. Gerçek test seti iNaturalist Türkiye kayıtlarından (ND hariç Creative Commons lisanslı, çoğu CC-BY-NC) hazırlanıyor; eğitim verisi Xeno-canto (Türkiye, komşular, Avrupa) ve komşu ülke iNaturalist kayıtlarıdır ([ayrıntılar](training/README.md#veri)). Ayrıntılar [test seti belgesinde](test-seti/README.md), atıflar [docs/veri-atiflari.csv](docs/veri-atiflari.csv) dosyasında.
- **Hızlandırıcı ve CPU:** Perch v2 yalnız PC'de öğretmen olarak kullanılacak. Karta gidecek öğrenci modeli (küçük CNN, ONNX → TIDL 8-bit) hazırlanıyor; kart üstü ölçüm henüz yok.

## Sonuçlar

Aşağıdaki sonuç eski, Perch-only prototipe aittir (commit da8f4dc); öğrenci modeliyle yenilenecek. PC'de `olcum/calistir.py` çalışması `basarili` döndü. Tek çobanaldatan kaydının iki penceresi de doğru sınıflandırıldı. Pencere başına ortalama model çağrısı 760 ms sürdü. Bu çalışmada ilk çağrının başlangıç maliyeti ölçüme dahil. Bağımsız saha doğruluğu ve gerçek O1 gecikmesi için daha geniş veri ve fiziksel kart testi gerekir.

## Demo videosu

Yarışma videosu için canlı USB mikrofon düzeneği ve fiziksel O1 testi planlanıyor.

## Bu yarışmadaki katkı

Perch v2 modelinin çevrimdışı ses dosyası uygulaması, ARM64 dağıtımı ve jürinin betiğiyle çalışan ses testi bu proje için hazırlandı.

## Kullanılan yapay zekâ araçları

OpenAI Codex ilk prototipin kaynak kodu, Dockerfile ve Türkçe kullanım belgelerinin hazırlanmasında ve denenmesinde kullanıldı. Claude Code (Anthropic) öğretmen–öğrenci yapısına geçişte kodun yeniden düzenlenmesi, betiklerin yazılması ve denenmesinde kullanıldı.

## Takım ve lisans

- **Takım:** Gagahertz. GitHub fork sahibi `esat113`. Kaptan, üyeler ve danışman durumu başvuru öncesinde kesinleşecek.
- **Takım kodu:** [MIT](LICENSE).
- **Perch v2 ve TensorFlow (yalnız eğitimde, karta gitmez):** Apache 2.0. [Model lisansı](training/ogretmen/LICENSE-Perch) · [TensorFlow](https://github.com/tensorflow/tensorflow)
- **NumPy, SciPy ve SoundFile:** BSD 3-Clause. SoundFile'ın paketlediği libsndfile LGPL 2.1 veya sonraki sürümler. [NumPy](https://github.com/numpy/numpy) · [SciPy](https://github.com/scipy/scipy) · [SoundFile](https://github.com/bastibe/python-soundfile) · [libsndfile](https://github.com/libsndfile/libsndfile)
- **Deneme kaydı:** CC0. [Test seti kaynak bilgileri](test-seti/README.md)
