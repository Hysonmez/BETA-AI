# Gagahertz

T3 Gemstone O1 (TI AM67A) üzerinde, 5 saniyelik ses pencerelerinden **kuş türü tespiti**: Türkiye'de
yaygın 50 tür + "kuş yok" (`kus_yok`). Karta giden model küçük bir CNN'dir (öğrenci); 8-bit TIDL ile
C7x/MMA hızlandırıcısında çalışır. Google Perch v2 yalnız PC'de öğretmen olarak kullanılır.

## Problem ve kullanım senaryosu

Sahaya bırakılan bir cihazın mikrofondan gelen sesi buluta göndermeden işleyip hangi kuş türlerinin
öttüğünü raporlaması (biyoçeşitlilik izleme). Her 5 sn pencere için 51 sınıfın olasılıkları üretilir.
Bu teslimde girdi kayıtlı WAV dosyalarıdır; canlı mikrofon, pil ve iletişim kapsam dışıdır.
Tür listesi GBIF Türkiye gözlem sayısına göre en yaygın türlerden seçildi ([ayrıntı](training/README.md#veri)).

## Donanım düzeneği

T3 Gemstone O1 (AM67A: 4× Cortex-A53 1,4 GHz, 2× C7x/MMA, toplam 4 TOPS 8-bit, 4 GB RAM).
Log-mel CPU'da (numpy), CNN hızlandırıcıda (onnxruntime `TIDLExecutionProvider`). TIDL yoksa CPU'ya
düşülür ve bu yazılır. **Kart üstünde henüz çalıştırılmadı:** aşağıdaki tüm sayılar PC'dendir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.
Kartta ek Python paketi gerekmez (`requirements.txt` bilerek boş; numpy ve TIDL'li onnxruntime
referans imajda hazır). `kurulum.sh` `model/ogrenci-tidl.tar`'ı açar; `degerlendir.sh`
`src/degerlendir.py`'yi çalıştırır (internetsiz; PC'de 403 örnek ~8 sn).

```bash
# Repo kök dizininden
python3 olcum/kontrol.py --takim gagahertz
sudo python3 olcum/calistir.py --takim gagahertz
```

### Eğitim (yalnız PC/GPU)

Bağımlılıklar [training/requirements.txt](training/requirements.txt) (jüri kurmaz). Veri indirme
[training/README.md](training/README.md#veri), TIDL derleme [training/tidl/README.md](training/tidl/README.md).

```bash
cd takimlar/gagahertz
uv venv --python 3.12 ~/.cache/gagahertz/venv-egitim
VIRTUAL_ENV=~/.cache/gagahertz/venv-egitim uv pip install -r training/requirements.txt
py=~/.cache/gagahertz/venv-egitim/bin/python
$py training/ogretmen/modeli_hazirla.py                 # Perch v2 (öğretmen)
$py training/ogrenci/pencere_cikar.py                   # pencereler + log-mel + öğretmen logitleri (~1,5 sa, CPU)
$py training/ogrenci/egit.py --kanallar 96,192,384,768 --tohum 2 \
    --cikti ~/.cache/gagahertz/veri/ogrenci/genis-t2     # ~14 dk, RTX 3070
$py training/ogrenci/disa_aktar.py ~/.cache/gagahertz/veri/ogrenci/genis-t2/en_iyi.pt   # model/ogrenci.onnx
$py training/ogretmen/degerlendir_perch.py --test-seti test-seti --cikti /tmp/perch  # öğretmen referansı
```

## Model

- **Öğrenci (karta giden):** 64 mel × 250 kare log-mel (32 kHz, 20 ms adım, 150 Hz–15 kHz; saf numpy,
  [src/onisleme.py](src/onisleme.py)) → küçük CNN: Conv+BN+ReLU gövde, derinlik bazlı ayrık
  evrişim blokları (artık bağlantılı), global ortalama havuzlama, Linear (51). 1,47 milyon parametre,
  459 M MAC/pencere, ONNX 5,87 MB ([model/](model/README.md)). Yalnız TIDL'in desteklediği katmanlar
  (Conv, Relu, Add, GlobalAveragePool, Flatten, Gemm); sabit giriş 1×1×64×250. Softmax CPU'da.
- **Öğretmen (yalnız PC):** Google Perch v2 CPU (EfficientNet-B3 tabanlı, 14 795 sınıf, Apache 2.0).
  [Model kartı](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1) · [Makale](https://arxiv.org/html/2508.04665)
- **Eğitim:** takım tarafından sıfırdan. 6.185 eğitim kaydından (Xeno-canto Türkiye + komşu ülkeler +
  Avrupa tamamlama, komşu ülke iNaturalist, kuş dışı sesler) 27.283 pencere; doğrulama 650 kayıt
  (3.282 pencere, kaydeden bazında ayrık). Kayıp = 0,5·CE(gerçek etiket) + 0,5·T²·KL(öğretmen ‖ öğrenci),
  T = 2; öğretmen hedefi softmax([Perch'ün 50 tür logiti, 0]/T). Artırım: mixup (güç alanında),
  zaman kaydırma, frekans eğimi (mikrofon farkı), SpecAugment. 40 dönem, AdamW, en iyi doğrulama
  AUC'si seçildi (test seti seçimde kullanılmadı). Ayrıntı: [training/README.md](training/README.md).
  Öğretmen hedefinde `kus_yok` logiti sabit 0'dır, çünkü Perch'te karşılığı yoktur ve sigmoid altında 0 = %50 olasılık
  demektir: hiçbir tür bu eşiği geçmiyorsa olasılık `kus_yok`'a kayar; T = 2 ise öğretmenin türler arası benzerlik
  bilgisini yumuşatarak öne çıkaran yaygın bir başlangıç değeridir. İkisi de ayrıca ayarlanmadı.
- **Başarım metriği:** makro ROC AUC (sınıf bazında bire-karşı-hepsi, ortalama; test setinde pozitifi
  olmayan sınıf atlanır). Eşikten bağımsızdır ve az örnekli sınıflara eşit ağırlık verir; izleme
  senaryosunda olasılık sıralaması önemlidir. Ek: top-1 doğruluk ve makro F1. Hepsi numpy
  ([src/metrikler.py](src/metrikler.py)).
- **Test verisi:** 403 adet 5 sn klip, 51 sınıf, iNaturalist Türkiye (330 kayıt, 141 gözlemci; hiçbiri
  eğitimde değil, gözlemcileri de eğitimden çıkarıldı). Biçim: `test-seti/girdi/*.wav` (32 kHz, mono,
  16-bit, 5 sn) + `etiketler.csv` (`dosya,sinif`) + `siniflar.txt`. Lisanslar ND hariç Creative Commons
  (çoğu CC-BY-NC). Ayrıntı ve seçim kuralları [test-seti/README.md](test-seti/README.md), atıflar
  [docs/veri-atiflari.csv](docs/veri-atiflari.csv).
- **Hızlandırıcı ve CPU:** log-mel + softmax CPU'da; CNN'in 49 düğümünün 49'u tek TIDL alt grafı
  olarak C7x/MMA'ya gider (8-bit, edgeai-tidl-tools 11_00_06_00, 102 kalibrasyon penceresi).
  Hızlandırıcı/kopyalama süreleri `get_TI_benchmark_data()` ile `sonuc.json`'a yazılır
  (`hizlandirici_ort_ms`, `tidl_kopyalama_ort_ms`); kartta ölçülmedi.

## Sonuçlar

Aynı test setinde (403 klip, iNaturalist Türkiye), 15 Aralık 2026. PC: Intel i7-11800H.
**Kart üstü ölçüm henüz yok**; kart sütunları doldurulacak.

| Model | Çalıştığı yer | Makro ROC AUC | Top-1 | Makro F1 | Gecikme/pencere (PC) | Gecikme (kart) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| (a) Perch v2, TensorFlow (öğretmen) | PC CPU, 4 iş parçacığı | 0,985 | 0,759 | 0,755 | 423 ms | ölçülmedi |
| (b) Öğrenci, ONNX float | PC CPU (onnxruntime) | 0,968 | 0,638 | 0,636 | 15,6 ms (log-mel 10,7 + CNN 4,9) | ölçülmedi |
| (c) Öğrenci, TIDL 8-bit | PC'de TIDL emülasyonu | 0,968 | 0,615 | 0,611 | — (emülasyon hızı anlamsız) | ölçülmedi |

- 8-bit nicemleme AUC'yi değiştirmiyor (fark < 0,001); top-1 0,638'den 0,615'e iniyor (tahminlerin %95'i float ile
  aynı). QAT uygulanmadı.
- Öğretmenin skoru iyimser olabilir: Perch v2 iNaturalist verisiyle de eğitildi; 2024 ve öncesi
  test kayıtlarını görmüş olabilir. Öğrenci bu kayıtların hiçbirini görmedi.
- Öğrenci doğrulama bölmesinde (Xeno-canto, kaydeden bazında ayrık) AUC 0,987, top-1 0,814;
  testte (telefon kayıtları, Türkiye) top-1 0,638: alan kayması belirgin.
- Az klipli türlerde metrikler gürültülüdür (ör. *Motacilla alba* 1, *Anas platyrhynchos* 2 klip). *Spilopelia senegalensis*
  ve *Pycnonotus xanthopygos* 10'ar klibin hiçbirinde ilk sırada bulunamadı; eğitimde en az kaydı olan türler
  arasındalar (19 ve 25). Tür bazında döküm: [docs/hata-analizi.md](docs/hata-analizi.md).
- Test seti 15 Aralık'ta temizlendi: iki algılayıcının konuşma bulduğu klipler ve aynı sesi farklı tür adıyla taşıyan
  kayıtlar çıkarıldı (427 → 403 klip). Kurallar model sonuçlarından bağımsızdır, ama skorları yükseltti: aynı
  8-bit model eski sette AUC 0,952, top-1 0,593 alıyordu.

### Damıtmanın katkısı (alfa karşılaştırması)

Kayıp = alfa·CE(gerçek etiket) + (1−alfa)·T²·KL(öğretmen). Her ayar 3 tohumla (0, 1, 2) eğitildi, diğer ayarlar aynı;
değerler ortalama ± standart sapma, float model, PC. Ayar yalnız doğrulamaya göre seçildi; test yalnız raporlanır.

| Alfa | Doğrulama AUC | Doğrulama top-1 | Doğrulama F1 | Test AUC | Test top-1 | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,0 (yalnız gerçek etiket) | 0,978 ± 0,002 | 0,768 ± 0,008 | 0,744 ± 0,009 | 0,935 ± 0,003 | 0,542 ± 0,013 | 0,520 ± 0,005 |
| **0,5 (ikisi; seçilen)** | 0,984 ± 0,000 | 0,800 ± 0,006 | 0,782 ± 0,007 | 0,961 ± 0,001 | 0,636 ± 0,016 | 0,634 ± 0,014 |
| 0,0 (yalnız öğretmen) | 0,981 ± 0,001 | 0,699 ± 0,009 | 0,728 ± 0,011 | 0,965 ± 0,005 | 0,634 ± 0,004 | 0,642 ± 0,015 |

Öğretmen, yalnız etiketle eğitime göre test AUC'sini 0,935'ten 0,961'e çıkarıyor. Testte alfa 0,0 ile 0,5
arasındaki fark küçük (3 tohumun sapması düzeyinde); seçim doğrulamaya göre yapıldığından 0,5 korundu.
Tablo `training/ogrenci/karsilastir.py` ile üretilir.

### Model genişliği

Aynı ayarlarla (alfa 0,5, 3 tohum) kanal sayısı iki katına çıkarıldı. Doğrulamadaki üç ölçüde de daha iyi olduğu için
geniş model seçildi; karta giden, doğrulama AUC'si en yüksek tohumdur (2). Testteki fark küçüktür.

| Kanallar | Parametre | MAC | Doğrulama AUC | Doğrulama top-1 | Doğrulama F1 | Test AUC | Test top-1 | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48-96-192-384 | 387 bin | 118 M | 0,984 ± 0,000 | 0,800 ± 0,006 | 0,782 ± 0,007 | 0,961 ± 0,001 | 0,636 ± 0,016 | 0,634 ± 0,014 |
| **96-192-384-768 (seçilen)** | 1,47 M | 459 M | 0,986 ± 0,001 | 0,817 ± 0,005 | 0,800 ± 0,004 | 0,966 ± 0,002 | 0,639 ± 0,006 | 0,636 ± 0,001 |

Alfa karşılaştırması dar modelle (48-96-192-384) yapıldı.

## Canlı demo

```bash
arecord -l                                                  # mikrofonu bul
python3 src/canli.py --cihaz plughw:1,0 --tarayici 8000     # http://localhost:8000
```

Son 5 sn her saniye yeniden sınıflanır; olasılık 0,5'in altındaysa "belirsiz" yazılır. `arecord` (alsa-utils) gerekir.
PC'de dahili mikrofonla, hoparlörden çalınan ve hiçbir sette olmayan 3 kayıtla denendi: bülbül (en çok %85) ve karatavuk
(%97) bulundu, saksağan bulunamadı ("belirsiz"). Kartta denenmedi.

## Demo videosu

Yarışma videosu için canlı USB mikrofon düzeneği ve fiziksel O1 testi planlanıyor.

## Bu yarışmadaki katkı

- Türkiye için açık lisanslı ses veri seti derlemesi (Xeno-canto + iNaturalist + GBIF; atıflı, kaydeden
  bazında ayrık bölme) ve iNaturalist Türkiye'den sızıntısız test seti.
- Perch v2'den küçük, TIDL uyumlu bir CNN'e bilgi damıtma; tamamen hızlandırıcıya inen 8-bit model.
- Kartta ek paket gerektirmeyen saf numpy ön işleme ve metrikler; eğitimle birebir aynı kod.

## Kullanılan yapay zekâ araçları

OpenAI Codex ilk prototipin kaynak kodu, Dockerfile ve Türkçe kullanım belgelerinin hazırlanmasında ve denenmesinde kullanıldı. Claude Code (Anthropic) öğretmen–öğrenci yapısına geçişte kodun yeniden düzenlenmesi, betiklerin yazılması ve denenmesinde kullanıldı.

## Takım ve lisans

- **Takım:** Gagahertz. GitHub fork sahibi `esat113`. Kaptan, üyeler ve danışman durumu başvuru öncesinde kesinleşecek.
- **Takım kodu:** [MIT](LICENSE).
- **Perch v2 ve TensorFlow (yalnız eğitimde, karta gitmez):** Apache 2.0. [Model lisansı](training/ogretmen/LICENSE-Perch) · [TensorFlow](https://github.com/tensorflow/tensorflow)
- **NumPy, SciPy ve SoundFile:** BSD 3-Clause. SoundFile'ın paketlediği libsndfile LGPL 2.1 veya sonraki sürümler. [NumPy](https://github.com/numpy/numpy) · [SciPy](https://github.com/scipy/scipy) · [SoundFile](https://github.com/bastibe/python-soundfile) · [libsndfile](https://github.com/libsndfile/libsndfile)
- **PyTorch (yalnız eğitim):** BSD 3-Clause. **ONNX, onnxruntime:** Apache 2.0 / MIT.
- **TI edgeai-tidl-tools (yalnız PC derleme, repoya girmez):** TI Text File License / BSD 3-Clause.
- **Ses verisi:** her kaydın kendi Creative Commons lisansı (CC0, CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-NC-SA;
  ND yok). Eğitim verisinin çoğu NC olduğundan öğrenci ağırlıkları ticari olmayan kullanım içindir.
  [Atıflar](docs/veri-atiflari.csv) · [Test seti kaynakları](test-seti/kaynaklar.csv)
