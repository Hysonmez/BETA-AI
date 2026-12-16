# Kaynak kod (kartta çalışan)

Yalnız Python standart kütüphanesi + numpy + sistemdeki onnxruntime (TIDL'li). Eğitimde de aynı
dosyalar kullanılır; ön işleme kartla eğitim arasında birebir aynıdır.

- `onisleme.py`: WAV okuma (`wave`), 5 sn'ye doldurma/kırpma, saf numpy log-mel
  (32 kHz, NFFT 1024, adım 640 = 20 ms, 64 mel bandı 150 Hz–15 kHz → 64×250) ve öğrenci girdisi
  (`ozellik`: tepeden 18 log birimi aşağısı kırpılır, pencere ortalaması çıkarılır → kazançtan bağımsız).
- `degerlendir.py`: test setini öğrenci modeliyle çalıştırır, `sonuc.json` ve `tahminler.csv` yazar.
  Varsayılan `CPUExecutionProvider`'dır; `--saglayici tidl` hızlandırıcıyı (`TIDLExecutionProvider`, C7x/MMA, 8-bit)
  açar. TIDL derlemesi kartta yanlış sonuç verdiği için varsayılan değildir ([README](../README.md#tidl-bulgusu)).
  Gecikme = log-mel (CPU) + çıkarım + softmax; ayrı ayrı `ek_metrikler`'de.
- `canli.py`: mikrofondan canlı demo (terminal + isteğe bağlı web sayfası); değerlendirmede kullanılmaz.
- `metrikler.py`: makro ROC AUC (pozitifi olmayan sınıf atlanır), top-1 doğruluk, makro F1; numpy.

Öğretmen (Perch v2) kodu karta gitmez: [training/ogretmen/](../training/ogretmen/).
