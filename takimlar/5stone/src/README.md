# src/

| Dosya | İşi |
|---|---|
| `canli.py` | Kameradan canlı gösterim: maske, iniş noktası, FPS; isteğe bağlı kayıt |
| `fotograf.py` | Bir klasördeki hazır fotoğrafları sırayla işler; sonuç resmi, tablo ve video yazar |
| `degerlendir.py` | `test-seti/` üzerinde ölçüm, `sonuc.json` |
| `cikarim.py` | Modeli çalıştırır; `model/artifacts` varsa TIDL hızlandırıcısı (denenmedi), yoksa CPU |
| `inis.py` | Maskeden iniş noktası seçimi ve çizim |
| `kisitla.py` | Kart yokken süreci 4 çekirdek ve 4 GB belleğe sınırlar |
| `ortak.py` | Sınıflar, ön işleme, metrikler |
