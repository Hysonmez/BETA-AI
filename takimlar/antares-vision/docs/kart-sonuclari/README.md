# Kart sonuçları

T3 Gemstone O1. `sonuc.json`, `ozet.csv` ve görseller fiziksel karttaki koşudan (19 Aralık 2026); diğer loglar uzaktan erişim kartından (18 Aralık 2026). Özet tablolar ana [README](../../README.md) içindedir.

| Dosya | İçerik |
|---|---|
| `sonuc.json`, `ozet.csv` | `olcum/calistir.py` çıktısı (50 görüntü, internet kapalı) |
| `calistirma.log` | Aynı koşunun logu: `TIDLExecutionProvider`, 190/190 düğüm hızlandırıcıda |
| `model-testi.log` | Tek karoda TIDL ve CPU süresi ile bulunan kutular |
| `cpu-tidl-4goruntu.txt` | 4 görüntüde (temiz-1, hafif-1, orta-1, yogun-1) uçtan uca TIDL ve CPU |
| `temiz-1.jpg`, `hafif-1.jpg`, `yogun-1.jpg`, `insansiz-1.jpg` | Örnek çıktılar; soldan sağa ham, uyarlamalı iyileştirme, birleşim |

`model-testi.log` içindeki `ac.py` ve `karsilastir.py` yardımcı test betikleridir, repoda değildir; kart kontrolü için
kullanılan hazır model TI model zoo'dandır.

Örnekler doğru sonuçları da hataları da gösterir: `yogun-1` görüntüsünde 3 insandan ham kipte 2'si bulunur,
`temiz-1` görüntüsünde 5 etiketli insan varken 7 kutu çizilir.

Görüntüler HERIDAL (IPSAR, FESB Split), CC BY 3.0. Değişiklikler: sentetik sis, küçültme, çizilen kutular.
