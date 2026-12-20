# Ölçüm kayıtları

| Dosya | İçerik |
|---|---|
| `kart_test_seti.json` | Resmî değerlendirme komutunun kart çıktısı, INT8, 85 test karesi |
| `kart_hiz.json` | `src/olc.py --saniye 40 --esik 0.4`, önceki iki modelli sürümde tek test karesiyle C7x ve CPU süreleri |
| `fp32.json` | Dizüstünde FP32 sonuçlar. `val` 400 doğrulama karesi, `test` 85 test karesi. AP50 ve %95 aralıkları (1.000 bootstrap), aydınlatmalı ve aydınlatmasız fark, ışığın 1/4 ve 1/16'ya indirildiği ölçümler, eşik başına kesinlik ve duyarlılık, hedef boyuna göre duyarlılık, eğitilmemiş hazır TI modelinin sonuçları |

`fp32.json` içinde `ana` yalnız algılayıcı eğitiminin, `ortak` birleşim öncesi ortak eğitimin ağırlıklarıdır. `ham` aydınlatmasız, `iyi` aydınlatılmış girdidir. Boy aralıkları 640 piksellik karede piksel cinsindendir. Her değer `[oran, hedef sayısı]` biçimindedir.

Önceki sürümde canlı kamera hızı 40 saniyelik koşuda `src/demo_live.py` çıktısındaki saniyelik kare sayılarından ölçüldü. Algılayıcı iki çekirdekte iki oturumla ortalama 28,0 FPS, kameradan gösterime gecikme 114 ms. Tek oturumla 22,0 FPS ve 98 ms. Yayın izlenmiyordu.

Birleşik modelin canlı ölçümü için kartta `sudo bash -c "source /opt/t3-edgeai-env >/dev/null && PUHU_SAYAC=1 python3 -Bu src/demo_live.py"` çalıştırıldı. [924 karelik sayaç kaydı](canli.log) her çıktı için son bir saniyedeki kare sayısını ve gecikmeyi içerir. İlk 60 kare ısınma için gecikme ortalamasından çıkarıldı.

## Birleşik modelin kontrolü

`kart_test_seti.json` dosyasında ardışık ortalama 55,69 ms ölçüldü. Bunun 7,62 ms’si ön işleme, 38,47 ms’si birleşik model, 9,61 ms’si kutu çözümü ve NMS için harcandı. Yuvarlama nedeniyle toplam farklı görünebilir. Yüzde 95’lik gecikme 63,92 ms’dir.

Canlı ortalamayı takım dizininden yeniden hesaplamak için aşağıdaki komutu çalıştırın.

```bash
python3 - <<'PY'
from pathlib import Path
from statistics import mean

satirlar = Path("docs/olcumler/canli.log").read_text().splitlines()
sureler = [float(s.split("gecikme ")[1].split()[0]) for s in satirlar if "gecikme " in s]
print(len(sureler), "kare,", round(mean(sureler[60:]), 1), "ms")
PY
```

`kart_hiz.json` ve `fp32.json` önceki iki ağın kayıtlarıdır. [Deneylerin kapsamı](../deneyler.md) birleşik modelden ayrı verilmiştir.
