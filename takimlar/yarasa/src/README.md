# src/

Kart üzerinde çalışan uygulama ve çıkarım kodu (teslim modeli: Faz3 CNN). Tamamı
numpy + `onnxruntime` (referans imajda TIDL'li sürüm) ile çalışır; internet gerekmez.

| Dosya | Görev |
|---|---|
| `okuyucu.py` | WAV ve ham `S24_LE` akış okuyucu; `kanal_sec` en yüksek enerjili kanalı seçer |
| `ozellik.py` | numpy ile log-mel (64×128), yeniden örnekleme, çerçeveleme |
| `dizi.py` | 180 mm kare dizide GCC-PHAT + SRP-PHAT azimut kestirimi (dört kanallı yol haritası) |
| `model.py` | ONNX Runtime sarmalayıcı: TIDL sağlayıcısı, `model/artifacts`, CPU geri düşüş |
| `canli.py` | Canlı `arecord`, FIFO (`--fifo`) veya dosyadan 1.5 s pencerelerle sınıf (dört kanal varsa azimut); 7 pencere oy yumuşatması; `--kaydet` ile WAV |
| `degerlendir.py` | `test-seti/` üzerinde değerlendirme; `sonuc.json` sözleşmesi |

TIDL sağlayıcısı seçenekleri ORT 1.15'in beklediği **sağlayıcı demeti** biçiminde
verilir; `session_config` yolu bu sürümde okunmuyor (kartta ölçüldü, 12 Aralık 2026).
TIDL açılamazsa `model.py` sessizce CPU'ya düşer ve `saglayici` alanında bunu
bildirir.

```bash
# canlı, TIDL (teslim kurulumu: tek INMP441, 2 kanal):
sudo su; source /opt/t3-edgeai-env
rm -f /tmp/yarasa.fifo && mkfifo /tmp/yarasa.fifo
arecord -q -D hw:0,0 -t raw -f S24_LE -r 16000 -c 2 - > /tmp/yarasa.fifo &
python3 src/canli.py --model model/model.onnx --kanal 2 --gercek-sr 15789 --fifo /tmp/yarasa.fifo

# dosyadan:
python3 src/canli.py --model model/model.onnx --kaynak kayit.wav
```

TIDL oturumu ile aynı süreçte `arecord` başlatmak akışı kilitliyor (kartta
ölçüldü); FIFO ayrı süreç çözümü. CPU yedeği: `YARASA_CPU=1`. Canlı çalışma için
kartta `kurulum/` adımlarıyla overlay ve `mcasp_poke` modülü kurulmuş olmalıdır;
jüri değerlendirmesi dosya tabanlı olduğu için bu gerekmez. Dört kanallı dizi ve
azimut, dört mikrofonlu overlay kurulduğunda `--kanal 4` ile kullanılır.
