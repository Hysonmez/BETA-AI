# O1 CPU çıkarım kayıtları

Bu not `o1-sonuclar/2026-12-18-1126/oturum_ozet.json` ve `o1_dogrulama/o1_olcumu_inceleme.json` dosyalarını okur. Yeni ölçüm yapılmadı. TIDL hızlandırması yapılmış gibi yazılmaz.

## Kart izi

Kayıt hostname `o1-01`, model `T3 Gemstone O1 Obsidian`, makine `aarch64`, sistem Ubuntu 22.04.5 ve overlay `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` yazar. C7x DSP remoteproc çalışır görünür.

Aynı kayıt şunları eksik bırakır:

- `/opt/t3-edgeai-env` yok
- `t3-gem-o1-edgeai` paketi yok
- `TIDLExecutionProvider` yok
- `TIDLCompilationProvider` yok
- `libtivision_apps.so` kırık bağ

Bu yüzden 18 Aralık `o1-01` kaydında `o1_olcumu` false ve `tidl_aktif` false kalır. Bu CPU çıkarımı kart üzerinde koşmuş olsa da referans ortam eksik olduğu için resmi O1 ölçümü değildir. Referans ortamdaki jüri koşusu aşağıdaki 20 Aralık başlığındadır.

## 301 görüntü, CPU

Model özeti `a83b130f5a8a6d924443677f83c9f02dcc7f1b1151b33be21776d7303e35229d`. Eşik 0,50. IoU 0,50. Bu kutu F1'dir. Karar noktası Micro F1 değildir.

| Kayıt | Değer |
| --- | --- |
| Kart CPU kutu F1 | 0,99807 |
| Doğru / fazla / kaçan | 1295 / 3 / 2 |
| Kart tespit FPS | 2,65 |
| Kart uçtan uca FPS | 2,61 |
| Kart gecikme ortalama / p95 | 377,3 ms / 379,8 ms |
| Kart RAM | 127119360 bayt |
| Aynı oturumdaki PC kutu F1 | 0,99807 |
| Aynı oturumdaki PC tespit FPS | 77,6 |

Geliştirme makinesi README tablosundaki 23,6 FPS bu kart kaydı değildir. İki sayı birbirinin yerine yazılmaz.

## 20 Aralık jüri koşusu

`o1-02` kartında `/opt/t3-edgeai-env`, `t3-gem-o1-edgeai` 11.0-3, `arm-tidl-j722s` 11.0.0-2 ve `t3-onnxruntime` 1.15.0-3 kuruludur. Fork'tan `teslim/final` (`b3a3b94`) klonlandı. `sudo python3 olcum/calistir.py --takim dup4-t3-gemstone` internetsiz `degerlendir.sh` ile `basarili` verdi.

| Kayıt | Değer |
| --- | --- |
| Kutu F1 | 0,99884 |
| Doğru / fazla / kaçan | 1296 / 2 / 1 |
| FPS | 2,27 |
| Gecikme ortalama / p95 | 440,1 ms / 759,9 ms |
| RAM | 123617280 bayt |
| Kurulum / çalıştırma | 25,7 sn / 136,5 sn |

Çıkarım `CPUExecutionProvider` ile yapıldı. Bu koşunun `sonuc.json` dosyası `o1_olcumu` 0 yazdı; alan o sürümde sabitti. `feature/tam-hazirlik` dalında alan referans ortam izine bağlıdır. Kayıtlar `o1-sonuclar/2026-12-20-juri-tam/` altındadır, arşiv SHA256 `a1370c29a27ff9aa0c8ff156a4f1b0a62923aca21d53f1cb741c759d5f2255e7`.

## TIDL

TIDL derlemesi ve TIDL çıkarımı bu kayıtta yoktur. Sağlayıcı listesinde `CPUExecutionProvider` ve `AzureExecutionProvider` vardır. `TIDLExecutionProvider` listelenmediği için hızlandırma sonucu yazılmaz.
