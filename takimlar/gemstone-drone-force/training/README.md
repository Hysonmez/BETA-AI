# training/

Eğitim kartta yapılmaz (Mac ya da Linux, Python 3.12; paketler `gereksinimler.txt`). TIDL derlemesi x86_64 Linux'ta
yapılır. Eğitim verisi bu klasörde değildir.

| Betik | İş |
|---|---|
| `veri.py` | `.phr` (IMU) ve `.cmd.csv` (gaz komutu) kayıtlarını okur, sabit gaz adımlarından 1 s pencereler keser, etiketi dosya adından alır. `python veri.py <klasör>` kayıt başına özet basar (gaz adımı başına pencere sayısı ve baskın frekans; IMU ile gaz kaydının hizasını denetler). |
| `egit.py` | Test kayıtlarını bütün olarak ayırır, eğitim kayıtları içinde gruplu 5 katlı çapraz doğrulama yapar (CNN ve GBT), son CNN'i eğitir, ONNX FP32 ve INT8 yazar, `test-seti/` ve `model/model.json` üretir. |
| `tidl_derle.py` | `model/prop_cnn.onnx`'u TIDL 11.0 ile AM67A C7x/MMA için derler (`model/tidl/`), sonra derlenmiş modeli x86 öykünmesinde CPU sonucuyla karşılaştırır. |
| `test_kayitlari.txt` | Test için ayrılan kayıtların adları. |

Etiketler: `saglam`, `siyah` -> sağlam; `kesik5`, `kesik10`, `bant`, `yipranmis`, `gevsek` -> arızalı;
`pervanesiz` modele girmez.

Örnek:

```bash
python -I training/egit.py --veri <kayit_klasoru> --test-listesi training/test_kayitlari.txt \
    --etiket "X500 v2" --takim . --rapor rapor/x500_v2.json
docker run --rm --platform linux/amd64 -v "$PWD":/work <tidl-11.0.6-imaji> python3 /work/training/tidl_derle.py \
    --model /work/model/prop_cnn.onnx --kalibrasyon /work/rapor/x500_v2_kalibrasyon.npy --cikis /work/model/tidl
```
