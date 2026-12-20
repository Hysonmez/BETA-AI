# model/

| Dosya | Açıklama |
|---|---|
| `model_6s.joblib` | Önümüzdeki 6 saatteki en düşük sıcaklığı tahmin eden iki model (medyan `p50` ve alt %10'luk dilim `p10`) |
| `model_12s.joblib` | Aynısı, 12 saat için |
| `metrikler.json` | Test döneminin tamamında (8.460 saat) ölçülen hata, "sıcaklık değişmez" varsayımıyla karşılaştırmalı |

Modeller scikit-learn 1.5.2 `HistGradientBoostingRegressor` (nicel kayıp) nesneleridir ve `training/egit.py` ile üretilir. Dosyalar küçüktür (toplam ~4 MB), bu yüzden HuggingFace/Kaggle yerine repodadır. `kurulum.sh`, kartta yüklenemezlerse yeniden eğitir.
