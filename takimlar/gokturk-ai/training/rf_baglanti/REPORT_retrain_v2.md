# RF sağlık modeli: v1 + v2 ile yeniden eğitim

Bulguların tamamı Python simülasyonu için geçerlidir.

---

## Ne yapıldı

**Veri:**
- **v1:** Zamana bağlı senaryolar, 240 koşu. Önceki ayrım aynen korundu.
- **v2:** Konuma bağlı haberleşme simülasyonu, 90 koşu × 3 bağlantı.

**Ayrım:** Senaryoya göre tabakalı, koşu bazlı 60/20/20 (`results/retrain_v2/split_v2.json`).

**Girdi ve hedef:**
- Girdiler aynı 9 alıcı özniteliği.
- v2'nin hedefi `_ref_rf_label`. Referans sütunlar girdi olarak kullanılmadı.

**Hiperparametre seçimi:** Eski grid aynen kullanıldı, doğrulama macro-F1'e göre seçildi. Sonuç: **max_depth=15, min_samples_leaf=1, class_weight=None, 300 ağaç.**

**Karşılaştırma:** Eski model (yalnız v1) aynı test koşularında, aynı metriklerle karşılaştırıldı.

---

## Test sonuçları

Ayrılmış test koşuları: v1'den 48, v2'den 18.

| Veri | Model | macro-F1 | "kullanılamaz" yakalama | "kullanılamaz" kesinlik | "bozulmuş" yakalama |
|---|---|---|---|---|---|
| v1 test | eski | 0.971 | 0.972 | 0.984 | 0.945 |
| v1 test | **yeni** | **0.971** | 0.973 | 0.987 | 0.949 |
| v2 test | eski | 0.890 | 0.832 | 0.991 | 0.874 |
| v2 test | **yeni** | **0.961** | **0.975** | 0.975 | 0.916 |
| v2 test, zayıf bölge (kayıp ≥ %50, AoI < 1 s) | eski | — | 0.439 | 0.943 | — |
| | **yeni** | — | **0.931** | 0.921 | — |

- **v1'de kayıp yok:** Yeni model eski performansı koruyor.
- **v2 test karışıklık matrisi:** Gerçek "kullanılamaz" 668 karar. Eski model bunların 112'sini "bozulmuş" sanıyordu, yeni model 17'sini.

---

## Hiç görmediği senaryo tipi (LOSO)

Her satırda yeni model ilgili v2 senaryosu **hiç olmadan** eğitildi, o senaryonun test koşularında ölçüldü.

| Dışarıda bırakılan senaryo | "kullanılamaz" yakalama: eski → yeni | macro-F1: eski → yeni |
|---|---|---|
| rf_karistirma | 0.838 → **0.980** | 0.870 → **0.953** |
| rf_karistirma_optik_yok | 0.885 → **0.978** | 0.886 → **0.953** |
| uzaklasma | 0.688 → **0.938** | 0.886 → **0.958** |

Yani iyileşme yalnızca görülen senaryoları ezberlemekten gelmiyor. Yeni model, görmediği bir v2 senaryo tipinde de eski modelden belirgin şekilde iyi.

---

## GÜVENLİ geçişi

**Yöntem:** Her v2 kararı, o kararın koşusunu eğitimde görmemiş bir modelle tahmin edildi (koşu bazlı 5 katlı out-of-fold). Ardından durum makinesi aynı 90 koşuda yeniden oynatıldı.

| Metrik | Eski RF, korumasız | Eski RF + koruma (şu anki) | **Yeni RF, korumasız** | Yeni RF + koruma |
|---|---|---|---|---|
| GÜVENLİ'ye hiç girilmeyen (80 bölümden) | 8 | 0 | **0** | 0 |
| Giriş gecikmesi medyan / p95 / maks (s) | 0.5 / 2.2 / 3.5 | 0.5 / 1.0 / 1.0 | **0.25 / 1.0 / 1.0** | 0.0 / 0.5 / 1.0 |
| Normal / engel / hizalama / karıştırmada gereksiz GÜVENLİ | 0 | 0 | 0 | 0 |
| İki kanal kapalı kararların GÜVENLİ'de olanı | %81.7 | %92.4 | **%93.4** | %94.0 |
| GÜVENLİ kararı ama RF referansı sağlıklı | 12 | 25 | 25 | 26 |
| Toparlanma medyanı (s) | 3.0 | 3.5 | 3.5 | 3.75 |
| 3 s içinde tersine dönen geçiş | 8 | 7 | 7 | 8 |

İlk tespit edilen 8 bölümün hepsine yeni modelle, korumasız da girildi; gecikme 0–1 s.

---

## Değerlendirme ve öneri

**Yeni model tek başına yeterli.** Kök neden modeldi ve yeniden eğitim bunu çözdü: kayıp koruması olmadan da 8/8 bölüm yakalanıyor.

**Koruma artık neredeyse hiçbir şey katmıyor.** p95 gecikmeyi 1.0 s'den 0.5 s'ye indiriyor ama bir tersine dönen geçiş ekliyor. Öneri: korumayı `SEL["rf_unusable_loss_short"]` ayarında açık bırakmak. Bunun nedeni, modelin bir sonraki dağılım kaymasında yine yanılabilmesi; koruma ucuz bir güvenlik ağı. Kaldırmak isterseniz değeri `None` yapmanız yeterli.

**Dikkat edilecekler:**
- v1 ve v2 aynı simülatörden geliyor. Gerçek telsiz verisinde performans bilinmiyor. LOSO, senaryo tipi değişimine karşı iyi bir işaret, ama gerçek kanal değişimine karşı bir garanti değil.
- `data/comms_v2` artık eğitim verisinin bir parçası. Yeni modeli bu verinin yeniden üretimiyle değerlendirmek döngüsel olur. Bu yüzden `step4_comms_sim.py` bilerek eski modeli (`o1_export/`) kullanmaya devam ediyor. Bağımsız değerlendirme için yeni bir senaryo tohumu ya da yeni senaryolar gerekir.
- **Model boyutu büyüdü:** joblib 5.4 MB, ONNX 13.4 MB. O1 belleği kısıtlıysa ağaç sayısı düşürülüp aynı testler tekrarlanmalı.

---

## O1 paketi: `o1_export_v2/`

**İçerik:**
- `model.onnx`, `model.joblib`
- Güncellenmiş `feature_spec.json`
- 30 örnek girdi (15 v1 + 15 v2 test) ve beklenen çıktılar
- Ham akış örneği

**Doğrulama:**
- joblib 30/30, ONNX 30/30 (olasılık farkı en fazla 1.2e-6)
- ONNX, v2'deki 62.370 kararın tamamında joblib ile aynı
- Ham akış kararları 111/111

Eski paket `o1_export/` değiştirilmeden duruyor.

---

## Komutlar

```bash
cd gemstone_rf
python3 analysis/test_rf_model.py        # eski modelin v1/v2 testi
python3 step6_retrain.py                 # yeniden eğitim + test + LOSO + OOF (~2.5 dk)
python3 analysis/replay_new_model.py     # GÜVENLİ replay: eski/yeni × korumalı/korumasız
cd o1_export_v2 && python3 infer_example.py
```

**Çıktılar** (`results/retrain_v2/`):
- `test_metrics.csv`
- `loso_metrics.csv`
- `safe_replay_old_vs_new.csv`
- `v2_oof_predictions.csv.gz`
- `rf_v1v2.joblib`
