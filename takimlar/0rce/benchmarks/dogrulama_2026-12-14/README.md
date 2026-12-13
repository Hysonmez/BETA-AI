# ADR-0022 sonuçları: klasik taban LOMO'da, CNN tohum 2–3, test tahminlerinin uçuş dökümü

Ön kayıt ve yorum: [`docs/adr/0022-lomo-classical-baseline.md`](../../docs/adr/0022-lomo-classical-baseline.md).
Gerçek O1'den gelen tek dosya `tahminler_o1_tidl.csv`dir (2026-12-11 oturumunun resmî çıktısı); diğerleri O1 dışıdır.

| Dosya | İçerik | Veri |
|---|---|---|
| `lomo_klasik_rf.json` | RandomForest (E01'in en iyisi, 84 öznitelik), ADR-0020'nin 5 LOMO katı, tohum 1–3; CNN (tohum 1) ile eşleştirilmiş karşılaştırma. Sonuç: 2 sınıf ortanca RF 0,7734, CNN 0,7399 → ön kayıtlı kurala göre "fark yok sayılır" | Test dışı 14 uçuş; test kullanılmadı |
| `lomo_cnn_tohum_1_3.json` | CNN LOMO tohum 2 ve 3 (Apollon sunucusunda eğitildi, bu Mac'te değerlendirildi) + commit edilmiş tohum 1; tohum ortalamalarının ortancası 0,7327 | Test dışı 14 uçuş; test kullanılmadı |
| `ucus_dokumu_test.json` | Resmî test tahminlerinin uçuş başına doğruluğu ve darbe örneklerinin taban pencere dökümü; resmî macro F1 dosyadan birebir yeniden üretilir | Mevcut test tahminleri; yeni çıkarım yok |
| `tahminler_final_test_arm64_cpu.csv` | Dondurulmuş v2 modelin resmî `calistir.py` çıktısı, ARM64 CPU FP32, 2026-12-10 (`final_test_2026-12-10_v2/` ile aynı koşu); değiştirilmeden kopyalandı | `test-seti/` (480) |
| `tahminler_o1_tidl.csv` | Gerçek O1 resmî `calistir.py` çıktısı, TIDL, 2026-12-11 (`o1_2026-12-11/resmi_calistir/`); değiştirilmeden kopyalandı | `test-seti/` (480) |

Üretim:

```
python -m training.lomo_classical rf                    # lomo_klasik_rf.json (yerel, nice)
python -m training.cv_lomo train --seeds 2,3 --jobs 2 --threads 3   # Apollon, Docker (6 CPU)
python -m training.lomo_classical cnn --runs-dir ~/code/tiny-aero-data/lomo_runs_adr0022
python -m training.flight_breakdown                      # ucus_dokumu_test.json
```
