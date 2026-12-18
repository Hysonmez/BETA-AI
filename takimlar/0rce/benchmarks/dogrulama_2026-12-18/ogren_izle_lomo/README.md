# Öğren ve izle, görülmemiş motor (LOMO) — ADR-0035

Ön kayıt: [`docs/adr/0035-learn-monitor-unseen-motor.md`](../../../docs/adr/0035-learn-monitor-unseen-motor.md) (commit `7689e9d`). Kod commit'i `236ed45cb270`. Test uçuşları yüklenmedi (`test_flights_used: false`). Komut: `nice -n 10 python -m training.learn_monitor_lomo`.

**Karar: DESTEKLENMEDI** (ortalama AUROC 0.9832; BAL_det > BAL_clf olan katlar 2/5; uçuş kimliği farkı 0.1256).

| Kat | AUROC (kalan ↔ arızalı) | AUROC_ctrl (kalan ↔ başka sağlam) | Tespit (eşikte) | Yanlış alarm (kalan) | BAL_det | Yanlış alarm (başka sağlam) | BAL_x | BAL_clf (CNN, 3 tohum ort.) | CNN AUROC (3 tohum ort.) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 0.9863 | 0.9457 | 0.1032 | 0.0 | 0.5516 | 0.0603 | 0.5215 | 0.5492 | 0.6043 |
| M2 | 0.9999 | 0.9604 | 0.7639 | 0.0 | 0.8819 | 0.1311 | 0.8164 | 0.7219 | 0.8479 |
| M3 | 0.9922 | 0.717 | 0.679 | 0.0 | 0.8395 | 0.0021 | 0.8384 | 0.8996 | 0.9668 |
| M5 | 0.9615 | 0.7194 | 0.0305 | 0.0 | 0.5153 | 0.0094 | 0.5106 | 0.8007 | 0.7714 |
| M6 | 0.9761 | 0.9457 | 0.1492 | 0.0 | 0.5746 | 0.0603 | 0.5445 | 0.7003 | 0.921 |

Tanımlar ve sınırlar ADR-0035'tedir. M1 ve M6 aynı sağlam uçuşu (NO_FAULT1) paylaşır. Pencere kümeleri farklıdır (taban: IMU 0, adım 32, öğrenilen 20 s hariç; CNN: `val.npz`).
## Yorum (kısa)

- Ön kayıtlı kural: ortalama AUROC ≥ 0,70 tuttu (0,9832), ama tabanın kendi eşiğindeki dengeli tespit CNN'i yalnızca
  2/5 katta geçti (M1 farkı 0,0024, M2 0,8819 ↔ 0,7219); 4/5 gerekiyordu → **DESTEKLENMEDİ**.
- Eşikten bağımsız AUROC yüksek; uçuş kimliğinin payı kata göre değişiyor. M1/M6/M2'de aynı taban **başka sağlam
  uçuşları** da öğrenilen uçuşun kalanından iyi ayırıyor (AUROC_ctrl 0,9457 / 0,9457 / 0,9604), skor büyük ölçüde uçuş
  kimliğini yansıtıyor. M3/M5'te AUROC_ctrl 0,7170 / 0,7194; başka sağlam ↔ arızalı AUROC'u (bilgi amaçlı, karara
  girmez) 0,9706 / 0,8624, yani arızaya özgü bir bileşen var (M1 0,6612, M6 0,6665, M2 0,9195).
- Ön kayıtlı fark koşulu bilgi olarak tuttu: ortalama AUROC − AUROC_ctrl = 0,1256 ≥ 0,10 (`q1_gap_ge_0.10` = true);
  niteleyici yalnızca DESTEKLENDİ durumunda uygulandığından karara girmedi.
- Sabit eşikte (×1,5) yanlış alarm öğrenilen uçuşun kalanında 0, ama arıza yakalama M1 %10, M5 %3, M6 %15.
- M3 katı ADR-0009 doğrulamasının yeniden üretimidir (AUROC 0,9922; alarm süresi %22,7 / %99,6, aynı).
- CNN tarafı: üç tohumun 15 kontrol noktasında yeniden hesaplanan karışıklık matrisi commit'li matrisle birebir aynı.
