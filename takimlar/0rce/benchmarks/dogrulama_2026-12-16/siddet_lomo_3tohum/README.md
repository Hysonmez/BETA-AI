# ADR-0033 sonuçları: şiddet başlığının LOMO analizi üç tohumla

Ön kayıt ve yorum: [`docs/adr/0033-siddet-lomo-3-tohum.md`](../../../docs/adr/0033-siddet-lomo-3-tohum.md) (ön kayıt
commit'i `be944ca`, düzeltme ve komut `8e379b6`). Test uçuşları (NO_FAULT5/6, FAULT_M4_5/10) ve `test-seti/`
kullanılmadı. Kart dışında (bu Mac, CPU, 2 iş parçacığı, `nice -n 10`, 106 s) üretildi; yeni gövde eğitilmedi.

| Dosya | İçerik |
|---|---|
| `siddet_lomo_3tohum.json` | ADR-0020 (e) 4 ölçüsü 5 kat × 3 tohum (`runs`: macro F1, uçuş başına doğruluk Wilson %95, kontrol noktası yolu ve SHA256), tohum 1 paritesi (`parity_seed1`), özet (`summary`: tohum başına ortanca, kat başına ortalama ± SS ve aralık, birincil M, yorum kuralı), referans dosyanın ve kat verisinin özetleri |

Özet:

- Parite: tohum 1, commit'li `benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json` ile **BİREBİR** (5 katta F1 ve
  her uçuşta `k` / `n` aynı). Commit'li dosya yeniden yazılmadı.
- Kat ortalamaları ± SS: M1 0,3308 ± 0,0063, M2 0,4983 ± 0,0138, M3 0,8416 ± 0,0128, M5 0,6463 ± 0,0619,
  M6 0,5524 ± 0,0703.
- Tohum ortancaları: 0,5724 / 0,5140 / 0,6106 (ort. 0,5657 ± 0,0487).
- **Birincil M (tohum ortalamalarının ortancası) = 0,5524 → K1**: tek tohum yorumu korunur; şiddet başlığının
  motorlar arası genellemesi zayıf, test 0,802 iyimser. En büyük tohum aralığı 0,1363 (M6) < 0,15.
- Bu sonuç uçuş kimliği karıştırıcısını çözmez (ADR-0020 (e) 1; LIMITATIONS md. 17).

Üretim:

```
nice -n 10 python -m training.severity_controls lomo3 --threads 2
```

Gerekli veri repo dışında: `~/code/tiny-aero-data/lomo_375hz/<kat>/` (kat verisi), `lomo_runs/<kat>_s1/last.pt`
(ADR-0020) ve `lomo_runs_adr0022/<kat>_s{2,3}/last.pt` (ADR-0022 (B)). Bir kontrol noktası eksikse komut hesaplamaya
başlamadan hata verir.
