# ADR-0024 sonuçları: kanıt biriktiren alarm (EWMA / CUSUM), 3 tohumlu OOF seçimi

Ön kayıt ve yorum: [`docs/adr/0024-evidence-accumulating-alarm.md`](../../docs/adr/0024-evidence-accumulating-alarm.md)
(ön kayıt commit'i `ed22045`). Hiçbir dosya test uçuşlarını (NO_FAULT5/6, FAULT_M4_5/10) ya da `test-seti/`'ni
kullanmaz. Hepsi kart dışında (bu Mac) üretildi; O1 ölçümü yoktur.

| Dosya | İçerik | Veri |
|---|---|---|
| `alarm_kanit_oof.json` | ADR-0020 (c) ızgarası (58 aday) LOMO tohum 1–3 ile: havuzlanmış ve tohum başına yanlış alarm (Garwood %95), tespit, gecikme, tohum yayılımı, Pareto cephesi, eşleştirilmiş karşılaştırma, isteğe bağlı parametreler, çalışma zamanı paritesi, tohum 1'in ADR-0020 dosyasıyla aynılığı. Sonuç: uygun aday yok → `rule_passed: false`, varsayılan değişmedi, test çalıştırılmadı | LOMO dışarıdaki uçuşlar; test kullanılmadı |
| `ogren_izle_cusum.json` | Öğren-izle, çok oturumlu öğrenme (6 çift): eşik ×1,5 / ×2,0 ve CUSUM κ = 0,5, h = 2 (+ ADR-0020 (c2) CUSUM ızgarası bilgi için); çalışma zamanı CUSUM paritesi. Sonuç: ×1,5 bu kurguda CUSUM'dan duyarlı (0,0852 ↔ 0,0235), ikisi de 0 yanlış alarm | Test dışı 14 uçuş; test kullanılmadı |

Özet sayılar (kaynak `alarm_kanit_oof.json`):

- Bütçe: havuzlanmış sağlam akış 10,31 dk → en fazla 1 bölüm.
- Mevcut (6, 3): 75 bölüm (saatte 436,5 [343,3–547,1]), tespit 29/30 (12'si önceden etkin, 17'si yeni alarm),
  ortanca 0,709 s (yalnız yeni alarmlar: 0,779 s).
- EWMA λ = 0,2, c = −1 (ADR-0015 tanımıyla 30/30 tespit edenler içinde en az yanlış alarm): 18 bölüm (saatte 104,7
  [62,1–165,6]), tespit 30/30 (**14'ü önceden etkin**, 16'sı yeni alarm), ortanca 0,368 s (yalnız yeni alarmlar:
  0,523 s), arızalı oran 0,8773. Ardışık (2, 6) da aynı tespitte (30/30; 14 / 16): 71 bölüm.
- "Önceden etkin": eklenme anından hemen önce alarm zaten etkindi (eklenmiş akışın sağlam bölümünde süren bir yanlış
  alarm); ADR-0015 bunu 0 s gecikmeyle tespit sayar. Alanlar: `onset_already_active`, `onset_detected_new_alarm`,
  `onset_delay_median_new_alarm_s` (inceleme sonrası eklendi, seçim değişmedi; ADR-0024 "Plandan sapmalar" (a)).
- Parite: 2850 akış koşusu, 2.091.558 pencere, uyuşmazlık 0.
- `alarm_kanit_oof.json` commit `e08b3e8` ile yeniden üretildi (yeni alanlar için); önceki alanların hepsi birebir
  aynı. `ogren_izle_cusum.json` ilk çalıştırmadan (`d8097f4`) olduğu gibi duruyor.

Üretim (her ikisi de < 1 dk):

```
python -m training.alarm_oof --protocol adr0024          # alarm_kanit_oof.json
python -m training.baseline_threshold --study adr0024    # ogren_izle_cusum.json
python -m training.alarm_persistence evidence-test       # tek seferlik test; kural geçmediği için REDDEDER
```

## Kart ölçüm planı (isteğe bağlı; ADR-0024 karta bağlı değildir)

Çalışma zamanı kipleri kartta henüz denenmedi. Bir uzaktan erişim randevusunda zaman kalırsa (~7 dk):

```
cd <fork>/takimlar/0rce
bash scripts/board_alarm_check.sh --seconds 120          # TIDL, FIFO, kart hareketsiz; kip başına 120 s
# çıktı: /tmp/tiny-aero-alarm-check-*/ozet.json  -> kopyala, sonra klasörü sil
```

- Ölçülecek: kip başına (consecutive / ewma / cusum) pencere sayısı, boşta (idle) pencere sayısı, ANOMALY
  girişleri, geçersiz pencere, çıkarım gecikmesi p50 / p99.
- **Sınır:** kart hareketsizken kural tabanlı boşta kapısı pencereleri `idle` yapar; EWMA / CUSUM istatistiği her
  boşta penceresinde z = −6 alır. "0 ANOMALY" bu yüzden neredeyse kesindir. Bu denetim çalışma zamanı tesisatının
  (ortam değişkeni → kip, TIDL, FIFO) ve gecikmenin duman testidir; EWMA / CUSUM'un alarm davranışı hakkında kanıt
  değildir. `ozet.json`'daki `idle_windows / windows` oranı bunu gösterir.
- Kural: kart üzerinde yalnızca okuma ve `/tmp` altına yazma; `/boot` ve imaj değişmez; oturum sonunda çıktı
  klasörü silinir.
- Kart dışı kuru deneme (2026-12-15, sentetik dinlenme akışı, 10 s/kip): üç kipte 114 pencere, ANOMALY 0. Bu bir
  kart ölçümü değildir.
