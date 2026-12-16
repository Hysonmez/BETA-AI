# ADR-0032 sonuçları: commit'li çıktılar arası dosya dosya karşılaştırma (araç doğrulaması)

Ön kayıt ve kural: [`docs/adr/0032-sonuc-karsilastirici.md`](../../../docs/adr/0032-sonuc-karsilastirici.md)
(ön kayıt commit'i araçtan ve bu sonuçlardan önce). Araç: [`scripts/sonuc_karsilastir.py`](../../../scripts/sonuc_karsilastir.py).

**Bunlar yeni yeniden üretilebilirlik kanıtı değildir.** Üç O1 koşusunun aynı olduğu ve CPU ↔ TIDL'in 8 dosyada
ayrıştığı kural yazılmadan önce biliniyordu (ADR-0032 "Bağlam"). Bu dosyalar aracın commit'li çıktılar üzerinde ön
kayıtlı kurala göre beklenen kararı verdiğini gösterir. Yeni çıkarım yapılmadı, test seti açılmadı, kartta koşu yok.
Kural için gerçekten ileriye dönük ilk veri noktası jürinin koşusu ya da bir sonraki kart randevusundaki
`olcum/calistir.py` koşusu olacak.

| Dosya | Koşu | Referans | Karar (çıkış) | Aynı tahmin | En büyük / ort. \|Δgüven\| | ΔF1 | İkincil (bilgi) |
|---|---|---|---|---|---|---|---|
| `o1_1211_vs_o1_1214.json` | O1 TIDL 2026-12-11 resmî (`commit_disi_degisiklik: true`, uyarı) | O1 TIDL 2026-12-14 temiz klon | **AYNI** (0) | 480/480 | 0,0000 / 0,000000 | 0 | CPU referansına karşı 472/480, farklı küme tam 8 sınır dosyası |
| `o1_1211r2_vs_o1_1214.json` | O1 TIDL 2026-12-11 ikinci koşu (`r2`) | O1 TIDL 2026-12-14 temiz klon | **AYNI** (0) | 480/480 | 0,0000 / 0,000000 | 0 | aynı |
| `arm64_cpu_vs_referans.json` | ARM64 CPU FP32 2026-12-10 (O1 değil) | ARM64 CPU referansı (aynı dosyalar) | **BEKLENEN SAPMA (CPU yedeği)** (1) | 480/480 | 0,0000 / 0,000000 | 0 | TIDL referansına karşı 472/480, en büyük \|Δgüven\| 0,3157, ort. 0,022639, ΔF1 +0,000047; farklı küme tam 8 sınır dosyası |

Not: üçüncü satırda koşu ile CPU referansı aynı dosyalardır (`tahminler_final_test_arm64_cpu.csv`,
`arm64_cpu_calistir_sonuc.json`, `arm64_cpu_calistir_meta.json`, geçici bir `cikti/` klasörüne değiştirilmeden
kopyalandı); asıl bilgi, CPU yedeğine düşen bir koşunun doğru alt türe atanması ve TIDL'e karşı ikincil farkın tam
olarak sabitlenmiş 8 sınır dosyası olmasıdır. 2026-12-14 koşusu kendisiyle karşılaştırılmadı (referansın kendisi).

`*.txt` dosyaları aynı koşuların konsol çıktısıdır. Tüm satırlarda K0–K3 geçti; 11 artefakt satırının (ONNX,
manifest ve koşu özetleri, model sürümü, dört TIDL dosyası) hepsi eşleşti.

## Yalnız standart kütüphane

- macOS `/usr/bin/python3` (3.9.6), sanal ortamsız, `-I` (yalıtılmış kip): bu klasördeki JSON ve TXT dosyaları.
- ARM64 Ubuntu 22.04.5 kapsayıcısı (`scripts/arm64/run_arm64_validation.sh`, ağsız, `/repo` salt okunur; O1 değil),
  sistem `/usr/bin/python3` 3.10.12, `-I`: ilk iki satır yeniden koşuldu, karar AYNI (çıkış 0) ve üretilen JSON'lar bu
  klasördekilerle **bayt düzeyinde aynı** (`cmp`). O JSON'lar ayrıca arşivlenmedi.

## Üretim

```bash
python3 -I scripts/sonuc_karsilastir.py --cikti benchmarks/o1_2026-12-11/resmi_calistir/0rce/cikti \
    --json benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211_vs_o1_1214.json
python3 -I scripts/sonuc_karsilastir.py --cikti benchmarks/o1_2026-12-11/oturum_olcumleri_r2/calistir/0rce/cikti \
    --json benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211r2_vs_o1_1214.json
# CPU: üç CPU referans dosyası geçici bir klasöre tahminler.csv / sonuc.json / sonuc_meta.json adlarıyla kopyalanır
python3 -I scripts/sonuc_karsilastir.py --cikti <geçici>/cpu_cikti \
    --json benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/arm64_cpu_vs_referans.json
```
