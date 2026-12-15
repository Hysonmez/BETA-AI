# ADR-0028 sonuçları: geniş model için INT8 kalibrasyon ızgarası (kart dışı)

Ön kayıt ve yorum: [`docs/adr/0028-int8-calibration-grid.md`](../../../docs/adr/0028-int8-calibration-grid.md)
(ön kayıt commit'i 1932544; G1–G5 bu commit'te sabitlendi, G0 ADR-0026'nın sonucu zaten bilinen yeniden üretim
kontrolüdür; koşuların commit'ten sonra olduğunun kanıtı yalnızca dosya zamanlarıdır, bkz. ADR "Plandan sapmalar" 4). ADR-0026'nın olumsuz sonucu görüldükten sonra tasarlanmış
ayrı bir takip çalışmasıdır; ADR-0026'nın kararı değişmez.

**Sonuç olumsuz:** 12 hücrenin (2 aday × 6 ayar) hiçbiri S1'de emüle INT8 ↔ FP32 argmax uyumu ≥ 0,99'a
ulaşmadı. Seçilen hücre yok; S2 doğrulamasına adaylar için hiç bakılmadı; isteğe bağlı model klasörü
(`model_genis/`) eklenmedi; kart kuralı D ölçülmeyecek. Jüri modeli (`model/`), varsayılan model klasörü, sensör
zinciri ve arka uç politikası değişmedi. Test verisi hiçbir adımda okunmadı.

| Dosya | İçerik |
|---|---|
| `karar.json` | Hücre tablosu (S1 uyumu, macro F1, 16 bit katman sayısı, devretme), seçim, sonuç, jüri modeli bilgisi |
| `secim_s1.json` | `python -m training.int8_calib_grid select` çıktısı (hücre başına derleme seçenekleri, kalibrasyon, katman başına çıktı bayt/öğe) |
| `kumeler.json` | `sets` çıktısı: kalibrasyon (`calib_120`, `calib_510`), S1, S2 boyutları, sınıf dağılımı, SHA256; S1 ∩ S2 = 0 (yalnızca indekste: aynı kayıtların örtüşen pencereleri, 62 S2 indeksi bir S1 indeksine bitişik; ADR sapma 7) |
| `derleme/<aday>/G0..G5/` | TIDL derleme raporu (`compile_report.json`) ve S1 emülasyon raporu (`emulate_report.json`) |
| `derleme/jury/` | Jüri modelinin gönderilen artefaktlarıyla (`model/tidl/`, yeniden derlenmedi) S1 ve S2 emülasyonu, bilgi amaçlı; komut (`komut.txt`, `run_jury_emul.sh`), günlükler (`jury.run.log`, `emulate.log`, `emulate_s2.log`) ve zamanlar (`zamanlar.txt`) |

## Ortam

Derleme sunucusunda Docker, imaj `tiny-aero-tidl:11_00_06_00-93142dc542b6` (edgeai-tidl-tools 11_00_06_00,
`c7x_firmware_version=11_00_00_00`), `--cpus=4 --memory=6g --network=none`, aday başına bir akış, hücreler sırayla;
`training/tidl/run_on_host.sh` (`EMU_ARGS="--save-outputs s1"`). Sunucudaki geçici klasörler iş bitince silindi.
Ağırlıklar, derleme artefaktları ve npy kümeleri repoda değildir (`~/code/tiny-aero-data/adr28/`).

## Sonuç tablosu (S1 = `val_emul_258`, n = 258; eşik ≥ 0,99 = en az 256/258)

Tüm hücrelerde derleme ve emülasyon 1 alt-graf, 11/11 düğüm C7x'te (devretme koşulu her hücrede sağlandı).

| Aday | Hücre | Ayar | 16 bit katman (plan / ölçülen çıktı) | S1 uyum | FP32 macro F1 | emüle INT8 macro F1 | Geçti |
|---|---|---|---|---|---|---|---|
| E09w2 | G0 | ADR-0026 (64 kare, 5 yineleme) | 0 / 0 | 0,9574 (247) | 0,9301 | 0,9418 | ✗ |
| E09w2 | G1 | 510 kare, 25 yineleme | 0 / 0 | 0,9186 (237) | 0,9301 | 0,9256 | ✗ |
| E09w2 | G2 | G1 + kanal başına ağırlık (seviye 15) | 0 / 0 | 0,9186 (237) | 0,9301 | 0,9256 | ✗ |
| E09w2 | G3 | G1 + ilk evrişim ve doğrusal 16 bit | 2 / 5 | 0,8992 (232) | 0,9301 | 0,9134 | ✗ |
| E09w2 | G4 | G1 + üç evrişim ve doğrusal 16 bit | 4 / 8 | 0,8992 (232) | 0,9301 | 0,9134 | ✗ |
| E09w2 | G5 | G1 + `tensor_bits=16` | tümü / 8 | 0,9070 (234) | 0,9301 | 0,9136 | ✗ |
| E09w4 | G0 | ADR-0026 | 0 / 0 | 0,9767 (252) | 0,9185 | 0,9341 | ✗ |
| E09w4 | G1 | 510 kare, 25 yineleme | 0 / 0 | 0,9225 (238) | 0,9185 | 0,9258 | ✗ |
| E09w4 | G2 | G1 + kanal başına ağırlık | 0 / 0 | 0,9225 (238) | 0,9185 | 0,9258 | ✗ |
| E09w4 | G3 | G1 + ilk evrişim ve doğrusal 16 bit | 2 / 5 | 0,9264 (239) | 0,9185 | 0,9220 | ✗ |
| E09w4 | G4 | G1 + üç evrişim ve doğrusal 16 bit | 4 / 8 | 0,9264 (239) | 0,9185 | 0,9220 | ✗ |
| E09w4 | G5 | G1 + `tensor_bits=16` | tümü / 8 | 0,9264 (239) | 0,9185 | 0,9220 | ✗ |

"Ölçülen çıktı" = `bufinfolog_0.csv`'de çıktısı 2 bayt/öğe olan TIDL katmanı sayısı (veri/dönüştürme katmanları
hariç; 16 bit bir katmanın ardındaki havuzlama/yeniden biçimleme katmanları da 16 bit olur). Macro F1 doğrulama
etiketleriyle, 3 sınıf, S1'in dengeli alt kümesinde; bilgi amaçlıdır, karara girmez.

- **G0 yeniden üretimi:** emülasyon çıktıları ADR-0026 ile birebir aynı (en büyük/ortalama fark, sınıf sayıları,
  uyum); `subgraph_0_tidl_net.bin` baytları farklı (içerik farkı incelenmedi).
- **Etkin ızgara altı ayardan azdı:** G2'nin emüle çıktıları iki adayda da G1'le bayt bayt aynı (`s1_tidl.npy`,
  `cmp`), yani kanal başına ağırlık seçeneği (günlükte seviye 15) bu araç zinciri/modelde etkisizdi; G2 kanal
  başına nicemlemeye karşı kanıt değildir. G4'ün ölçülen 16 bit katman sayısı (8) G5'inkine eşit (`net.bin` boyutu
  da aynı); çıktılar bayt bayt aynı değil.
- **Gözlemler (karara girmez, nedeni bu çalışmada ayrılmadı):** G1–G5 G0'a göre üç şeyi birden değiştirir
  (`calib_510`, 510 kare, 25 yanlılık kalibrasyonu yinelemesi). Daha çok kare ve yineleme (G1) uyumu iki adayda da
  düşürdü; tam 16 bit (G5) bile 0,99'un çok altında kaldı (0,907 / 0,926); 16 bit hücrelerde ortalama mutlak logit
  farkı 0,373–0,525 (G0, 8 bit: 0,292 / 0,203); G1–G5'te emüle INT8 sınıf 0'ı 98–103 kez tahmin ediyor (FP32
  78 / 81, G0 89 / 87). Bu, uyumsuzluğun yanlılık kalibrasyonu yinelemeleri ya da `calib_510` bileşiminden
  gelebileceğini gösterir; G0 kalibrasyonuyla 16 bit hücre olmadığından bu açıklama ile etkinlik aralıkları
  (doyma/kırpma) açıklaması ayrılamaz, ikisi de denenmedi.
  Emüle INT8 − FP32 macro F1 farkı (S1): E09w2 G0 +0,012, G1/G2 −0,004, G3/G4 −0,017, G5 −0,016; E09w4 G0
  +0,016, G1/G2 +0,007, G3–G5 +0,003. Kural doğruluğu değil, FP32 kararlarının korunmasını ölçer.

## Jüri modeli (bilgi; gönderilen `model/tidl/` artefaktları, aynı emülasyon)

| Küme | n | Uyum | FP32 macro F1 | emüle INT8 macro F1 |
|---|---|---|---|---|
| S1 | 258 | 0,9922 (256) | 0,9069 | 0,9069 |
| S2 | 510 | 0,9882 (504) | 0,9353 | 0,9392 |

Kaynak izi: ilk jüri koşusunun komutu/günlüğü arşivlenmemişti; aynı girdilerle yeniden koşuldu ve `s1/s2` çıktıları
ilk koşuyla bayt bayt aynı (ADR "Plandan sapmalar" 5).

Jüri modeli de S2'de 0,99 eşiğinin altında kalıyor (504/510; eşik 505/510). Bu, ADR-0028'in S2 eşiğinin jüri
modelinin kendisinin bile karşılamadığı kadar sıkı olduğunu gösterir; kural ön kayıtta sabitlendiği için
değiştirilmedi ve adaylar zaten S1'de kaldığı için sonucu etkilemez.

## Üretim

```
python -m training.int8_calib_grid sets --pkg E09w2=<pkg2> --pkg E09w4=<pkg4> --jury-manifest model/manifest.json --out <sets>
python -m training.int8_calib_grid commands --sets <sets> --pkg E09w2=<pkg2> --pkg E09w4=<pkg4> --results <res>
#   -> her hücre için: RUN_NAME=adr28_<aday>_<G> COMPILE_ARGS=... EMU_ARGS="--save-outputs s1" TIDL_HOST=<sunucu> training/tidl/run_on_host.sh ...
python -m training.int8_calib_grid select --results <res> --sets <sets> --out secim_s1.json
# jüri modeli (bilgi): tam komutlar derleme/jury/komut.txt ve run_jury_emul.sh; günlükler derleme/jury/*.log
```
