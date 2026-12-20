# TIDL ↔ CPU ölçekleme sondaları (ADR-0025): kart dışı kısım ve kart oturumu planı

Protokol (ölçümden önce commit edildi): [`docs/adr/0025-tidl-scaling.md`](../../docs/adr/0025-tidl-scaling.md).

**Durum (2026-12-15): derleme tamam; kart ölçümü aynı gün yapıldı.** Bu klasörde hiçbir O1 gecikme sayısı yoktur
(bu klasör kart dışı kısımdır). Kart sonuçları: [`benchmarks/o1_2026-12-15/tidl_olcekleme/`](../o1_2026-12-15/tidl_olcekleme/OZET.md)
(kesişim var, batch 1'de ×2; ayrıntı ADR-0025 "Kart ölçümü (2026-12-15)").

Sondalar tohumlu, **eğitilmemiş** TinyMotionNet varyantlarıdır: gecikme sondasıdır, model değildir; doğruluk
iddiası yoktur. Jüri modeli (`model/`) değişmedi; kart oturumunda yalnızca çapa olarak (batch 1) ölçülür.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `grid.json` | 12 sonda: genişlik ×1/×2/×4/×8 (16-32-64 tabanı) × statik batch 1/8/32; MAC/pencere, parametre, ONNX SHA256, PyTorch ↔ ONNX farkı, batch-B çağrısı ↔ B tane batch-1 çağrısı farkı (CPU, hepsi 0,0) |
| `derleme_ozeti.json`, `derleme_ozeti.md` | Sonda başına derleme sonucu (alt-graf, C7x'e devredilen düğüm, net.bin boyutu, derleme süresi, emülasyon denetimi ve argmax uyumu) |
| `derleme_kaynagi.json` | Derleme sunucusunda kalan betik ve kalibrasyon kopyalarının SHA256'sı ↔ commit edilen dosyalar (derleme commit'ten önce yapıldı) |
| `derleme/<sonda>/compile_report.json` | `training/tidl/compile_tidl.py` raporunun kendisi (TIDL 11_00_06_00, `c7x_firmware_version=11_00_00_00`) |
| `derleme/<sonda>/emulate_report.json` | x86 TIDL emülasyonu ↔ CPU, kalibrasyon pencerelerinde (ön kayıtta yok; bilgi amaçlı) |
| `batch1_kontrol.json` | `compile_tidl.py --batch 1` ↔ eski betik (jüri modeli; eski betik iki kez) |
| `batch1_ek_derlemeler.json` | Jüri modelinin iki ek derlemesi (`omp1_a`, `omp1_b`) dahil beş derlemenin dağıtım dosyaları ↔ `model/manifest.json` |
| `emulasyon_slot_denetimi.json` | x86 emülasyonunda batch içindeki konuma göre fark ve bir sıra kaydırma denetimi (ön kayıtta yok; bilgi amaçlı) |
| `yazilim_sinamasi_x86.json` | Ölçüm döngüsünün TIDL dalı x86 TIDL imajında (PC emülasyonu) 13 varyantta çalıştı; gecikme bilerek yazılmadı |
| `bundle_manifest.json` | Kart paketinin SHA256'sı ve içindeki 72 dosyanın SHA256'sı |
| `kuru_calistirma_oturum.json` | Oturum betiğinin kart dışı kuru çalıştırmasının süreleri (TIDL yok, CPU yarısı) |

Büyük dosyalar repoda değildir: ONNX'ler, derleme çıktıları ve paket `~/code/tiny-aero-data/tidl_out/scaling/`
altındadır (`onnx/`, `compiled/`, `bundle/tidl_scaling_bundle.tar.gz`). Yeniden üretim:

```bash
python3 training/tidl/scaling_grid.py export
python3 training/tidl/scaling_grid.py compile --host <x86-docker-host> \
    --calib ~/code/tiny-aero-data/calib/tmn-w-375hz-dcyf-v1_calib.npy     # yalnızca eğitim bölmesi
python3 training/tidl/scaling_grid.py bundle
```

Bu klasördeki derleme commit edilmemiş çalışma kopyasıyla yapıldı ve o zamanki `compile_run.json` betik ya da
kalibrasyon SHA256'sı yazmıyordu. Derleme sunucusunda kalan kopyalar sonradan karşılaştırıldı
(`derleme_kaynagi.json`): `compile_tidl.py` ve `Dockerfile` commit 0454037 ile bayt bayt aynı; kalibrasyon girdisi
`b734015a…` (ADR-0025'teki dosya); `scaling_grid.py` yalnızca sunucuda çalışmayan `compile_summary()` içindeki bir
satırda farklı (commit edilen sürümle yeniden hesaplanan 12 sonda özeti `derleme_ozeti.json` ile aynı). Bundan
sonra `compile` bu SHA256'ları `compile_run.json` → `kaynak_sha256` alanına kendisi yazar.

## Derleme sonucu (x86 derleyici raporu; kartta doğrulanmadı)

12 sondanın 12'si derlendi; hepsi 1 alt-graf, 11/11 düğüm C7x'te. Başarısız derleme olmadı. Toplam süre
206,6 s (`derleme_ozeti.json` → `derleme.wall_s`). Kalibrasyon: jüri modelinin eğitim bölmesinden 120 pencerelik
dosyası (SHA256 `b734015a…`); batch 1'de 64 kare, batch 8'de 15 × 8, batch 32'de 3 × 32 pencere.

| Sonda | Genişlik | Batch | MAC/pencere | Parametre | Derleme | Alt-graf | C7x düğüm | net.bin (bayt) | Emülasyon maks. fark / aralık | Emülasyon argmax uyumu |
|---|---|---|---|---|---|---|---|---|---|---|
| w1_b1 | 16-32-64 | 1 | 446656 | 9795 | tamam | 1 | 11/11 | 1316076 | 0.3668 | 0.867 |
| w1_b8 | 16-32-64 | 8 | 446656 | 9795 | tamam | 1 | 11/11 | 1391600 | 0.1960 | 0.425 |
| w1_b32 | 16-32-64 | 32 | 446656 | 9795 | tamam | 1 | 11/11 | 1649624 | 0.8785 | 0.292 |
| w2_b1 | 32-64-128 | 1 | 1614208 | 36995 | tamam | 1 | 11/11 | 1343212 | 0.5403 | 0.900 |
| w2_b8 | 32-64-128 | 8 | 1614208 | 36995 | tamam | 1 | 11/11 | 1418736 | 0.1559 | 0.892 |
| w2_b32 | 32-64-128 | 32 | 1614208 | 36995 | tamam | 1 | 11/11 | 1676760 | 0.7626 | 0.490 |
| w4_b1 | 64-128-256 | 1 | 6112000 | 143619 | tamam | 1 | 11/11 | 1449836 | 0.5361 | 0.992 |
| w4_b8 | 64-128-256 | 8 | 6112000 | 143619 | tamam | 1 | 11/11 | 1525360 | 0.0667 | 1.000 |
| w4_b32 | 64-128-256 | 32 | 6112000 | 143619 | tamam | 1 | 11/11 | 1783384 | 0.2407 | 0.740 |
| w8_b1 | 128-256-512 | 1 | 23758336 | 565763 | tamam | 1 | 11/11 | 1871980 | 0.6874 | 1.000 |
| w8_b8 | 128-256-512 | 8 | 23758336 | 565763 | tamam | 1 | 11/11 | 1947504 | 0.0661 | 0.983 |
| w8_b32 | 128-256-512 | 32 | 23758336 | 565763 | tamam | 1 | 11/11 | 2205528 | 0.3098 | 0.677 |

(Tablo `derleme_ozeti.md` dosyasından aynen alındı.) Jüri modeli karşılaştırma için: pencere başına 943.488 MAC
(`model/manifest.json` → `extra.macs`, şiddet başlığı hariç), yani ×1 ile ×2 sondaları arasında.

Emülasyon sütunları (x86 TIDL emülasyonu ↔ CPU, kalibrasyon pencerelerinde; ön kayıtta yok, karara girmez)
derlenen batch'in **çalıştığıyla tutarlıdır**, pencere başına doğru hesabı kanıtlamaz. Eğitilmemiş sondalarda INT8
farkı büyük (logit aralığının 0,07–0,88'i) ve argmax uyumu 0,29–1,00; logitleri birbirine çok yakın olan ×1
sondasında argmax gürültüye duyarlıdır. Doğruluk anlamı yoktur. x86 emülasyon süreleri C7x hızını göstermez.

Batch'li sondalarda konum denetimi (`emulasyon_slot_denetimi.json`, aynı derleme çıktıları ve aynı pencereler):

| Sonda | Batch | Argmax uyumu | 1. konum maks. fark | Diğer konumlar maks. fark | Bir sıra kaydırma farkı | Kendi penceresine ort. fark | Başka pencereye ort. fark |
|---|---|---|---|---|---|---|---|
| w1_b8 | 8 | 0.425 | 0.051 | 0.123 | 0.116 | 0.102 | 0.126 |
| w1_b32 | 32 | 0.292 | 0.006 | 0.550 | 0.807 | 0.273 | 0.289 |
| w2_b8 | 8 | 0.892 | 0.012 | 0.066 | 0.010 | 0.012 | 0.058 |
| w2_b32 | 32 | 0.490 | 0.009 | 0.317 | 0.532 | 0.155 | 0.180 |
| w4_b8 | 8 | 1.000 | 0.022 | 0.075 | 0.056 | 0.048 | 0.166 |
| w4_b32 | 32 | 0.740 | 0.014 | 0.271 | 0.422 | 0.128 | 0.230 |
| w8_b8 | 8 | 0.983 | 0.053 | 0.075 | 0.040 | 0.035 | 0.220 |
| w8_b32 | 32 | 0.677 | 0.020 | 0.348 | 0.576 | 0.170 | 0.322 |

Okuma: batch içindeki ilk pencere CPU'ya yakın, diğer konumlarda fark daha büyük. Batch 8'de bir pencerenin
çıktısı konum değişince az değişiyor (0,010–0,116) ve ×2/×4/×8'de TIDL satırı kendi penceresine başka
pencerelerden belirgin yakın. **Batch 32'de** konum değişince çıktı 0,42–0,81 değişiyor (logit aralığı
mertebesinde) ve TIDL satırı kendi penceresine başka pencerelerden pek yakın değil: batch 32 derlemelerinin
emülasyonda pencere başına doğru hesap yaptığı gösterilemedi. Bunun C7x'te de olup olmadığı bilinmiyor; kart
oturumu aynı ölçütleri bilgi amaçlı yazar (aşağıda). Emülasyon tekrarlanabilir: aynı ölçütler ilk emülasyonla
en çok 3·10⁻⁸ farklı.

### `--batch 1` denetimi (`batch1_kontrol.json`)

Jüri modeli aynı kalibrasyon dosyasıyla eski `compile_tidl.py` ile iki kez, yeni betikle bir kez derlendi.
TIDL'in kendisi tekrarlanabilir değil: eski betiğin iki çalıştırması arasında `subgraph_0_tidl_net.bin`
1.349.708 baytın 933'ünde farklı (eski ↔ yeni: 911 bayt). Bu dosya ve `tempDir/` altındaki başarım benzetimi
dosyaları dışında yeni betiğin raporu eskiyle aynı (zamanlamalar hariç); `allowedNode.txt`,
`onnxrtMetaData.txt`, `subgraph_0_tidl_io_1.bin` ve kalibrasyon istatistikleri üç derlemede bayt bayt aynı, ilk
üçü `model/manifest.json`'daki SHA256 ile aynı.

Jüri modeli bu üç derlemeye ek olarak iki kez daha derlendi (klasörler `omp1_a`, `omp1_b`; hangi ortam ayarıyla
yapıldıkları raporlara yazılmadı, klasör adı bir OMP_NUM_THREADS=1 denemesini düşündürüyor). Seçenekler,
kalibrasyon ve rapor (zamanlamalar ve artefaktlar dışında) diğerleriyle aynı; onlar da tekrarlanmadı:
`subgraph_0_tidl_net.bin` ilk eski derlemeden 559 ve 938 baytta, birbirinden 924 baytta farklı. Beş derlemenin
beşinde de bu dosyanın SHA256'sı farklı, hiçbiri `model/` ile aynı değil; diğer üç dağıtım dosyası beşinde de
`model/manifest.json` ile aynı (`batch1_ek_derlemeler.json`). Yan bulgu: jüri modelinin
`subgraph_0_tidl_net.bin` dosyası yeniden derlemeyle SHA256 düzeyinde yeniden üretilemez.

## Paket karta nasıl gider (karar)

Paket 10.768.242 bayt sıkıştırılmış, 30.946.108 bayt açık (`bundle_manifest.json`). Bu boyutta ikili dosya repoya
(ve resmî depoya açılacak PR'a) konmaz. Bunun yerine:

1. Paket oturumdan hemen önce bilgisayardan kartın ev dizinine **scp** ile kopyalanır:
   `scp ~/code/tiny-aero-data/tidl_out/scaling/bundle/tidl_scaling_bundle.tar.gz <kullanici>@<kart>:`
   (aynı dosyanın uzak bir x86 sunucuya kopyası 7 s sürdü; kart bağlantısı farklı olabilir).
2. `scripts/tidl_scaling_session.sh` paketin SHA256'sını repodaki `bundle_manifest.json` ile, açtıktan sonra 72
   dosyanın her birini tek tek denetler; tutmazsa hiçbir şey ölçmeden çıkar (kod 3).
3. Paket `/tmp` altında geçici bir klasöre açılır; betik çıkarken açılmış kopyayı her durumda siler. Paketin
   kendisini yalnızca oturum başarılıysa (çıkış 0) ve `--keep-bundle` verilmediyse siler; başarısız bir
   oturumdan sonra paket yeniden denemek için ev dizininde kalır (betik bunu yazar), yeniden scp gerekmez.

Yalnızca web terminali varsa paket aktarılamaz (base64 ile ~14 MB metin pratik değil); bu oturum ssh/scp ister.
Paket tekrarlanabilirdir (sıralı girdiler, `mtime` 0): `scaling_grid.py bundle` aynı derleme çıktısından aynı
SHA256'yı üretir.

## Kuru çalıştırma (kart dışı)

`TINY_AERO_DRY_RUN=1 bash scripts/tidl_scaling_session.sh` geliştirme makinesinde (kart değil; TIDL denenmez,
yalnızca CPU yarısı) gerçek paketle uçtan uca çalıştı: paket denetimi 1 s, ölçüm 103 s, rapor 1 s, toplam
105 s; paket ve açılmış kopya silindi (`kuru_calistirma_oturum.json`). Kartta TIDL yarısı da ölçüleceği ve
A53 çekirdekleri daha yavaş olduğu için süre bunun üstünde olur; tahmin bütçeyle yapılır (aşağıda).
(Bu dosyadaki `planlanan_olcum_ust_siniri_s` alanının adı betikte sonradan `planlanan_olcum_tahmini_s` oldu;
değer aynı yöntemle hesaplanır.)
Ayrıca ölçüm döngüsünün TIDL dalı x86 TIDL imajında (Python 3.10.12, onnxruntime 1.15.0) 13 varyantın 13'ünde
TIDL oturumu açtı (`yazilim_sinamasi_x86.json`).

## Kart oturumu planı (1 saatlik uzaktan erişim randevusu)

Ön koşul: bu dal karttaki klonda olmalı (birleştirilip `git pull`, ya da dalın kendisi). Kart kuralları: `/boot`
ve imaj değiştirilmez; yalnızca her randevuda zaten yapılan Edge AI kurulumu (`remote_session.sh --setup`)
kullanılır; betik paket kurmaz, yeniden başlatmaz; oturum sonunda geçici dosya bırakılmaz.

| Adım | Komut | Süre (tahmin) |
|---|---|---|
| 1 | Bilgisayarda: paketi kopyala (`scp ... tidl_scaling_bundle.tar.gz <kullanici>@<kart>:`) | ≤ 1 dk |
| 2 | Kartta: `cd <klon>/takimlar/0rce && git pull` | ≤ 1 dk |
| 3 | `sudo bash scripts/remote_session.sh --setup` (kod 10 ise `sudo systemctl reboot`, yeniden bağlan, tekrar) | 5 dk (reboot ile 10–15 dk) |
| 4 | `bash scripts/tidl_scaling_session.sh --plan`, sonra `sudo bash scripts/tidl_scaling_session.sh` (başarısız olursa paket kalır; aynı komutla yeniden denenir, önceki çıktı `tidl_olcekleme_onceki_<saat>` olarak saklanır) | ~19,5 dk (1170 s tahmin) |
| 5 | Betiğin yazdığı `tar czf ...` komutu, bilgisayarda `scp` ile al, `benchmarks/` altına aç | ≤ 2 dk |
| 6 | Kartta: sonuç arşivini sil (`rm ~/olcekleme_<tarih>.tar.gz`); paket kaldıysa onu da sil (`rm ~/tidl_scaling_bundle.tar.gz`); `ls /tmp/tiny-aero-olcekleme.*` boş olmalı | < 1 dk |
| | **Toplam** | **~40 dk** (reboot dahil; tahmin) |

Ölçüm süresi **tahmini**: 13 varyant × 2 arka uç × (2 koşul × 15 s bütçe + ~15 s alt süreç/oturum açma/yük
başlatma) = 1170 s. Bu bir üst sınır değildir: ön kayıtlı "en az 20 zamanlı çağrı" kuralı, tek çağrısı
0,75 × bütçe / 20 s'den uzun süren bir varyantta koşulu bütçeden uzun tutar. Böyle olabilecek tek varyant CPU'da
w8_b32'dir (çağrı başına 23.758.336 × 32 ≈ 760 MMAC). Kaba bir tahmin (ölçüm değil): jüri modeli kartın CPU'sunda
943.488 MAC'lik pencereyi boşta p50 0,887 ms'de işledi (`benchmarks/o1_2026-12-14/`), yani ~1,06 GMAC/s; MAC başına
hız aynı kalırsa w8_b32 CPU çağrısı ~0,7 s, 20 çağrı ~14 s, ısınma ~4 s: koşul başına ~18–19 s, 15 s bütçeyi
~4 s aşar (boşta + yük altında ~+7 s veya daha fazla). `--budget-s 10`'da aşım koşul başına ~7 s olur. Diğer
varyantlar (en yavaşı w8_b8 ve w4_b32, ~190–196 MMAC/çağrı) 20 çağrıyla bütçeye sığar. Kesin sınır alt
süreç zaman aşımıdır: bir (varyant, arka uç) 4 × bütçe + 240 s (300 s) sonra öldürülür ve "hata" olarak yazılır; en kötü durumda 13 × 2 × 300 = 7800 s (yalnızca takılmada). Zaman
daralırsa `--budget-s 10` (tahmin: 910 s) kullanılır; bütçe dışında hiçbir ön kayıtlı kural değişmez.

Kartta ölçülecekler (`scripts/tidl_perf.py` varyant döngüsü, varyant ve arka uç başına):

- p50 ve p99 gecikme, boşta ve 3 çekirdek meşgulken (çağrı başına ve pencere başına = çağrı / batch);
- pencere başına süreç CPU süresi; TIDL/CPU oranı (p50, p99, süreç CPU);
- oturumda `TIDLExecutionProvider` etkin mi; TIDL açılamayan, çöken ya da takılan varyant sonuç olarak yazılır;
- **TIDL ↔ CPU çıktı denetimi** (ön kayıttan sonra eklendi, bilgi amaçlı, kesişim kararına girmez): her sondanın
  TIDL alt sürecinde, zamanlı ölçümlerden sonra, sabit girdili (tohum 1) tek çağrıda toplam ve konum başına fark,
  argmax uyumu ve bir sıra kaydırma farkı (`olcekleme_perf.json` → `cikti_denetimi`; `OZET.md`'de ayrı tablo).

Oturum sonunda betik `training/tidl/scaling_grid.py report` ile `OZET.md` ve `olcekleme_ozeti.json` yazar
(ADR-0025 kesişim kuralı; boşta birincil, yük altında ikincil; sonuç satırında "uygun sonda n/12" ve kurala
girmeyen her sonda, bozuk sonda klasörü dahil, "dışarıda kalan" listesinde). Kartta matplotlib yoksa oran grafiği bilgisayarda
aynı komutla üretilir:
`python3 training/tidl/scaling_grid.py report --perf benchmarks/o1_<tarih>/tidl_olcekleme/olcekleme_perf.json --out benchmarks/o1_<tarih>/tidl_olcekleme`.
Kesişim bulunmazsa sonuç "bu ızgarada kesişim yok" diye raporlanır.
