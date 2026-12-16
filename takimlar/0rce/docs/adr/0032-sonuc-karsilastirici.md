# ADR-0032: Jürinin koşusunu commit'li O1 referansıyla dosya dosya karşılaştırma (`sonuc_karsilastir.py`, ön kayıt)

- Durum: Kabul (araç ve kart dışı araç doğrulaması tamam; ilk ileriye dönük kart koşusu 2026-12-16: AYNI). Bu belge, kuralı
  uygulayacak betik (`scripts/sonuc_karsilastir.py`) ve testleri yazılmadan **önce** commit edildi (`3c485bc`; araç
  `e11a387`). "Karar" bölümündeki kural ve
  toleranslar sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümündeki "Plandan sapmalar"da
  gerekçesiyle yazılır.
- İlgili: `degerlendir.sh` ve `src/tiny_aero/evaluate.py` (resmî çıktılar: `sonuc.json`, `sonuc_meta.json`,
  `tahminler.csv`), `olcum/calistir.py` (çıktı düzeni `sonuclar/<tarih-saat>/0rce/cikti/`, `durum.json`),
  [ADR-0005](0005-backend-policy.md) (TIDL → CPU yedeği), [LIMITATIONS md. 29](../LIMITATIONS.md) (TIDL yeniden
  derlemesi bayt düzeyinde yeniden üretilebilir değil), `scripts/quality_gate.sh` (`FROZEN_ONNX_SHA`).
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/`.

## Bağlam

Değerlendirme sayfasındaki ilk maddelerden biri, çözümün jüri tarafından "tekrar çalıştırılabilir ve aynı sonuçları
verebilir" olmasıdır. Bugüne kadar bunun kanıtı skor düzeyindedir: iki O1 koşusu aynı macro F1'i (`0.949904`)
verdi (README kanıt tablosu). Skorun aynı olması tahminlerin aynı olduğunu göstermez; jüri kendi koşusunda farklı bir
şey görürse bunun nedenini (başka model dosyası, başka test seti, başka arka uç, hızlandırıcı yazılımı farkı)
ayırt edecek bir araç da yoktur.

**Bu kural yazılmadan önce görülenler (dürüstlük notu).** Aşağıdakiler ön kayıttan **önce** biliniyordu; bu yüzden
commit'li çıktılar arasındaki karşılaştırmalar yeni bir yeniden üretilebilirlik kanıtı değil, **aracın doğrulama
testleridir**:

- Üç O1 TIDL koşusunun `tahminler.csv` dosyaları bayt düzeyinde aynıdır (SHA256 `7750a110…9a23`):
  `benchmarks/o1_2026-12-11/resmi_calistir/`, `benchmarks/o1_2026-12-11/oturum_olcumleri_r2/calistir/` ve
  `benchmarks/o1_2026-12-14/resmi_calistir_temiz/` (her biri `0rce/cikti/`). Bu, dosya özetleriyle ve bir `awk`
  karşılaştırmasıyla görüldü.
- ARM64 CPU referansı (`benchmarks/dogrulama_2026-12-14/tahminler_final_test_arm64_cpu.csv`, 2026-12-10 koşusu) ile
  TIDL çıktısı tam 8 dosyada ayrışır, hepsi `normal` ↔ `abnormal_vibration`: `ornek_0093`, `0210`, `0244`, `0293`,
  `0354`, `0403`, `0443`, `0468`. Uyum 472/480 = 0,98333; bu oran O1 koşusunun kendi `sonuc_meta.json` dosyasında
  da `tidl_cpu_argmax_uyumu` olarak kayıtlıdır. En büyük |Δgüven| 0,3157, ortalama 0,02264.
- Macro F1 `tahminler.csv`'nin `gercek` / `tahmin` sütunlarından yalnız standart kütüphaneyle yeniden hesaplanınca
  `sonuc.json` değerini verir: TIDL 0,949904, CPU 0,949951. `tahmin` her zaman argmax sınıfıdır (CSV'de "bilinmeyen"
  sınıfı yoktur) ve 480 satırın hepsinde `gecerli=1`'dir.
- `cikti/` klasörleri `.gitignore` kapsamındadır; bu yüzden O1 koşularının `sonuc.json` / `sonuc_meta.json` /
  `tahminler.csv` dosyaları şimdiye kadar commit edilmemişti (TIDL CSV'sinin değiştirilmemiş bir kopyası
  `benchmarks/dogrulama_2026-12-14/tahminler_o1_tidl.csv` olarak commit'liydi). Bu ADR ile birlikte üç O1 koşusunun
  `0rce/cikti/` dosyaları **değiştirilmeden** (`git add -f`) arşive eklenir; referansın SHA256'ları aşağıda
  sabitlenmiştir. Dosyalarda ana makine adı, ev dizini ya da IP yoktur (gizlilik taraması).

Kural bu yüzden yalnızca **gelecekteki koşular** için gerçekten ileriye dönüktür: jürinin kendi koşusu ve bir sonraki
kart randevusunda `sudo python3 olcum/calistir.py --takim 0rce` ile alınacak koşu.

## Hipotez

H1: Jürinin (ya da bir sonraki kart randevusunun) aynı commit ve aynı model dosyalarıyla O1 üzerinde TIDL ile aldığı
resmî koşu, commit'li O1 referansıyla dosya dosya **aynıdır** (480/480 aynı tahmin, güven farkı 0,0000, aynı F1).
CPU yedeğine düşen bir koşu ise CPU referansıyla aynıdır ve TIDL referansından yalnızca bilinen 8 sınır dosyasında
ayrışır.

## Genel kurallar

- **Jüri yolu değişmez.** `degerlendir.sh`, `olcum/` davranışı, `model/`, `test-seti/`, varsayılan canlı davranış ve
  `quality_gate.sh`'deki dondurulmuş SHA256'lar değişmez. Araç yeni, salt okunur ve isteğe bağlıdır; hiçbir dosyaya
  dokunmaz (yalnızca `--json` verilirse o dosyayı yazar).
- **Yeni çıkarım yok, test kümesi okunmaz.** Araç `test-seti/` dosyalarını açmaz; yalnızca bir koşunun yazdığı üç
  çıktı dosyasını, commit'li referans dosyalarını ve `model/` dosyalarının özetlerini okur. Bu ADR kapsamında test
  setinde yeni koşu başlatılmaz; commit'li çıktılar arası karşılaştırmalar araç doğrulamasıdır.
- **Yalnız standart kütüphane.** Jüri aracı ana makinenin `python3`'ü ile çalıştırır (numpy olmayabilir): `csv`,
  `json`, `hashlib`, `argparse`, `pathlib`, `decimal`.
- **Dürüstlük.** Kart sayısı uydurulmaz; kartta koşu yapılınca yalnızca aracın yazdırdığı yazılır. Konsol dili
  nötrdür ("referansla farklı"); "hatalı" denmez. `durum.json` içindeki `commit_disi_degisiklik=true` yalnızca
  uyarıdır, kararın parçası değildir (2026-12-11 koşusu `true` idi ve yine aynı çıktıyı verdi).
- **Toleranslar koşudan sonra değiştirilmez.** Değişiklik gerekirse yeni bir ADR yazılır; bu ADR'de "Plandan
  sapmalar"a not düşülür.

## Karar (protokol, değiştirilmez)

### Komut

```
python3 takimlar/0rce/scripts/sonuc_karsilastir.py [--cikti DİZİN] [--model-dir DİZİN] [--json ÇIKTI]
```

- `--cikti` verilmezse sırayla: `$CIKTI_DIZINI` içinde `tahminler.csv` varsa o; yoksa `<repo>/sonuclar/*/0rce/cikti`
  arasında en yenisi (`olcum/calistir.py` düzeni; repo = betik klasörü/../../..; "en yeni" = README'deki 3. komutla
  aynı, `sonuclar/<x>` klasörünün değiştirilme zamanı, eşitlikte ad); yoksa `<takım>/cikti`. Hiçbiri yoksa EKSİK.
  En yeni koşu klasöründe çıktı dosyaları yoksa daha eskisine **geçilmez**, EKSİK verilir. Kardeş `../durum.json`
  varsa okunur (`commit`, `commit_disi_degisiklik`): yalnızca bilgi.
- `--model-dir` varsayılanı `<takım>/model`.
- Çıkış kodları: **0 AYNI, 1 BEKLENEN SAPMA (iki alt tür), 2 FARKLI, 3 EKSİK.**
- Konsol: Türkçe özet (karar satırı, arka uç, aynı tahmin n/480, en büyük / ortalama |Δgüven|, ΔF1, artefakt
  tablosu, farklı dosyaların listesi: ad, gerçek, referans tahmini, koşu tahmini). `--json` aynı içeriği dosyaya
  yazar. JSON'da mutlak yol yoktur: yollar takım klasörüne ya da repo köküne göre görelidir, değilse yalnızca ad.

### Sabitlenmiş referanslar (betikte sabit, burada aynı değerler)

TIDL referansı: gerçek O1, `main`'in temiz klonu, 2026-12-14, `benchmarks/o1_2026-12-14/resmi_calistir_temiz/0rce/cikti/`

| Dosya | SHA256 |
|---|---|
| `tahminler.csv` | `7750a11046e50c7be49047a2bad4bca6accc5961be0f78d54f1be3a33d839a23` |
| `sonuc.json` (macro F1 0,949904) | `f5e66d143aed08d3e4a1069cd059372428de4f522ea83192caec79664b130229` |
| `sonuc_meta.json` | `d761c6fe5f8f2c4d1e79abf25251bfbc52cd8fa3960bec53a2fc03bf293e7748` |

CPU referansı: ARM64 CPU FP32 (O1 değil), 2026-12-10

| Dosya | SHA256 |
|---|---|
| `benchmarks/dogrulama_2026-12-14/tahminler_final_test_arm64_cpu.csv` | `10d69eb8edef186a0f01baa8063c321b17a591972afed4778fe85671a46f8f8d` |
| `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` (0,949951) | `8e94c4de918d6b7bded2b9b74be8897e11199c77bc37ee33eacc542a95599703` |
| `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_meta.json` | `16e71730fcc9ef08e277e9c0f017137659f5554f5c4c2533914da49625a548cb` |

- ONNX: `3f25a9a156d0f52fd25bf34c7dd8467654e366f3574544c1d92228cee5031853` (`quality_gate.sh` `FROZEN_ONNX_SHA` ile
  aynı); model sürümü `tmn-w-375hz-dcyf-sev-v2`.
- TIDL dosyaları: `model/manifest.json` → `extra.tidl.files` (`allowedNode.txt`, `onnxrtMetaData.txt`,
  `subgraph_0_tidl_io_1.bin`, `subgraph_0_tidl_net.bin`); beklenen özetler SHA256'sı sabitlenmiş TIDL referansının
  `sonuc_meta.json` → `tidl_compile.files` alanından okunur (böylece manifest ile dosyalar birlikte değiştirilse de
  fark görünür).
- **Sınır dosyaları** (belgelenmiş TIDL ↔ CPU ayrışmaları): `ornek_0093.csv`, `ornek_0210.csv`, `ornek_0244.csv`,
  `ornek_0293.csv`, `ornek_0354.csv`, `ornek_0403.csv`, `ornek_0443.csv`, `ornek_0468.csv`.

### Denetimler

- **K0 girdi.** Koşunun `tahminler.csv`, `sonuc.json`, `sonuc_meta.json` dosyaları var ve ayrıştırılabiliyor; CSV
  başlığı tam olarak `dosya_adi,gercek,tahmin,guven,gecerli,dogrulayici_bulgulari`, 480 tekil satır; `sonuc_meta`
  içinde `backend.active` `tidl` ya da `cpu`. İki referansın tüm dosyaları var ve SHA256'ları sabit değere eşit.
  Eksik / ayrıştırılamayan dosya ya da değişmiş referans → **EKSİK**.
- **K1 artefakt.** `sha256(model/tinymotionnet.onnx)` == `manifest.onnx_sha256` == koşunun
  `sonuc_meta.onnx_sha256` == sabit değer; manifestin ve koşunun `model_version`'ı referansla aynı. Manifestteki her
  TIDL dosyası için `model/tidl/<f>` özeti manifestle ve referansın `tidl_compile.files` alanıyla aynı; koşunun
  `sonuc_meta.tidl_compile.files` alanı manifestle aynı. Uyuşmazlık → **FARKLI (artefakt)**. İstisna: CPU arka uçlu
  koşuda TIDL dosyalarının özetleri raporlanır ama kararı belirlemez (ONNX ve model sürümü belirler).
- **K2 tutarlılık.** Koşunun `gercek` / `tahmin` sütunlarından standart kütüphaneyle yeniden hesaplanan macro F1
  (3 sınıf, `src/tiny_aero/metrics.py` ile aynı tanım: gerçek ya da tahminde bulunan sınıfların F1 ortalaması,
  6 basamağa yuvarlanmış) `sonuc.json` `metrik_degeri` ile 1e-6 içinde aynı; `ornek_sayisi` == 480;
  `ek_metrikler.tidl_aktif` (1 ↔ 0) `sonuc_meta.backend.active` (`tidl` ↔ `cpu`) ile uyumlu. Uymazsa
  **FARKLI (tutarsız çıktı)**. Bu, elle değiştirilmiş bir CSV satırını yakalar.
- **K3 dosya.** Arka uca göre seçilen referansa karşı (`tidl` → TIDL referansı, `cpu` → CPU referansı): dosya adı
  kümesi aynı, her dosyada `gercek` ve `gecerli` aynı; değilse **FARKLI (farklı test seti ya da doğrulayıcı)**.
  Sonra: tahmin uyumu sayılır, farklı dosyalar listelenir, 4 basamaklı güven dizgileri üzerinden en büyük /
  ortalama |Δgüven| ve ΔF1 (koşu − referans, yeniden hesaplanmış F1'ler) bulunur. Diğer referansa karşı aynı
  karşılaştırma her zaman **ikincil, yalnız bilgi** olarak da raporlanır.

### Kural (ön kayıt; betik bu kuralı mekanik uygular)

| Karar | Koşul |
|---|---|
| **AYNI** (0) | arka uç `tidl`, K0–K2 geçti, tüm artefakt SHA256'ları eşleşiyor; TIDL referansına karşı 480/480 aynı `tahmin`, `gercek`, `gecerli`; en büyük |Δgüven| = 0,0000; ΔF1 = 0 (6 basamak) |
| **BEKLENEN SAPMA (CPU yedeği)** (1) | arka uç `cpu`, K0–K2 geçti, ONNX SHA256 ve model sürümü eşleşiyor; CPU referansına karşı 480/480 aynı `tahmin`, `gercek`, `gecerli`; en büyük |Δgüven| ≤ 0,0002 (ORT 1.15.0 ↔ 1.15.1 ya da başka bir ARM çekirdeği 4. basamakta 1–2 birim fark verebilir); |ΔF1| ≤ 1e-6. Bu durumda TIDL referansına karşı farklı dosyalar zaten tam olarak 8 sınır dosyasıdır (raporlanır) |
| **BEKLENEN SAPMA (TIDL, küçük)** (1) | arka uç `tidl`, K0–K2 geçti, tüm artefakt SHA256'ları eşleşiyor, AYNI değil; ama TIDL referansından `tahmin`i farklı dosyaların kümesi 8 sınır dosyasının bir alt kümesi ve |ΔF1| ≤ 0,01. Başka bir O1'de SDK / ürün yazılımı farkı olabilir; bu sözcüklerle raporlanır, asla AYNI denmez |
| **FARKLI** (2) | Geri kalan her şey: artefakt uyuşmazlığı, K2 tutarsızlığı, farklı dosya kümesi / etiket / `gecerli`, 8 sınır dosyası dışında farklı tahmin, aşılan tolerans. Farklı dosyaların hepsi listelenir |
| **EKSİK** (3) | Girdiler ya da referans eksik / değişmiş |

Ön kayıtta yazılan açıklama (araç yazılmadan önce): ilk plan taslağı (repoda değil) "TIDL, küçük" alt türü için
farklı tahmin kümesinin **boş olmayan** bir alt küme olmasını yazıyordu. Bu, tüm tahminleri aynı ama yalnız güveni farklı bir TIDL
koşusunu (ör. başka bir ürün yazılımında 4. basamak farkı) FARKLI'ya atardı; sınır dosyalarında karar değiştiren bir
koşuyu ise BEKLENEN SAPMA sayardı, ki bu tutarsızdır. Bu ADR'de küme **boş da olabilir** (tahminler aynı, yalnız
güven farklı → BEKLENEN SAPMA (TIDL, küçük)). Güven farkı için bu alt türde üst sınır yoktur; en büyük ve ortalama
|Δgüven| her zaman raporlanır.

### Doğrulama planı (kart dışı, bu ADR'nin sonuçları)

1. Birim testleri (`tests/test_sonuc_karsilastir.py`), yalnız commit'li dosyaların geçici kopyalarıyla:
   12-11 resmî koşu → AYNI; 12-11 r2 → AYNI; CPU referansından kurulan çıktı klasörü → BEKLENEN SAPMA (CPU yedeği) ve
   TIDL'e karşı ikincil fark tam 8 sınır dosyası; `ornek_0001` tahmini değiştirilmiş, `sonuc.json` aynı →
   FARKLI (K2); aynı değişiklik + F1 düzeltilmiş → FARKLI (sınır dışı dosya); `ornek_0210` CPU cevabına çevrilmiş +
   F1 düzeltilmiş → BEKLENEN SAPMA (TIDL, küçük); bir `gercek` etiketi değişmiş → FARKLI (test seti);
   `subgraph_0_tidl_net.bin`'de 1 bayt değişmiş → FARKLI (artefakt, dosya adı tabloda); eksik `sonuc_meta.json` →
   EKSİK; yanlış sabit referans özeti → EKSİK; sahte repo ağacında en yeni `sonuclar/*/0rce/cikti` seçimi ve JSON'da
   mutlak yol / ev dizini olmaması; betik sabitlerinin manifest ve `FROZEN_ONNX_SHA` ile aynı olması.
2. Commit'li üç çift üzerinde koşu ve JSON'ların `benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/` altına
   yazılması (yeni çıkarım yok): 12-11 ↔ 12-14 referansı, 12-11 r2 ↔ referans, ARM64 CPU ↔ referans.
3. Bir kez sanal ortamsız `/usr/bin/python3` ile ve bir kez ARM64 Ubuntu 22.04 kapsayıcısında sistem `python3`
   (3.10) ile çalıştırma (yalnız standart kütüphane kanıtı).
4. Kart (bir sonraki randevu): `sudo python3 olcum/calistir.py --takim 0rce` ardından araç. Bu gerçekten ileriye
   dönük 4. O1 veri noktasıdır; yalnızca aracın yazdırdığı yazılır. Yalnızca bu araç için test setinde ayrıca koşu
   başlatılmaz.

### Riskler ve bilinen sınırlar (ön kayıtta yazıldı)

- Başka TIDL SDK'lı bir jüri O1'i 8 sınır dosyası dışında da ayrışabilir → FARKLI. Bu dürüstçe raporlanır; araç yine
  de nedenin artefakt mı tahmin mi olduğunu gösterir.
- Araç yalnızca bir koşunun çıktılarının **birbiriyle ve referansla** tutarlılığını sınar; çıktıların gerçekten bu
  modelle üretildiğini kriptografik olarak kanıtlamaz (çıktıları ve `sonuc.json`'u birlikte tutarlı biçimde yeniden
  yazan biri K2'yi geçer, ama K3'te referanstan farkı görünür).
- K1 yereldeki `model/` dosyalarına bakar; koşu başka bir klasörden yapıldıysa `--model-dir` verilmelidir.
- TIDL yeniden derlemesi bayt düzeyinde yeniden üretilebilir değildir (LIMITATIONS md. 29); araç bunu çözmez, yalnız
  dağıtılan artefaktların her koşudan sonra özetle denetlenmesini sağlar.

## Sonuç

Ayrıntı ve dosyalar: [`benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/`](../../benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/README.md).
Araç ön kayıt commit'inden (`3c485bc`) sonra yazıldı (`e11a387`), sonra bir kez commit'li çıktılar üzerinde koşuldu;
kural, toleranslar ve sabit değerler değişmedi. **Bunlar araç doğrulamasıdır, yeni yeniden üretilebilirlik kanıtı
değildir** (Bağlam: sonuçlar önceden biliniyordu).

| Koşu | Referans | Karar (çıkış) | Aynı tahmin | En büyük / ort. \|Δgüven\| | ΔF1 | İkincil (bilgi) |
|---|---|---|---|---|---|---|
| O1 TIDL 2026-12-11 resmî | O1 TIDL 2026-12-14 | **AYNI** (0) | 480/480 | 0,0000 / 0 | 0 | CPU'ya karşı 472/480, farklı küme = 8 sınır dosyası |
| O1 TIDL 2026-12-11 r2 | O1 TIDL 2026-12-14 | **AYNI** (0) | 480/480 | 0,0000 / 0 | 0 | aynı |
| ARM64 CPU 2026-12-10 | ARM64 CPU (aynı dosyalar) | **BEKLENEN SAPMA (CPU yedeği)** (1) | 480/480 | 0,0000 / 0 | 0 | TIDL'e karşı 472/480, en büyük \|Δgüven\| 0,3157, ort. 0,022639, ΔF1 +0,000047; farklı küme = 8 sınır dosyası |

- K0–K3 üç koşuda da geçti; 11 artefakt satırının hepsi eşleşti. 2026-12-11 koşularında `commit_disi_degisiklik=true`
  uyarı olarak yazıldı, karara girmedi.
- Birim testleri (24; sağlamlık düzeltmesinden sonra 29): kuralın her dalı (AYNI, iki BEKLENEN SAPMA alt türü, K1/K2/K3 FARKLI nedenleri, EKSİK), otomatik
  bulma, mutlak yol olmaması, sabitlerin manifest / `FROZEN_ONNX_SHA` / bu ADR ile aynılığı, F1'in
  `src/tiny_aero/metrics.py` ile aynılığı, yalnız standart kütüphane içe aktarımı. Tüm test takımı 854 passed
  (düzeltmeden sonra 859).
- Yalnız standart kütüphane: macOS `/usr/bin/python3` 3.9.6 (sanal ortamsız, `-I`) ve ARM64 Ubuntu 22.04.5
  kapsayıcısında sistem `python3` 3.10.12 (`-I`, ağsız; O1 değil) bayt düzeyinde aynı JSON üretti.
- Yukarıdaki doğrulama sırasında kart ya da jüri koşusu yoktu; ilk ileriye dönük veri noktası aşağıdadır.

### Sonuç (2026-12-16 kart)

İlk ileriye dönük veri noktası: dördüncü O1 oturumunda (commit `b42e3d1`) resmî `olcum/calistir.py --takim 0rce`
`basarili`, ardından `scripts/sonuc_karsilastir.py`: **KARAR: AYNI (çıkış 0)**. 2026-12-14 referansına göre 480/480
aynı tahmin, en büyük |Δgüven| 0, ΔF1 0; K0–K3 tamam; ONNX, manifest ve dört TIDL dosyasının özetleri eşleşiyor
([`benchmarks/o1_2026-12-16/resmi_calistir/karsilastirma.txt`](../../benchmarks/o1_2026-12-16/resmi_calistir/karsilastirma.txt)).
H1 bu koşuda sağlandı (tek koşu; jürinin koşusu değildir). Yalnız aracın yazdırdığı karar yazıldı.

### Plandan sapmalar

- "TIDL, küçük" alt türünde farklı tahmin kümesinin boş olabilmesi ilk plan taslağından (repoda değil) ayrılır; araç
  yazılmadan önce, ön kayıtta gerekçesiyle yazıldı (yukarıda "Kural").
- Sonuç klasörü ilk plan taslağındaki `dogrulama_2026-12-17` yerine çalışmanın yapıldığı günün klasörü `dogrulama_2026-12-16`.
- İlk plan taslağındaki "2026-12-14 ↔ 2026-12-14" eşleşmesi yok (referansın kendisi); CPU satırında koşu ve
  referans aynı dosyalardır, bilgi değeri ikincil karşılaştırmadadır.
- Testlerde ilk plan taslağına ek olarak: yalnız güvende fark (→ TIDL, küçük), CPU koşusunda TIDL dosyası farkının kararı
  değiştirmemesi, CPU koşusunda ONNX farkının kararı değiştirmesi, bozuk başlık / eksik satır / tanınmayan arka uç
  (→ EKSİK), en yeni koşuda çıktı yoksa eskisine geçilmemesi, alt süreç olarak çalıştırma.
- Sağlamlık düzeltmesi (sonuçlardan sonra, inceleme bulgusu; kural değişikliği değil): sonlu olmayan güven
  (`nan`, `inf`) artık EKSİK verir, beklenmeyen bir hata da (ör. okunamayan model dosyası, beklenmeyen manifest
  biçimi) iz dökümüyle çıkış 1 yerine "beklenmeyen hata: <tür>" nedeniyle EKSİK (çıkış 3) verir; önceden bir çökme
  çıkış 1 ile BEKLENEN SAPMA'yla karışabiliyordu. Kural, toleranslar, sabit SHA256'lar ve üç sonuç dosyası
  değişmedi (yeniden koşuldu, JSON ve TXT bayt düzeyinde aynı). Testler 24 → 29.
