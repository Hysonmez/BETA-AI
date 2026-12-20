# ADR-0026 sonuçları: hızlandırıcıyı haklı çıkaran geniş model (kart dışı)

Ön kayıt ve yorum: [`docs/adr/0026-wide-model-accelerator.md`](../../../docs/adr/0026-wide-model-accelerator.md)
(ön kayıt commit'i b9f7241, eğitimden önce). **Sonuç olumsuz:** iki aday da (A) kuralını geçti, ikisi de (C) INT8
emülasyon uyumunda 0,99 eşiğinin altında kaldı. Seçilen aday yok; isteğe bağlı model klasörü eklenmedi. Jüri modeli
(`model/`), varsayılan model klasörü ve sensör zinciri değişmedi. Test verisi hiçbir adımda okunmadı (eğitim
konteynerine yalnızca `train`/`val` dosyaları bağlandı).

| Dosya | İçerik |
|---|---|
| `referans_e08yfw.json` | E08yfw (jüri tarifi) tohum 1–3 referansı ve eşikler; `runs/` altındaki mevcut dosyalardan, eğitimden önce |
| `karar_a_c.json` | Aday başına tohum tablosu (val macro F1, flip180x, rot_random, MAC, eğitim süresi, veri SHA256), (A), (B) "koşulmadı", (C), seçim |
| `saglamlik.json` | `training/robustness.py` çıktısı (6 aday koşusu + E08yfw yeniden hesap; E08yfw kayıtlı değerlerle farkı 0,0) |
| `derleme/E09w2/`, `derleme/E09w4/` | TIDL derleme raporu (`compile_report.json`) ve x86 emülasyon karşılaştırması (`emulate_report.json`) |
| `bundle_manifest.json` | Kart paketi (`wide_model_bundle.tar.gz`, 1.568.897 bayt) SHA256 listesi; paket repoda değil |
| `kuru_calistirma_arm64/` | Kart betiğinin ARM64 konteynerde `--dry-run` ham çıktıları, değiştirilmeden (kart DEĞİL; CPU sayıları genel amaçlı sunucudan, kullanılmaz) |

## (A) Doğruluk ve sağlamlık (doğrulama bölmesi)

Eğitim: derleme/eğitim sunucusunda Docker (`tiny-aero-train:py310-torch251`), 3 paralel konteyner × 2 CPU, 2 iş
parçacığı; ön kayıt commit'i b9f7241'den sonra. Koşu dosyaları (`run.json`) commit'i kaydetmedi (`git_sha` =
`unknown`, kod konteynere `.git` olmadan kopyalandı); sıra yalnızca dosya zaman damgalarıyla destekleniyor (ADR
"Plandan sapmalar" 5). Eğitim/doğrulama SHA256'ları E08yfw ile aynı (`karar_a_c.json`).

| Aday | MAC/pencere | Parametre | Tohum | val macro F1 | flip180x | rot_random | Eğitim (s) |
|---|---|---|---|---|---|---|---|
| E09w2 (32-64-128) | 1.614.208 | 36.995 | 1 | 0,9443 | 0,9278 | 0,7374 | 391 |
| | | | 2 | 0,9292 | 0,9116 | 0,7470 | 378 |
| | | | 3 | 0,9146 | 0,9059 | 0,7608 | 391 |
| | | | **ort.** | **0,929347** | **0,915087** | **0,748413** | |
| E09w4 (64-128-256) | 6.112.000 | 143.619 | 1 | 0,9376 | 0,9335 | 0,7751 | 882 |
| | | | 2 | 0,9321 | 0,9325 | 0,7417 | 883 |
| | | | 3 | 0,9244 | 0,9160 | 0,7411 | 883 |
| | | | **ort.** | **0,931384** | **0,927346** | **0,752645** | |
| Eşik (E08yfw) | 940.320 | 21.219 | | ≥ 0,918554 | ≥ 0,904132 | ≥ 0,733367 | |

(A): **E09w2 geçti, E09w4 geçti.** Paketlenen tohum (en yüksek val F1): ikisinde de tohum 1.

## (B) LOMO

Ön kayıtta "bu çalışmada koşulmaz" diye yazıldı; koşulmadı, karara girmedi. İsteğe bağlı modelin bir-motor-dışarıda
genellemesi ölçülmedi.

## (C) INT8 TIDL derlemesi (x86, kart dışı)

edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version=11_00_00_00`, batch 1, 8 bit, 64 kalibrasyon karesi (adayın
kendi eğitim bölmesi kalibrasyonu, 120 pencere), jüri modeliyle aynı ayarlar (`training/tidl/run_on_host.sh`).
Emülasyon girdisi `val_emul_258` adayın manifestiyle yeniden üretildi; SHA256 mevcut dosyayla aynı çıktı
(`129fddc4…`, normalizasyon istatistikleri aynı).

| Aday | Alt-graf | C7x düğüm | Emülasyon argmax uyumu (n=258) | En büyük fark / logit aralığı | (C) |
|---|---|---|---|---|---|
| E09w2 | 1 | 11/11 | **0,9574** (247/258) | 2,747 / 0,254 | **geçmedi** |
| E09w4 | 1 | 11/11 | **0,9767** (252/258) | 2,062 / 0,217 | **geçmedi** |
| jüri modeli (bilgi, `model/manifest.json`) | 1 | 14/14 | 0,9922 | 2,046 | – |

Uyumsuzluklar sınıf sayılarında normal ↔ anormal titreşim arasında kayıyor; darbe sınıfı sayısı (86) CPU ve
emülasyonda aynı (`emulate_report.json` → `argmax_class_counts_*`).

**Seçim: yok → sonuç olumsuz.** Kurala göre model klasörü eklenmedi.

## Kart oturumu (bilgi amaçlı; karar değişmez)

Kart betiği hazır ve paket listesi `"bilgi_amacli": true` taşır: iki aday da kart dışı A–C'yi geçmediği için kartta
yapılacak ölçüm yalnızca bilgidir (ör. kartta TIDL ↔ CPU uyumunun emülasyondakiyle aynı olup olmadığı ve eğitilmiş
geniş modellerde TIDL/CPU gecikme oranı). Kural D'nin sonucu ne çıkarsa çıksın ADR-0026'nın sonucu değişmez.

```
# bilgisayarda (paket ~/code/tiny-aero-data/tidl_out/wide_model/ altında; repoda değil):
scp ~/code/tiny-aero-data/tidl_out/wide_model/wide_model_bundle.tar.gz <kullanici>@<kart>:
# kartta, takım klasöründen:
sudo bash scripts/remote_session.sh --setup        # her randevuda; Edge AI yoksa kurulum + gerekirse reboot
sudo bash scripts/board_wide_model_check.sh        # ölçüm -> benchmarks/o1_<tarih>/genis_model/
bash scripts/board_wide_model_check.sh --plan      # yalnızca süre planı
```

Kural D kararı paketteki her aday için yazılır: `karar_E09w2.json`/`OZET_E09w2.md` ve `karar_E09w4.json`/
`OZET_E09w4.md`; `karar.json`/`OZET.md` paket listesindeki aday (E09w2) için aynı dosyanın kopyasıdır. Paket yalnızca
başarılı bir kart oturumundan sonra silinir; `--dry-run`'da hiç silinmez.

Plan (betiğin kendi tahmini, ölçüm değil): 3 model (2 aday + jüri çapası) × 2 arka uç, gecikme ~270 s, uyum ~270 s;
kesin üst sınır 3600 s (yalnızca takılmada). Paket SHA256'sı denetlenir, paket `/tmp` altında geçici klasöre açılır
ve çıkışta silinir; paket kurulmaz, reboot yapılmaz, `/boot`'a dokunulmaz.

**ARM64 kuru çalıştırma (kart DEĞİL):** `kuru_calistirma_arm64/`, betiğin ham çıktıları (yol temizliği betiğin
kendisinde; dosyalar elle değiştirilmedi). ARM64 doğrulama sunucusunda `tiny-aero-arm64:ubuntu2204` konteyneri
(`--network none`, `--cpus 1.5`), gerçek paketle (SHA256 `8862998c…`) `--dry-run`: `paket_denetimi.json` paket
tuttu (14 dosya); `genis_perf.json` 3 modelin yalnızca CPU yarısı, TIDL "atlandı"; `uyum_*.json` yalnızca CPU yarısı;
`karar_E09w2.json`, `karar_E09w4.json` (ve `karar.json`) "geçerli değil, sonuç yok", bilgi amaçlı; `oturum.json`
toplam 7 s, `repo_commit` `unknown` (konteynerde `.git` yok; kod commit 2abee21'den `git archive` ile). Konsolda
"paket duruyor" yazdı ve paket koşudan sonra yerindeydi; açılmış kopya silindi. `genis_perf.json` ve `konsol.txt`
içindeki CPU gecikmeleri genel amaçlı bir ARM64 sunucudan gelir; O1 sayısı değildir ve hiçbir yerde kullanılmaz.

## Üretim

```
python -m training.wide_model reference                                   # referans_e08yfw.json (eğitimden önce)
python -m training.run_experiments --only E09w4,E09w2 --seeds <s> --jobs 1 --threads 2   # sunucu, Docker, s=1,2,3
python -m training.robustness --run runs/E09w2_s1 ... --run runs/E08yfw_s3                # sunucu, Docker
python -m training.package_model --run runs/E09w<k>_s1 --version tmn-w<k>-375hz-dcyf-v1 --model-dir <pkg> --calib-out <dir>
python -m training.make_val_emul --manifest <pkg>/manifest.json --out <dir>
TIDL_HOST=<sunucu> RUN_NAME=adr26_E09w<k> training/tidl/run_on_host.sh <pkg>/tinymotionnet.onnx <calib.npy> <out> 64 8 <val_emul_258.npy>
python -m training.wide_model evaluate --runs <runs> --robustness <runs>/robustness.json --compile E09w2=<out2> --compile E09w4=<out4>
python -m training.tidl.install_artifacts --compile-dir <out> --model-dir <pkg>          # paket içindeki model klasörü
python -m training.wide_model bundle --model E09w2=<pkg2> --model E09w4=<pkg4> --candidate E09w2 --informational
```

Ağırlıklar, paketlenmiş adaylar, derleme artefaktları ve kart paketi repoda değildir
(`~/code/tiny-aero-data/adr26/`, `~/code/tiny-aero-data/tidl_out/wide_model/`).
