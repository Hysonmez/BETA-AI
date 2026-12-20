# Kart paketinin donanımsız testi (2026-12-20)

`o1-tidl-cozum.tar.gz` (test edilen SHA-256 `51bfcb316c41263de7fd836849997aa9d9bb8ae4da7d87004be9fa932a86f4ab`) PC'de, TIDL 11_00_00_00 x86 emülasyonunda çalıştırıldı. Remoteproc ve dmesg sahte kayıtlarla verildi. Karta bağlanılmadı; yeniden başlatma, remoteproc ve IPC işlemi yapılmadı.

```powershell
docker run --rm --shm-size=2g -v <tidl-derleme>:/is:ro -v <paket-cozum>:/pc:ro -v <cikti>:/cikti -v <bu klasör>:/test:ro `
  tidl-derle:11_00_06_00 bash /test/kart_disi_test.sh <paket_sha256>
```

Sonuç: 16 denetim geçti, 0 kaldı (`sonuc/test_ozet.txt`).

Son paket `868b58c15d4c6f337eaf06cac9ff5da47629265b0a4e7b761bc1cd19ed18ec19` yalnız `KART_PLANI.md` içindeki bir teşhis satırıyla farklıdır. Bu paket Linux kapta yeniden açıldı; tar SHA-256, `MANIFEST.sha256`, `bash -n` ve `py_compile` geçti.

| Test | Senaryo | Beklenen ve görülen |
|---|---|---|
| Paket | tar SHA-256, `MANIFEST.sha256` (714 dosya), `bash -n`, `py_compile` | geçti |
| T01 | Geçersiz aday veya çekirdek | çıkış 2, sonuç klasörü yok |
| T02 | Paket dosyası değişmiş | `PAKET_BUTUNLUK_HATASI`, C7x'e iş yok |
| T03 | dmesg'de mailbox hatası | `G0_BASARISIZ`, C7x'e iş yok |
| T04 | C7x_2 `running` değil | `G0_BASARISIZ`, C7x'e iş yok |
| T05 | Kalıcı D durumunda kullanıcı süreci; `[kworker]` sayılmaz | `d_durumu=1`, `G0_BASARISIZ` |
| T06 | Aynı açılışta önceki koşu `BASARILI`, başka açılışta yarım koşu | engel yok, G0'a ulaşır |
| T07 | CPU dönüşü: `allowedNode.txt` 0 alt graf | `tidl_aktif=false`, tüm düğümler CPU'da, `G2_BASARISIZ` |
| T08 | T07'den sonra aynı açılışta tekrar | `AYNI_ACILIS_ENGELI`, G1 çalışmaz |
| T09 | Süreç TERM'i yok sayar | 120 s sonra TERM, 20 s sonra KILL; toplam 164 s, süreç kalmadı |
| T10 | KILL sonrası süreç D durumunda kalır (`ps` benzetimi) | `SUREC_KALDI`, `kalan_surecler.txt`, betik 170 s'de bekleme yapmadan durdu |
| T11 | Tam akış `aday_a 2` | `BASARILI`; G1/G4 42/42, G2 8/8 `In`/`done`; G3b'de 2 alt graf × 403 çağrı TIDL'de |
| T12 | `tidl_aktif=false` olan ölçüm ve CPU klasörü yerine TIDL klasörü | ikisi de çıkış 1, karşılaştırma yazılmadı |
| T13 | CPU `tespit()` 301 görüntü | doğru/fazla/kaçan 1296/2/1, `degerlendir.py` ile aynı (F1 0,99884) |

T11 sayıları (aynı 341 görüntü, `tespit()`, eşik 0,50):

| Küme | CPU F1 | TIDL A F1 | CPU uçtan p95 | TIDL uçtan p95 | VmHWM CPU / TIDL |
|---|---|---|---|---|---|
| kutu-test-seti (301, teslimdeki `test-seti` ile aynı) | 0,99884 | 0,99614 | 28,1 ms | 2600 ms | 147,7 / 193,7 MiB |
| test-seti (40, `o1-aktarim`) | 0,99035 | 0,98693 | 28,8 ms | 2613 ms | aynı süreç |

TIDL süreleri x86 emülasyonudur; kart hızını göstermez. CMA ölçümü PC'de yoktur; kartta `meminfo` içinden okunur. `tespit()` her iki modda da 59 ek model çağrısı yaptı.

Bu test şunları kanıtlamaz: kart firmware'inin bu artefaktları çalıştırması, C7x kilitlenmesinin gerçek davranışı, kart ORT profilinde düğüm adlarının aynı olması, gerçek zoo artefaktları (PC'de yerine V19 aday A kondu).

`sonuc/` altında 300 KB'tan küçük çıktılar vardır. Profil JSON'ları ve `debug_level=1` zoo logları repo dışında kaldı; hepsinin SHA-256 özeti `sonuc/tum_ciktilar_sha256.txt` içindedir.
