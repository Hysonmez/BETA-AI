# O1 C7x/TIDL kart planı (2026-12-20)

Bu plan yalnız organizatör onaylı yeniden başlatmadan sonra uygulanır. Yeniden başlatmayı, remoteproc durdurma/başlatmayı ve IPC yankı testini bu paket yapmaz. CPU yolu (`~/o1-aktarim`, `~/dup4`) değiştirilmez; paket kendi kopyalarıyla ayrı klasörde çalışır.

## Aktarım

```bash
scp o1-tidl-cozum.tar.gz <kart>:~/
ssh <kart> 'sha256sum o1-tidl-cozum.tar.gz && tar -xzf o1-tidl-cozum.tar.gz && cd o1-tidl-cozum && sha256sum -c MANIFEST.sha256 --quiet && echo OK'
```

Beklenen paket özeti `paket_sha256.txt` içindedir.

## Çalıştırma

```bash
cd ~/o1-tidl-cozum
sudo -n env HOME=$HOME bash calistir.sh aday_a 2
```

`aday_a`: V19, TIDL araçları 11_00_00_00, saf 8-bit, kod çözme ARM'da, 2 alt graf.
`aday_b`: `aday_a` + C2PSA dikkat zinciri (MatMul, Softmax, Transpose) ARM'da, 3 alt graf.
`2`: yalnız C7x_2 (`core_number=2`). C7x_1'e iş gönderilmez; takılma olursa C7x_1 ve CPU yolu etkilenmez.

Bir onaylı açılışta tek aday, tek kez çalışır. Betik aynı açılışta (`boot_id`) C7x'e iş göndermiş ve `BASARILI` yazmamış bir kayıt görürse `AYNI_ACILIS_ENGELI` ile durur. Otomatik tekrar, aday değiştirme veya IPC müdahalesi yoktur.

## Kapılar

| Kapı | İş | Süre sınırı | Geçme koşulu |
|---|---|---|---|
| — | `MANIFEST.sha256` ve aynı açılış engeli | yok | paket bütün, aynı açılışta yarım kalmış veya başarısız kayıt yok |
| G0 | Salt okunur durum: dmesg sayaçları, 2 s arayla iki örnekte de D durumunda olan kullanıcı süreçleri, remoteproc durumu, firmware ve kütüphane SHA-256 | yok (IPC yok) | mailbox hatası 0, rpmsg zaman aşımı 0, kalıcı D durumu 0, iki C7x `running` |
| G1 | Resmî zoo modeli (YOLOX nano lite 416) C7x_2'de 21 çağrı, `debug_level=1` | 120 s | çıkış 0; `In`/`done` sayıları eşit ve ≥ 21; profilde her alt graf 21 kez TIDL'de; dmesg temiz |
| G2 | V19 adayı tek görüntü, ilk çağrı + 2 ısınma + 1 ölçüm, `debug_level=1` | 120 s | çıkış 0; `In` = `done` > 0; profilde her alt graf 4 kez TIDL'de (`tidl_aktif`); dmesg temiz |
| G3a | Aynı 341 görüntü (40 + 301), yalnız CPU, ayrı süreç, jüri yolu `tespit()` | 1500 s | çıkış 0 |
| G3b | Aynı 341 görüntü, TIDL, `debug_level=0`, ayrı süreç, `tespit()`; ardından `v19_karsilastir.py` | 900 s | çıkış 0; her alt graf her model çağrısında TIDL'de (344 + `tespit` ek çağrıları); dmesg temiz; karşılaştırma çıkışı 0 |

`kutu-test-seti` (301) teslimdeki `test-seti` ile aynıdır; `aktarim/src/vision/runtime.py` teslimdeki dosyanın kopyasıdır. G3'teki F1 bu yüzden `degerlendir.sh` ile aynı yoldan hesaplanır. `tespit()` rulman bulunmayan karelerde modeli 2–4 kez çalıştırır; FPS ve p95 bu ek çağrıları içerir.
| G4 | Zoo tekrar, C7x_2 hâlâ sağlıklı mı | 120 s | G1 ile aynı |

`tidl_aktif`: ORT profilinde `TIDLExecutionProvider` sağlayıcılı `*_kernel_time` düğümleri sayılır. Alt graf sayısı `allowedNode.txt` ile, her alt grafın çağrı sayısı toplam `run` sayısıyla eşleşmezse sonuç başarısızdır. Böylece artefakt okunamadığında veya alt graf CPU'ya döndüğünde TIDL sonucu yazılmaz; `v19_karsilastir.py` da `tidl_aktif` doğru değilse çalışmaz.

Her kapıdan sonra `00_pasif_durum.sh` yeniden çalışır. Bir kapı geçmezse betik durur, `karar.txt` yazar, son pasif kaydı alır ve C7x'e başka iş göndermez.

Süre sınırı aşılırsa süreç grubuna TERM, 20 s sonra KILL gönderilir. Süreç 10 s içinde yine bitmezse (D durumu) PID `kalan_surecler.txt` dosyasına yazılır ve betik beklemeden durur. Tekrar `kill` denenmez.

## Takılma olursa

Yapılmaz: `vx_app_arm_ipc.out`, `echo stop > /sys/class/remoteproc/...`, ikinci TIDL denemesi, D durumundaki süreçlere tekrar tekrar `kill`. Önceki oturumda iki D durumu süreci bu adımlardan doğdu. Önceki takılmalarda mailbox hataları ancak IPC testlerinden sonra dmesg'e düştü; bu yüzden aynı açılışta G0'ın temiz görünmesi C7x'in sağlıklı olduğunu kanıtlamaz.

Yapılır: `sonuc/<zaman>-<aday>-c2/` klasörü PC'ye alınır. Kurtarma için yeniden organizatör onaylı başlatma istenir.

## Teşhis

G2 logunda `In TIDL_subgraphRtInvoke` ve `TIDL_subgraphRtInvoke done` satırları sayılır. Her `run` önce alt graf 0'ı, sonra alt graf 1'i çağırır.

Dayanak (repoda `o1-sonuclar/2026-12-20-1640-c7x-tidl-cozum/analiz/aday_karsilastir.json`): alt graf 0, 16-bit kilitlenen artefakt (`bas16`), A ve B'de aynı 112 ONNX düğümü, aynı 120 TIDL katmanı ve aynı `io.bin`; yalnız `net.bin` baytları farklı. Dikkat zinciri alt graf 0'da yok, A'da alt graf 1'de (16 katman). B'de MatMul, Softmax ve Transpose ARM'a alındı; B'nin alt graf 1'i 9 düğümlük qkv bloğu, alt graf 2'si dikkat sonrası kısım. 20 Aralık 16:04 kilitlenmesinde (`bas16`, 11_00_06_00) tek `In` satırı vardı, `done` yoktu.

| Gözlem | Yorum | Sonraki onaylı açılışta |
|---|---|---|
| G0 geçmez | Açılış temiz değil | TIDL denenmez; organizatöre bildirilir |
| G1 başarısız, `In`/`done` eşit değil veya süre aşımı | Kart/firmware veya EP sorunu; V19 ile ilgisiz | V19 denenmez; firmware ve kütüphane sürümleri organizatöre sorulur |
| G1: `In` = `done` ≥ 21, çıkış 1, `tidl_aktif` yanlış | C7x çalıştı; kart ORT profilindeki düğüm adı veya `provider` alanı PC'den farklı | Kart sorunu değildir. `g1_zoo_profil_*.json` ile denetim düzeltilir, paket yeniden doğrulanır |
| G2: `In`=1, `done`=0 | Alt graf 0'ın ilk çağrısında takılma; `bas16` ile aynı yer. Araç sürümü değişikliği sorunu çözmedi | B denenmez (alt graf 0 yapısı aynı). Araç/firmware eşleşmesi ve float giriş incelenir |
| G2: `In`=2, `done`=1 | Alt graf 1'de takılma; dikkat zinciri en güçlü aday | `calistir.sh aday_b 2` |
| G2: `done`≥2 ama `tidl_aktif` yanlış | TIDL çalıştı ama profil beklenen sayıda değil | Sonuç TIDL diye raporlanmaz; profil ve `allowedNode.txt` incelenir |
| G2 geçer, G3b veya G4 başarısız | Uzun süreli çalışma veya bellek sorunu | `pasif_*`, `g3_tidl.log` ve `kalan_surecler.txt` incelenir |
| Hepsi geçer | V19 TIDL çalışıyor | `karsilastirma.json` raporlanır: F1, FPS, p95, VmHWM, CMA |

## Sonuç alma

```powershell
scp -r <kart>:~/o1-tidl-cozum/sonuc/<klasor> <repo>/takimlar/dup4-t3-gemstone/o1-sonuclar/2026-12-20-1640-c7x-tidl-cozum/kart-sonuc/
```

`ham_*.npz` dosyaları büyükse repoya alınmaz; `sha256.txt` içinde özetleri durur.
