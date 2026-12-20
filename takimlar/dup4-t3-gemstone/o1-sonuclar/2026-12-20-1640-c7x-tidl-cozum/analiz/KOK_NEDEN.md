# O1 C7x kilitlenmesi: kanıt ve olası nedenler

Kart: o1-02. Kaynak kanıtlar `../../2026-12-20-1610-tidl/` ve `../../2026-12-20-1630-c7x-kurtarma/` altındadır. Bu oturumda karta bağlanılmadı; reboot, remoteproc ve IPC müdahalesi yapılmadı.

## Sürümler

| Bileşen | Değer | Kaynak |
|---|---|---|
| Kart SDK | `EDGEAI_SDK_VERSION=11_00_00`, J722S/AM67A | `2026-12-20-1400-o1-02/.../devam/tidl_ortam.txt` |
| TIDL runtime | `arm-tidl-j722s 11.0.0-2~ubuntu22.04`, `t3-onnxruntime 1.15.0-3` | aynı dosya |
| Uzak çekirdek firmware | `t3-edgeai-firmware 11.0.1` (T3 paketi, TI PSDK değil) | aynı dosya |
| DMSC/TIFS | `11.2.8--v11.02.08 (Fancy Rat)` | `dmesg_tam.txt`, `o1_remote_log_20.txt` |
| Çekirdek | `6.12.24-ti` PREEMPT_RT | `dmesg_tam.txt` |
| Kilitlenen V19 artefaktı | `artifacts_v19_8bit_bas16`, araç 11_00_06_00, 8-bit + 6 baş konvolüsyonu 16-bit çıkış | `pc-derleme/derleme_4_*.log` |
| Kartta çalışan zoo | YOLOX nano lite 416, giriş `uint8`, 1 alt graf, 283/283 düğüm, p95 10.17 ms | `kart/.../zoo_tidl.json` |
| Yeni aday A | `artifacts_v19_8bit_t110000`, araç 11_00_00_00, saf 8-bit | `pc-derleme/derleme_5_*.log` |

TI'ın resmi tablosu (`ti_belgeler/sdk_version_compatibility_table.md`) SDK 11.00 için varsayılan araç olarak `11_00_06_00`'ı verir; `11_00_00_00` tabloda yoktur. İki araç sürümünün derleme logu da hedef firmware'i `11_00_00_00` olarak yazar. Bu nedenle araç sürümü uyuşmazlığı kanıtlanmış bir neden değildir. 11_00_00_00'ın tek dayanağı, bu kartta çalıştığı görülen zoo artefaktlarıyla aynı araç olmasıdır.

## Zaman eşlemesi

Uzak çekirdek logu GTC saatini, dmesg Linux çalışma süresini kullanır. İki bağımsız noktada fark aynıdır:

- C7x_1 `IPC: HLOS is ready` GTC 154878.866 ↔ dmesg `virtio0: rpmsg host is online` 10.496 → 154868.370
- `o1_ipc_20c.txt` `TX: FAILED ... c7x_1` GTC 167694.028 ↔ dmesg `rpmsg_ctrl ... timeout waiting for a tx buffer` 12825.659 → 154868.369

Duvar saati: `remoteproc1.log` 16:29:27 ↔ dmesg `can't stop rproc` 12853.67 → açılış ≈ 12:55:13. `kart_tidl.log` 15:28:54 ile GTC 164094.66 (≈15:28:59) bu eşlemeyle 5 s içinde tutarlıdır.

| Saat | Olay | Kanıt |
|---|---|---|
| 12:55 | Açılış; iki C7x, main R5F ve MCU R5F firmware yüklendi, açılış yankı testi `[P]` | `dmesg_tam.txt` 9.5–10.5 s, `o1_remote_log_20.txt` |
| 15:28:59 | V19 `bas16`, varsayılan çekirdek (C7x_1), `tidl_dogrula.py`; 25 dk futex beklemesi | `kart_tidl.log` |
| 15:55:44 | Zoo, C7x_1: `TIDL_subgraphRtCreate` sonrası ilerlemedi | `adim/zoo_saglik.log` |
| 16:01:08 | İlk mailbox taşması, yalnız C7x_1 (7e000000.dsp) ×41 | dmesg 11154 |
| 16:01:48 | IPC yankı: C7x_1 yanıt yok, C7x_2 ve mcu2_0 yanıt veriyor | `o1_ipc_20.txt`, dmesg 11194 |
| 16:03:42 | Zoo, `core_number=2`: 21 çağrı tamam, katman döngüleri basıldı | `adim/zoo_c7x2.log` |
| 16:04:41 | V19 `bas16`, `core_number=2`: iki alt graf oluşturuldu, ilk `In TIDL_subgraphRtInvoke` sonrası satır yok | `adim/v19_c7x2.log` |
| 16:08:58 | IPC yankı: C7x_1 ×64 ve C7x_2 ×40 mailbox hatası | dmesg 11625, `o1_ipc_20b.txt` |
| 16:28:43–58 | IPC yankı: yalnız mcu2_0 yanıt veriyor; C7x_1'e gönderim `TX: FAILED`, süreç SIGTERM ile çıktı | `o1_ipc_20c.txt`, dmesg 12810–12825 |
| 16:29:27 | `remoteproc1` stop: `PM mbox_send_message failed: -105`, `can't stop rproc: -105`; durum `running` kaldı | `remoteproc1.log` |
| 16:29:38 | Kurtarma betiğindeki IPC testi; çıktı boş, `timeout` öldürüldü, test süreci (PID 10004) D durumunda kaldı | `remoteproc1.log`, `remoteproc1_ipc.txt`, `kurtarma_ozet.json` |
| 16:29:53, 16:31:07 | `rpmsg_ctrl` tx tamponu zaman aşımı; ikincisi sonraki IPC denemesine (PID 10142) denk geliyor | dmesg 12879, 12953 |

Bu aralıkta dmesg'de mailbox dışı hata, OOM, `hung_task` veya çekirdek `Oops` satırı yoktur. Linux, ağ ve CPU yolu çalışmaya devam etti.

## Nedenler

### Kesine yakın: V19 `bas16` artefaktının ilk çağrısı C7x_2'yi kilitledi

C7x_2, 16:03:42'de zoo modelini sorunsuz çalıştırdı. 59 s sonra V19 `bas16` aynı çekirdekte ilk çağrıda takıldı. Arada C7x_2'yi kullanan başka süreç yok. 16:08:58'de C7x_2 ilk kez mailbox mesajı tüketmiyor. `debug_level=1` zoo için her tamamlanan alt grafta katman tablosu basıyor; V19 için tek bir tablo bile yok.

ORT, alt grafları topolojik sırayla çağırır. `images` girişini yalnız `subgraph_0` alır (`onnxrtMetaData.txt`). Takılma bu nedenle `subgraph_0`'ın ilk çağrısındadır.

### Güçlü çıkarım: C7x_1 de aynı artefaktla 15:28'de kilitlendi

Doğrudan C7x logu yok. 15:28 çalıştırması aynı `bas16` artefaktıyla varsayılan çekirdekteydi, 25 dk ilerlemedi; sonraki zoo oturumu C7x_1'de ilerlemedi; ilk C7x_1 mailbox taşması 16:01'de. Mailbox hatası ancak kuyruk dolunca yazıldığından kilitlenme anı 15:29–16:01 aralığındadır.

### Kurtarma neden başarısız oldu

`k3-dsp-rproc` durdurmadan önce C7x'e PM mailbox mesajı gönderir. Kilitli çekirdek kuyruğu boşaltmadığı için `-105 (ENOBUFS)` döner ve durdurma iptal olur. Aynı nedenle `rpmsg` gönderen süreçler boş tx tamponu bekler ve kesilemez D durumuna geçer. Bunlar kilitlenmenin sonucudur; temiz kurtarma yolu kart yeniden başlatmasıdır.

### `subgraph_0` içindeki olası tetikleyiciler

`subgraph_0` 112 düğümdür: 32 Conv, 32 Sigmoid + 32 Mul (SiLU), 6 Add, 6 Concat, 4 Split (`analiz/model_yapisi.json`). Bunlar TI belgesinde AM67A için kısıtlı değildir.

| Aday | Lehine | Aleyhine | Ayıran test |
|---|---|---|---|
| Araç–firmware eşleşmesi (11_00_06_00 ile T3 firmware 11.0.1) | Zoo 11_00_00_00 ile çalışıyor; T3 firmware TI PSDK 11.00.00.08 ile aynı olduğu gösterilmedi | TI tablosu 11_00_06_00'ı SDK 11.00 varsayılanı sayıyor; iki log da firmware 11_00_00_00 hedefliyor | Aday A G2 |
| `float32` giriş | Zoo `uint8` giriş kullanıyor; V19'un ilk katmanı float girişi C7x'te nicemliyor | TIDL float girişi destekliyor; PC emülasyonunda sorun yok | A, G2'de hiç alt graf bitiremezse öne çıkar |
| 16-bit baş çıkışları | Firmware'de ayrı kod yolu | Yalnız `subgraph_1`'de; takılma `subgraph_0`'da | Aday A'da yok |
| C2PSA dikkat bloğu (MatMul, Softmax, Transpose) | Zoo'da yok; TI MatMul için imzalı/imzasız kısıtları yazıyor | Yalnız `subgraph_1`'de; takılma `subgraph_0`'da | A, `subgraph_0`'ı bitirip `subgraph_1`'de takılırsa aday B |
| İki alt graf, araya giren ARM MaxPool | Zoo tek alt graf | Takılma ilk alt grafın ilk çağrısında; bağlam değişimi henüz yok | — |

PC emülasyonu bu ayrımı yapamaz. `bas16` artefaktı da PC'de sorunsuz çalıştı (`pc-derleme/emulasyon_adim.json`). Emülasyon artefaktın sayısal doğruluğunu gösterir; firmware ile IPC davranışını göstermez.

### Kanıt eksikleri

- `o1_remote_log_20.txt` 191 satırdır ve açılışın ilk ~10 s'sinde (GTC 154878.87) yarım satırla biter. Kilitlenme dönemini kapsamaz. "C7x logunda hata yok" çıkarımı bu dosyadan yapılamaz.
- Kilitli C7x'in program sayacı ve istisna kaydı alınmadı. Yeniden başlatmadan önce `/sys/kernel/debug/remoteproc/remoteproc{0,1}/trace0` salt okunur kopyalanırsa bu boşluk kısmen kapanır.
