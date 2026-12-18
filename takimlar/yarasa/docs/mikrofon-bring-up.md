# INMP441 mikrofon bring-up'ı — sorun, çözüm ve ölçümler

Bu belge, T3 Gemstone O1'in 40-pin başlığına bağlı INMP441 I2S mikrofonundan
kart üzerinde temiz ses yakalamak için yapılan donanım/yazılım çalışmasını özetler.
Jüri değerlendirmesi dosya tabanlıdır (`degerlendir.sh`, `test-seti/`); buradaki hat
yalnızca **canlı demo** ve dört mikrofonlu dizi için gereklidir.

> Ölçüm işaretleri: **[ölçüm]** kart üzerinde alınan, tekrarlanabilir değer;
> **[çıkarım]** kaynak koddan/dokümandan çıkarılan, doğrudan ölçülmemiş sonuç.

## 1. Özet

Stok imajda ses altyapısı yoktu: `arecord` yok, `/proc/asound` yok, `snd-soc-*`
modülleri yok. Sıfırdan; device tree overlay'i, pin yönlendirme, saat yolu, küçük bir
çekirdek modülü ve ALSA/DMA yapılandırması kuruldu. Yol boyunca **on ayrı hata**
bulundu ve giderildi. Sonuçta:

| Ölçüm | Sonuç |
|---|---|
| 1 kHz test tonu | **1000.00 Hz** tepe (24-bit slot düzeninde), enerjinin %81'i temel bin'de |
| Tekrarlanan kare oranı | **%25.0 → %0.04** |
| Periyot sınırı tıkı (sessizlik testi) | **107 → 1** (10 s'de) |
| 30 s doğrulama kaydı | sessizlik −61 dBFS, sabit ses −30.4 dBFS, konuşma −40…−48 dBFS |
| Gerçek örnekleme oranı | **15.789 kHz** (nominal 16 kHz'e göre %1.3 yavaş) |

## 2. Çalışan yapılandırma

```
INMP441 (3V3, L/R = GND)
   SCK → HAT 12 → MCASP0_ACLKX      bit saati
   WS  → HAT 35 → MCASP0_AFSX       frame sync
   SD  → HAT 38 → MCASP0_AXR0       24 bit veri, MSB önce
   ▼
McASP0: 2 slot × 32 bit = 64 BCLK/frame, AFIFO kapalı (rx-num-evt = 0)
   ▼
UDMA → ALSA ring buffer → arecord -f S24_LE
   ▲
   └── saat: 19.2 MHz AUXCLK / 19 = 1.0105 MHz BCLK (≈15.789 kHz)
```

| Öğe | Değer | Gerekçe |
|---|---|---|
| Slot genişliği | 32 bit | INMP441 64 BCLK/frame bekler; 24-bit slottan 48 BCLK çıkar |
| Yakalama formatı | `S24_LE` | 4 baytlık kap; `S16_LE` döndürme ile bozulur, `S24_3LE` kartta yok |
| AFIFO | kapalı | açıkken DMA periyot sınırında 1–3 kelime kaydırıyor |
| Saat | AUXCLK / 19 | 1.024 MHz, 19.2 MHz'den tam bölünmüyor |
| Başlangıç | ilk 0.5–1 s atılır | açılış transient'i |
| Kazanç | +20…26 dB yazılım | INMP441'in kendi kazancı yok |

## 3. Karşılaşılan hatalar ve çözümleri

| # | Katman | Belirti | Kök neden | Çözüm |
|---|---|---|---|---|
| 1 | İmaj | ses aygıtı yok | `snd-soc-*` modülleri kurulu değil | çalışan çekirdeğin modül paketleri |
| 2 | Device tree | ses kartı oluşmuyor | `/ { }` overlay'de fragment üretmiyor | `&{/} { … }` |
| 3 | Açılış | overlay uygulanmıyor | U-Boot 5. overlay'i sessizce atlıyor | overlay'i `fdtoverlay` ile dtb'ye gömdük |
| 4 | Device tree | yanlış serializer sayısı | sürücü `serial-dir` uzunluğunu sayı sanıyor | 16 → 4 eleman |
| 5 | Saat | her kayıt `-EIO` | AHCLKX pini başlıkta yok; sürücü `AHCLKXE`'yi siliyor | `mcasp_poke` modülü AUXCLK yolunu seçiyor |
| 6 | ALSA formatı | S16'da 0 / −1 "ray" | `RXROT = (24−16)/4 = 2` örneği döndürüyor | `S24_LE` (döndürme 0) |
| 7 | DMA/format | dosya 4/3 hızında | `S24_3LE` bayt adımı 4 baytlık DMA ile uyuşmuyor | `S24_LE` |
| 8 | I2S frame | %25 tekrar, metalik ses | 48 BCLK/frame; INMP441 64 bekliyor | 32-bit slot |
| 9 | Saat | "no configurations available" | 1.024 MHz, 19.2 MHz'den tam bölünmüyor (>1000 ppm) | `auxclk-fs-ratio = <1024>` |
| 10 | DMA/FIFO | "tık tık tık" (8/s) | AFIFO açıkken periyot sınırında kelime kayması | `rx-num-evt = 0` |

## 4. Ölçümler

### 4.1 Ton testi

Masaüstü hoparlöründen 1 kHz ton çalınırken alınan kayıt:

- 24-bit slot düzeninde: tepe **1000.00 Hz**, temel bin toplam enerjinin **%81**'i,
  seviye **−34.5 dBFS**. **[ölçüm]**
- 32-bit slot düzeninde: tepe **1013 Hz**; bu, 15.789 kHz gerçek orana birebir uyar
  (1000 × 16000/15789 ≈ 1013.4). **[ölçüm]**

### 4.2 Tekrar oranı

64 BCLK'a geçmeden önce kayıttaki karelerin **%25.0**'i bir öncekinin birebir
tekrarıydı (her 4 karede 1). 32-bit slota geçince oran **%0.04**'e düştü. **[ölçüm]**

### 4.3 Periyot sınırı tıkı

AFIFO açıkken (`rx-num-evt = 4`) her ALSA periyodu sınırında 1–3 örnek sıçrıyordu;
sıçramalar tam **1998, 3998, 7999…** örneklerinde (periyot 2000) ve periyot 512
verilince her 512 örnekte görülüyordu. AFIFO kapatılınca sessizlik testinde sınır
sıçraması **107 → 1** oldu. **[ölçüm]**

### 4.4 Nihai 30 saniyelik doğrulama

10 s sessizlik + 5 s sabit "aaaa" + 10 s konuşma:

| Bölüm | Seviye | Durum |
|---|---|---|
| Sessizlik | −61 dBFS | temiz taban |
| Sabit "aaa" | medyan −30.4 dBFS | 1 ms zarfında >10 dB düşüş %3.6 (normal vibrato) |
| Konuşma | −40…−48 dBFS | sürekli, kopukluk yok |

- Periyot sınırına denk gelen tık: **0**.
- 4 kHz tarak yok: sabit seste 1 kHz −51 dB, 3 kHz −61 dB, 5 kHz −79 dB. **[ölçüm]**

## 5. Kurulum (kendi kartımızda)

Dosyalar `kurulum/` altındadır; ayrıntılı adımlar `kurulum/README.md` içindedir.

```bash
# 1. snd-soc modülleri (çalışan çekirdeğin sürümüyle)
sudo apt install -y alsa-utils device-tree-compiler \
  kernel-module-snd-soc-core-$(uname -r) \
  kernel-module-snd-soc-simple-card-$(uname -r) \
  kernel-module-snd-soc-simple-card-utils-$(uname -r) \
  kernel-module-snd-soc-davinci-mcasp-$(uname -r) \
  kernel-module-snd-soc-spdif-rx-$(uname -r)

# 2. overlay (kurulum/README.md'deki derleme adımları) + reboot
sudo bash kurulum/kur-dtbo.sh --etkinlestir
sudo reboot

# 3. AUXCLK modülü (mcasp_poke/README.md) — açılışta systemd ile yüklenir

# 4. kayıt
arecord -D hw:0,0 -c 2 -r 16000 -f S24_LE -d 10 kayit.wav
```

Örnekler 4 baytlık kelimenin alt 24 bitinde ve işaret genişletmesi olmadan durur;
okurken `x & 0xffffff` sonrası bit 23'ten işaret genişletilir (bkz. `src/okuyucu.py`).

## 6. Sınırlamalar (dürüst notlar)

- **Örnekleme oranı %1.3 yavaş** (15.789 kHz). Nedeni: 32-bit slottan 16 kHz için
  gereken 1.024 MHz, 19.2 MHz işlevsel saatten tam bölünmüyor. Konuşmada 0.2 yarım
  ton; duyulmaz. Birebir 16 kHz gerekirse yazılımda yeniden örnekleme yapılır.
- **Seviye düşük**: INMP441'in kazancı yoktur (−26 dBFS @ 94 dB SPL). Canlı hatta
  +20…26 dB yazılım kazancı uygulanır; donanımda kazanç ayarı yok.
- **Açılış transient'i**: her kaydın ilk ~0.42 s'si taşma gösterir; uygulama ilk
  0.5–1 s'yi atar.
- **Boş sağ slot**: tek mikrofon varken sağ slot boştadır ve pad'de pull-down
  olmadığı için `0` / `0x800000` okunabilir. Dizide her slot sürüleceği için sorun
  değildir.
- `rx-num-evt = 16` ve `32` bu SoC'ta ilk periyottan sonra kaydı `-EIO` ile düşürür;
  bu yüzden AFIFO kapatılmıştır.

## 7. Dosya haritası

| Dosya | İşlev |
|---|---|
| `kurulum/k3-am67a-t3-gem-o1-yarasa-inmp441.dtso` | Pin mux + I2S ses kartı overlay'i |
| `kurulum/kur-dtbo.sh` | Overlay kurulum/doğrulama betiği |
| `kurulum/mcasp_poke/mcasp_poke.c` | AUXCLK yolunu açan çekirdek modülü (register dump/reg yazma debugfs) |
| `kurulum/mcasp_poke/README.md` | Modülün derlenmesi ve systemd servisi |
| `src/okuyucu.py` | WAV ve ham `S24_LE` akış okuyucu |
| `src/ozellik.py` | numpy ile log-mel öznitelik çıkarımı |

## 8. Kısa sözlük

| Terim | Açıklama |
|---|---|
| I2S | Çipler arası ses protokolü: BCLK (bit saati), WS (kanal), SD (veri). |
| Frame / slot | Bir WS periyodu; içinde sol/sağ iki slot bulunur. |
| BCLK | Bit saati; her darbede bir bit okunur. |
| McASP | TI SoC'lerinin I2S/TDM ses birimi. |
| AFIFO | McASP'ın ses FIFO'su; DMA ile serializer arasında tampon. |
| DMA | CPU'ya yük bindirmeden veriyi RAM'e taşıyan donanım. |
| ALSA | Linux'un ses katmanı; format/kanal/oran pazarlığını yapar. |
| Device tree | Donanım haritası; çekirdeğe kartı anlatır. |
| Overlay | Device tree'ye önyükleme sırasında eklenen yama. |
| dBFS | Full scale'e göre desibel; 0 dBFS tavan, −60 dBFS çok sessiz. |
| RMS / tepe | Sinyalin ortalama gücü / en uç değeri. |
| FFT | Sinyalin frekans içeriğini veren dönüşüm. |
| ppm | Milyonda bir; saat hatası birimi. |

## 9. Dört kanal varyantı (12 Aralık, akşam)

`serial-dir = <2 2 0 0>` olan `...-inmp441-dort.dtso` derlenip mevcut özel dtb'ye
`fdtoverlay` ile eklendi ve kart yeniden başlatıldı. Ölçüm:

- `arecord --dump-hw-params` → `CHANNELS: [1 4]`
- `arecord -c 4 -r 16000 -f S24_LE -d 1` → 256.044 bayt
- Kanal 0'da tek mikrofon var; kanal 1/3 dijital sessizlik, kanal 2 sıfır.

Fiziksel dört modül ve tık ile senkron testi, modüller gelince
`kurulum/dort-kanal-test.py` ile yapılacak. **[ölçüm]**
