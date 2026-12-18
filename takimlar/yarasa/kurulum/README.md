# kurulum/

Ses dizisi donanımının kart üzerinde çalışır hâle getirilmesi. **Bu klasör jüri
değerlendirmesinde çalışmaz**; `degerlendir.sh` dosya tabanlıdır ve mikrofon
gerektirmez. Buradaki adımlar yalnızca kendi kartımızda canlı demo için gereklidir.

## Neden overlay gerekiyor

Stok cihaz ağacında ses kartı yalnızca HDMI için tanımlı (`mcasp1` + `sii9022`).
`mcasp0` kapalı ve pinleri UART1'e mux'lu; `/boot/overlays` içinde PCM/I2S overlay'i
yok. Bu yüzden 40-pin başlıktaki PCM pinleri fiziksel olarak var olsa da ALSA'da
yakalama cihazı oluşmuyor.

`k3-am67a-t3-gem-o1-yarasa-inmp441.dtso` şunları yapar:

1. HAT 12/35/38/40 pinlerini `MCASP0` bit saat, frame sync ve iki veri hattına
   mux'lar;
2. `mcasp0` düğümünü I2S modunda etkinleştirir (bugün tek RX serializer, `AXR0`;
   dört mikrofonlu dizi için ikinci serializer `serial-dir = <2 2 0 0>` ile açılır);
3. `linux,spdif-dir` (yalnızca yakalama yapan dummy codec) ile
   `simple-audio-card` oluşturur. Mikrofonlar I2S slave olduğu için saatleri SoC
   üretir; bus üzerinde gerçek bir codec yoktur.

## Bağlantı

| INMP441 | Karta | Not |
|---|---|---|
| VDD | HAT 1 veya 17 (3V3) | tüm modüller ortak |
| GND | HAT 6, 9, 14, 20, 25, 30, 34, 39 | tüm modüller ortak |
| SCK (BCLK) | HAT 12 | ortak bit saati |
| WS (LRCLK) | HAT 35 | ortak frame sync |
| SD | HAT 38 (mic 1, 2) veya HAT 40 (mic 3, 4) | L/R pini slotu seçer |
| L/R | GND = sol, 3V3 = sağ | aynı hattaki iki modül zıt olmalı |

Dört mikrofon iki veri hattını paylaşır: HAT 38'de mic 1 (L) + mic 2 (R),
HAT 40'ta mic 3 (L) + mic 4 (R). Saatler ortak olduğu için dört kanal
**örnek-senkron** olur; yön bulma bunun üzerine kuruludur.

### Dört mikrofon varyantı

`k3-am67a-t3-gem-o1-yarasa-inmp441-dort.dtso`, çalışan tek mikrofonlu dosyanın
ikinci RX serializer'ı (`serial-dir = <2 2 0 0>`) açan kopyasıdır. 12 Aralık'ta
kartta denendi: `arecord --dump-hw-params` `CHANNELS [1 4]` gösteriyor ve 1 s'lik
dört kanal kayıt 256 KB üretiyor (kanal 0'da tek mikrofon, diğerleri boş).
Fiziksel dört modül gelince tık testiyle senkron ve kanal sağlığı
`dort-kanal-test.py` ile doğrulanacak. Tek mikrofonlu referans yapılandırma
`k3-am67a-t3-gem-o1-yarasa-inmp441.dtso` dosyasıdır. Teslim edilen canlı demo
tek INMP441 ile 2 kanal yakalama kullanır; dört kanal varyantı yol haritasıdır.

### Dört kanal testi

Mikrofonlar bağlandıktan sonra aynı anda masaya bir tık yapıp kaydı
`dort-kanal-test.py` ile inceleyin:

```bash
arecord -D hw:0,0 -c 4 -r 16000 -f S24_LE -d 3 /tmp/tik.wav
python3 kurulum/dort-kanal-test.py --dosya /tmp/tik.wav
```

Araç her kanalın tepe/RMS değerini, tık başlangıcını ve kanallar arası sapmayı
örnek cinsinden yazar. 180 mm kare dizide beklenen en büyük sapma 11.9 örnek
(0.742 ms); bundan büyük sapma ya da ölü kanal varsa bağlantıyı kontrol edin.

## Kurulum

Kart internete bağlıyken, bu klasörde:

```bash
# 1. modül ve araç paketleri (sürüm adını `uname -r` verir)
sudo apt update
sudo apt install -y alsa-utils device-tree-compiler \
  kernel-module-snd-soc-core-$(uname -r) \
  kernel-module-snd-soc-simple-card-$(uname -r) \
  kernel-module-snd-soc-simple-card-utils-$(uname -r) \
  kernel-module-snd-soc-davinci-mcasp-$(uname -r) \
  kernel-module-snd-soc-spdif-rx-$(uname -r)

# 2. overlay'i derle ve yerleştir (dtbo repoda hazır değilse)
cpp -nostdinc -I /usr/src/linux-headers-$(uname -r)/include -undef -x assembler-with-cpp \
  k3-am67a-t3-gem-o1-yarasa-inmp441.dtso -o /tmp/yarasa.dts
dtc -I dts -O dtb -o k3-am67a-t3-gem-o1-yarasa-inmp441.dtbo /tmp/yarasa.dts

# 3. doğrula, etkinleştir, yeniden başlat
sudo bash kur-dtbo.sh --etkinlestir
sudo reboot
```

## Doğrulama

```bash
arecord -l                       # "yarasa-inmp441" kartı görünmeli

# Tek mikrofonlu overlay:
arecord -D hw:0,0 -c 2 -r 16000 -f S24_LE -d 3 /tmp/test.wav

# Dört mikrofon varyantı (yol haritası; dört modül bağlanınca):
arecord -D hw:0,0 -c 4 -r 16000 -f S24_LE -d 3 /tmp/test4.wav
```

Dört kanal varyantında `--dump-hw-params` `CHANNELS: [1 4]` verir; `-c 2`
geçersizdir. Tek mikrofonlu overlay'de `[1 2]` görülür.

**Format `S24_LE`, slot genişliği 32 bit olmalı.** Kart `S16_LE`, `S24_LE`, `S32_LE`
sunuyor (`arecord --dump-hw-params`). 32-bit slot, frame'i **64 BCLK** yapar; INMP441
tam olarak bunu bekler. 24-bit slottan (48 BCLK) vazgeçilmesinin nedeni ölçüldü:
mikrofon her dört frame'de bir aynı örneği tutuyor, kayıt %25 tekrar içeriyor ve
konuşma metalik/robotik duyuluyordu (12 Aralık 2026).

`S16_LE` seçilirse sürücü `RXROT = (32−16)/4` uygulayıp örneği bozar; `S24_3LE` kartta
yok, ayrıca DMA 4 baytlık kelime taşıdığı için bayt adımı uyuşmaz.

**Örnekleme oranı notu:** 32-bit slota 16 kHz için BCLK 1.024 MHz gerekir, kartın
19.2 MHz işlevsel saati bunu tam bölmez (18.75). `auxclk-fs-ratio = <1024>` sürücünün
oran doğrulamasını geçirir, gerçek bölen 19 olur: **gerçek oran 15.789 kHz**, yani
nominal 16 kHz'den %1.3 yavaş. Konuşma için duyulmaz; birebir 16 kHz gerekirse
yazılımda yeniden örnekleyin.

Ölçüm (12 Aralık 2026): 1 kHz ton, `S24_LE`, 16 kHz → tepe **1013 Hz** (%1.3 oran
farkıyla tutarlı), tekrar oranı **%0.04**, seviye −34.5 dBFS (masaüstü hoparlörü %80).

Kaydın ilk ~0.42 s'si açılış transient'i gösterir (mikrofonun DC/high-pass devresi
BCLK başlarken oturuyor); uygulama ilk 0.5–1 s'yi atmalı. Boş kanallar (tek mikrofon
varken sağ slot) pad'de pull-down olmadığı için `0` / `0x800000` okur.

Dört kanalın gerçekten senkron olduğunu görmek için masaya aynı anda bir tık
sesi yapın: dört kanalda da darbe aynı örnekte başlamalı (birkaç örnek gecikme
mikrofon konumundan gelir, kanallar arası sapma sabit ve ölçülebilir olmalı).

Konuşma kaydı kısık gelir: INMP441 −26 dBFS @ 94 dB SPL hassasiyetinde, 30 cm'den
konuşmada RMS −46 dBFS ölçüldü. Canlı hatta +20…26 dB yazılım kazancı uygulayın.

## Geri alma

```bash
sudo cp /boot/uEnv.txt.yarasa-yedek /boot/uEnv.txt    # overlay satırını geri alır
sudo rm /boot/overlays/k3-am67a-t3-gem-o1-yarasa-inmp441.dtbo
sudo reboot
```

Overlay açılışta uygulanamazsa sistem yine açılır; U-Boot konsolundan
`overlays=` satırı düzenlenerek geri alınabilir.

## Saat yolu: neden ayrı bir modül gerekiyor

`simple-audio-card` CPU DAI'e saati `MCASP_CLK_HCLK_AHCLK` (harici AHCLKX pini)
olarak bildiriyor; `davinci-mcasp` bu durumda `AHCLKXE` bitini silip BCLK
bölücüsünü boşta kalan AHCLKX pinine bağlıyor. O1'de AHCLKX 40-pin başlıkta yok,
bu yüzden BCLK hiç üretilmiyor ve `arecord` 500 ms sonra `-EIO` veriyor
(`pcm_read ... timeout (DMA or IRQ trouble?)`).

Çözüm: `AHCLKXE`/`AHCLKRE` bitlerini set edip dahili AUXCLK yolunu seçmek.
Bunu `mcasp_poke` modülü yapıyor; ayrıntı ve kurulum: [mcasp_poke/README.md](mcasp_poke/README.md).

Modül olmadan yakalama **çalışmaz**; modülle 1, 2 ve 4 kanal 16 kHz'de çalışır
(ölçüm: 1 kanal 1 s = 32.044 bayt, 4 kanal 1 s = 128.044 bayt).

## Ayrıntılı hikâye ve ölçümler

Bu hattın kurulurken hangi on ayrı hatanın çıktığı, her birinin nasıl bulunduğu ve
ölçüm sonuçları: [../docs/mikrofon-bring-up.md](../docs/mikrofon-bring-up.md).
