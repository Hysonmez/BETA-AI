# mcasp_poke

O1'in 40-pin başlığından I2S mikrofon yakalamayı mümkün kılan küçük çekirdek
modülü. **Jüri değerlendirmesi bu modüle ihtiyaç duymaz** (`degerlendir.sh`
dosya tabanlıdır); yalnızca canlı demo düzeneğinde gerekir.

## Neden gerekli

`simple-audio-card`, CPU DAI'e saat seçimini **`MCASP_CLK_HCLK_AHCLK`** (`clk_id = 0`)
ile bildirir. `davinci-mcasp` bu durumda `AHCLKXCTL.AHCLKXE` bitini siler ve BCLK
bölücüsünü **AHCLKX pini**nden gelecek harici MCLK'e bağlar. O1'de AHCLKX 40-pin
başlığa çıkarılmamıştır; bölücüye saat girmediği için BCLK üretilmez, RX FIFO boş
kalır ve ALSA yaklaşık 500 ms sonra `timeout (DMA or IRQ trouble?)` deyip `-EIO`
döndürür.

Modül `AHCLKXCTL` ve `AHCLKRCTL` register'larında `AHCLKXE`/`AHCLKRE` bitlerini
set ederek dahili fonksiyonel saati (**AUXCLK**) seçer. Sürücü bu kart için
`set_sysclk` çağırmadığından bitler bir kez yazıldığında kalıcı olur; sürücünün
runtime PM bağlam kaydı da bu değerleri korur.

## Derleme

Kart üzerinde, çekirdek kaynağı hazırlandıktan sonra:

```bash
# 1. Kaynak ve yapılandırma (kart üzerinde, yaklaşık 1.1 GB)
git clone --depth 1 -b v6.12-ti-arm64-r12 https://github.com/t3gemstone/linux.git ~/ktree
zcat /proc/config.gz > ~/ktree/.config

# 2. Dış modül için sembol tablosu (modpost için; hedef çekirdekten üretilir)
sudo awk '!seen[$3]++ && $3 != "_text" {print "0x00000000\t"$3"\tvmlinux\tEXPORT_SYMBOL\t"}' \
  /proc/kallsyms > ~/ktree/Module.symvers

# 3. Hazırlık ve derleme
cd ~/ktree && make ARCH=arm64 LOCALVERSION=-ti modules_prepare -j4
make ARCH=arm64 LOCALVERSION=-ti M=~/poke modules -j4
```

## Kurulum

Modül, çalışan çekirdekten farklı bir ağaçtan derlendiği için vermagic uyuşmaz;
`--force-vermagic` gerekir. Otomatik yükleme için systemd servisi kullanılır:

```bash
sudo cp ~/poke/mcasp_poke.ko /lib/modules/$(uname -r)/extra/
sudo depmod -a

sudo tee /etc/systemd/system/yarasa-poke.service >/dev/null <<'UNIT'
[Unit]
Description=Yarasa mikrofon dizisi icin McASP AUXCLK'i etkinlestir
After=sound.target
[Service]
Type=oneshot
ExecStart=/sbin/modprobe --force-vermagic mcasp_poke
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now yarasa-poke
```

Modül yüklendikten 3 saniye sonra register'lara yazar; `dmesg`'de şu satır görünür:

```
yarasa_poke: AHCLKXCTL 00180000->00188000 AHCLKRCTL 00180000->00188000 PDIR 00000000->08000000
```

Elle tetikleme: `echo 1 > /sys/kernel/debug/yarasa/poke`
