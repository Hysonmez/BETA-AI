# sitl/

Birinci aşama gösteriminde otopilot, O1'in Cortex-A53 çekirdeklerinde **ArduPlane SITL** olarak
çalışır: kod gerçek ArduPilot kodudur, yalnızca motorlar ve uçak fiziği benzetilir
(`quadplane-tilttri`, yatırmalı üç rotorlu VTOL). Yapay zekâ aynı anda C7x/MMA hızlandırıcısında
çalışır. Böylece "işlemci uçuş kontrolüne, hızlandırıcı tespite" bölüşümü aynı kart üzerinde ölçülür.

## Dosyalar

- `baslat.sh` — SITL'i başlatır (MAVLink TCP kapıları: yer istasyonu 5760, karar katmanı 5762,
  ölçüm 5763).
- `dongu_olc.py` — ArduPilot ana döngü doluluğunu (`SYS_STATUS.load`) ve A53 çekirdeklerinin
  kullanımını ölçer; yapay zekâ boştayken ve tam yükteyken karşılaştırmak için.
- `hattat.parm` — ek parametreler (`Q_GUIDED_MODE 1`: GUIDED'da VTOL olarak asılı kalma).
- `scripts/hat_gorevi.lua` — açılışta hat boyunca düz bir görev yazar (ek araç gerekmez).
- `quadplane.parm`, `quadplane-tilttri.parm` — ArduPilot'un SITL varsayılanları (ArduPilot deposundan).

## arduplane ikilisini derleme (x86 bilgisayarda, O1 için)

ArduPilot GPLv3 lisanslıdır; ikili dosya bu repoya konmaz, aşağıdaki adımlarla üretilir. Kartın
glibc sürümüyle uyum için derleme Ubuntu 22.04'te yapılır.

```bash
sudo apt install g++-aarch64-linux-gnu
git clone --recursive https://github.com/ArduPilot/ardupilot.git && cd ardupilot
./waf --out=/tmp/o1 configure --board sitl --toolchain aarch64-linux-gnu
./waf --out=/tmp/o1 plane
cp /tmp/o1/sitl/bin/arduplane <repo>/takimlar/hattat/sitl/
cp Tools/autotest/default_params/quadplane.parm Tools/autotest/default_params/quadplane-tilttri.parm <repo>/takimlar/hattat/sitl/
```

## Kartta çalıştırma

```bash
bash sitl/baslat.sh &                     # otopilot (A53)
sudo su; source /opt/t3-edgeai-env
python3 src/canli.py --kaynak <video/akış> --mavlink tcp:127.0.0.1:5762 --gorev-baslat --dongu --kaynak-hizinda   # yapay zekâ (C7x) + karar

# Uçuş kontrolü yük altında etkileniyor mu? (ikinci terminal)
python3 sitl/dongu_olc.py --sure 60 --etiket bos                # canli.py kapalıyken
python3 sitl/dongu_olc.py --sure 60 --etiket yapay_zeka_yuklu   # canli.py çalışırken
```
