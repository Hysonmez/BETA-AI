# sitl/

Birinci aşama gösteriminde otopilot, O1'in Cortex-A53 çekirdeklerinde **ArduPlane SITL** olarak
çalışır: kod gerçek ArduPilot kodudur, yalnızca motorlar ve uçak fiziği benzetilir
(`quadplane-tilttri`, yatırmalı üç rotorlu VTOL). Yapay zekâ aynı anda C7x/MMA hızlandırıcısında
çalışır. Böylece "işlemci uçuş kontrolüne, hızlandırıcı tespite" bölüşümü aynı kart üzerinde ölçülür.

## Dosyalar

- `baslat.sh` — SITL'i başlatır (MAVLink TCP kapıları: yer istasyonu 5760, karar katmanı 5762,
  ölçüm ve iz kaydı 5763).
- `hat.txt` — benzetim hattı: direklerin eve göre konumu (kuzey/doğu metre). 8 direk, 685 m,
  ortada kıvrım. Hat takibi ve Lua görevi bu dosyayı okur.
- `scripts/hat_gorevi.lua` — açılışta `hat.txt`'deki direklerden bir görev yazar (VTOL kalkış →
  direkler → iniş). Hat takibinde AUTO yalnız kalkışı yapar; görev haritada hattın kendisi olarak görünür.
- `hattat.parm` — ek parametreler (`Q_GUIDED_MODE 1`: GUIDED'da VTOL olarak uçma ve asılı kalma;
  `Q_WP_SPEED 300`: hat takibinde en çok ~6 m/s).
- `dongu_olc.py` — otopilotun gerçek zamana yetişip yetişmediğini ve A53 çekirdeklerinin kullanımını
  ölçer; yapay zekâ boştayken ve tam yükteyken karşılaştırmak için.
- `iz_kaydet.py`, `iz_ciz.py` — aracın izini CSV'ye yazar ve hatla birlikte çizer (`docs/hat_takibi_iz.png`).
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

Kartın oturum yönetimi ssh bağlantısı kapanınca kullanıcı süreçlerini sonlandırır; SITL'in açık
kaldığı terminal deneme boyunca açık tutulmalıdır.

```bash
bash sitl/baslat.sh &                     # otopilot (A53)
sudo su; source /opt/t3-edgeai-env

# Hat takibi: yapay zekâ aracı hat boyunca götürür, her direkte inceler
python3 src/canli.py --kaynak <video/akış> --mavlink tcp:127.0.0.1:5762 --gorev-baslat --hat-takip sitl/hat.txt --dongu --kaynak-hizinda

# ya da yalnız inceleme kararı: AUTO görevinde izolatör görülünce durup incele
python3 src/canli.py --kaynak <video/akış> --mavlink tcp:127.0.0.1:5762 --gorev-baslat --dongu --kaynak-hizinda

# İz kaydı ve çizimi (ikinci terminal)
python3 sitl/iz_kaydet.py --sure 360 --cikti iz.csv
python3 sitl/iz_ciz.py --iz iz.csv --cikti hat_takibi_iz.png

# Uçuş kontrolü yük altında etkileniyor mu? (ikinci terminal)
python3 sitl/dongu_olc.py --sure 60 --etiket bos                # canli.py kapalıyken
python3 sitl/dongu_olc.py --sure 60 --etiket yapay_zeka_yuklu   # canli.py çalışırken
```
