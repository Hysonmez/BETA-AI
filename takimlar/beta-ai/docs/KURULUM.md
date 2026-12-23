# OxiGuard kurulum ve çalıştırma rehberi

Bu sayfa OxiGuard'ı sıfırdan kurmak için gereken tüm adımları içerir: kart (T3-GEM-O1), yer istasyonu PC'si (arayüz ve simülatör) ve isteğe bağlı olarak modelin yeniden eğitilmesi.

## 1. Kartın hazırlanması (T3-GEM-O1)

1. **İmajı yazın.** T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) imajını Gem-Imager ile eMMC'ye yazın ([belge](https://docs.t3gemstone.org/tr/imager/emmc)). Kartı açın, seri port ya da SSH ile bağlanın ve internete bağlayın.
2. **Edge AI paketini ve git'i kurun.**
   ```bash
   sudo apt update
   sudo apt install t3-gem-o1-edgeai git
   ```
3. **Edge AI overlay'ini etkinleştirin.** `/boot/uEnv.txt` içindeki `overlays=` satırının sonuna bir boşluk bırakıp `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` ekleyin, kartı yeniden başlatın.
   ```bash
   sudo nano /boot/uEnv.txt
   sudo reboot
   ```
4. **Doğrulayın.**
   ```bash
   sudo su
   source /opt/t3-edgeai-env
   python3 -c "import onnxruntime as ort, numpy; print(ort.get_available_providers())"
   ```
   Çıktıda `TIDLExecutionProvider` görünmelidir.
5. **Repoyu alın.**
   ```bash
   git clone https://github.com/Hysonmez/BETA-AI.git
   cd BETA-AI
   ```

> Edge AI paketi kurulamıyorsa (ör. internetsiz kart), PC'de `pip download --platform manylinux2014_aarch64 --python-version 3.10 --only-binary=:all: numpy==1.26.4 onnxruntime==1.20.1` ile indirilen tekerlekler karta kopyalanıp bir klasöre açılabilir ve `PYTHONPATH` ile kullanılabilir. Bu durumda çıkarım CPU'da yapılır.

## 2. Değerlendirme (test seti)

Repo kök dizininde:

```bash
python3 olcum/kontrol.py --takim beta-ai          # klasör şablona uygun mu
sudo python3 olcum/calistir.py --takim beta-ai    # test-seti/ ile çalıştırır, sonuc.json yazar
```

Doğrudan çalıştırmak için:

```bash
cd takimlar/beta-ai
python3 src/degerlendir.py --test-seti test-seti --sonuc sonuc.json
```

`sonuc.json`: makro F1 (ana metrik), FPS, ortalama ve p95 gecikme, ikili spoof kesinlik/duyarlılık/F1, yanlış alarm oranı, sınıf başına F1 ve kullanılan sağlayıcı (TIDL ya da CPU).

## 3. Canlı çalışma: kartın kendi IMU'su, oxipilot ve OxiDeck

Bu bölümde her şey kartta çalışır; PC yalnızca ekrandır.

```
ICM-20948 → R5F: oxipilot (embassy-k3) → RPMsg → k3-bridge (UDP 14550)
          → A53: kart_servisi.py (UDP 14555) → OxiDeck (PC, UDP 14550) + panel (http :8090)
```

### 3.1 oxipilot'u R5F'te çalıştırmak

oxipilot ve embassy-k3 ayrı repolardadır; OxiGuard onları değiştirmez, yalnızca MAVLink akışını okur.

1. [oxipilot](https://github.com/abcmakine/oxipilot) deposundaki [T3-GEM-O1 tezgâh belgesine](https://github.com/abcmakine/oxipilot/blob/main/docs/bench/gemstone-o1.md) göre `embassy-k3-main-r5f0.elf` firmware'ini derleyin.
2. Firmware'i karta kopyalayın ve MAIN R5F'te başlatın. Bunun için [embassy-k3](https://github.com/abcmakine/embassy-k3) deposundaki `tools/r5f-run` betiği kullanılır.
3. oxipilot'un [`k3-bridge`](https://github.com/abcmakine/oxipilot/blob/main/docs/book/src/guides/k3-bridge.md) aracını kartta çalıştırın. Bu araç RPMsg'deki MAVLink akışını kartta UDP 14550'ye açar.
4. Doğrulama: `k3-bridge` çalışırken R5F'ten saniyede ~26 `ATTITUDE` mesajı gelmelidir. Bunu `kart_servisi.py` panelinin üst şeridinde görürsünüz.

### 3.2 OxiGuard kart servisi

```bash
sudo su
source /opt/t3-edgeai-env
cd BETA-AI/takimlar/beta-ai
python3 src/kart_servisi.py --oxideck <PC-ip>:14550 --politika karantina
```

| Seçenek | Anlamı |
|---|---|
| `--oxideck HOST:PORT` | R5F'in MAVLink akışının ve OxiGuard mesajlarının gönderileceği yer istasyonu. Verilmezse yalnızca panel çalışır. |
| `--politika` | Saldırı altında ne yapılacağı. Panelden de değiştirilebilir. Seçenekler: `uyar`, `karantina` (varsayılan), `althold`, `inis`. |
| `--http 8090` | panel portu |
| `--ucus DOSYA.npy` | Sim uçuşu modu: masadaki IMU yerine oxipilot SITL uçuş kaydını (ör. `demo/ucus_sitl_5000.npy`) 10 Hz ile oynatır. OxiDeck'te uçan araç görünür, yanıt komutları bu sim araca uygulanır (AltHold'a geçer ya da iner). Çıkarım yine kartta yapılır; R5F gerekmez. |
| `--kayit DOSYA --sure S` | Çıkarım yapmadan S saniyelik sensör kaydı alır (eğitim verisi için). |

Servisin konsol çıktısı, çıkarımın kartta yapıldığını gösterir. Her satırda sağlayıcı ve ölçülen süre yazar:

```
t=  41.0s saldiri=suruklenme P(spoof)=0.99 alarm=EVET suruklenme  cikarim=2.6 ms [CPUExecutionProvider]
EYLEM: GNSS karantinaya alındı: sahte konum otopilota/yer istasyonuna geçirilmiyor
```

### 3.3 Panel ve OxiDeck (PC)

- **Panel:** tarayıcıda `http://<kart-ip>:8090` adresini açın. Sayfayı kartın kendisi sunar. Panelde şunlar var:
  - saldırı düğmeleri: yavaş sürükleme, 3B sürükleme, konum sıçraması, 3B sıçrama, durdur,
  - sınıf olasılıkları ve P(spoof) zaman çizelgesi,
  - GNSS alıcısının izi ile OxiGuard'ın geçirdiği konum,
  - yanıt politikası seçimi, oxipilot'un modu ve yanıtları.
- **OxiDeck:** [OxiDeck](https://github.com/abcmakine/oxideck)'i açın; UDP 14550'yi dinler. Önce kart servisini başlatın.
  - Araç (oxipilot, sistem 1) bağlanır.
  - OxiGuard'ın GNSS konumu haritada görünür.
  - Alarm, kritik uyarı olarak düşer: `OxiGuard: GNSS SPOOFING (suruklenme)`.
- PC'de Windows güvenlik duvarının UDP 14550'ye izin verdiğinden emin olun.

### 3.4 Simülasyon uçuşuyla demo (isteğe bağlı)

Kart masada durduğu için hareket hâlindeki bir aracı görmek isterseniz oxipilot simülasyon uçuşu kullanılabilir. Uçuş 10 Hz ile karta akıtılır; çıkarım yine kartta yapılır.

```bash
# kartta
python3 src/canli.py --port 15000
# PC'de
pip install numpy
python demo/arayuz.py --ucus <ucus.npy> --kart <kart-ip> --senaryo     # http://127.0.0.1:8080
```

`--senaryo` verilirse saldırılar zaman çizelgesine göre otomatik başlar: 14. s'de yavaş sürükleme, 40. s'de konum sıçraması, 60. s'de meaconing. `ucus.npy` dosyası 4. adımda üretilir.

## 4. Simülasyon uçuşları üretmek (oxipilot)

```bash
git clone https://github.com/abcmakine/oxipilot.git
cd oxipilot
cargo build --release -p sim-runner -p logdec
cd ../BETA-AI/takimlar/beta-ai/training
pip install numpy
python senaryo_uret.py --cikti senaryolar --adet 300 --tohum 1000      # eğitim uçuşları
python senaryo_uret.py --cikti senaryolar_test --adet 40 --tohum 5000  # test uçuşları (ayrı tohum)
python ucuslari_topla.py --oxipilot ../../../../oxipilot --senaryolar senaryolar --cikti ucuslar
python ucuslari_topla.py --oxipilot ../../../../oxipilot --senaryolar senaryolar_test --cikti ucuslar_test
```

Her senaryo `sim-runner --scenario` ile uçurulur, giriş-tam log `logdec` ile CSV'ye açılır ve 10 Hz ham sensör tablosuna (`ucuslar/*.npy`) çevrilir.

## 5. Modeli yeniden eğitmek

```bash
pip install torch onnx numpy
# isteğe bağlı: kartın kendi sensör kaydı (eğitim için 900 s, test için ayrı 300 s)
#   kartta: python3 src/kart_servisi.py --kayit kart_egitim/kart_1.npy --sure 900
python egit.py --ucuslar ucuslar --kart kart_egitim --cikti ../model/oxiguard.onnx --adet 80000 --tur 30
python test_seti_yaz.py --ucuslar ucuslar_test --kart kart_test --cikti ../test-seti --adet 400
python akis_degerlendir.py --model ../model/oxiguard.onnx --ucuslar ucuslar_test --kart kart_test
```

## 6. Sorun giderme

| Belirti | Çözüm |
|---|---|
| Panelde ATTITUDE 0 Hz | oxipilot R5F'te çalışmıyor ya da `k3-bridge` kapalı (3.1). |
| OxiDeck'te araç görünmüyor | Kart servisini OxiDeck'ten önce başlatın; `--oxideck` adresini ve PC güvenlik duvarını (UDP 14550) denetleyin. |
| Arayüzde "Pencere doluyor…" kalıyor | Kart servisi çalışmıyor ya da UDP 15000'e ulaşılamıyor: `ssh` ile kartta `canli.py`'nin açık olduğunu, PC güvenlik duvarının UDP'ye izin verdiğini denetleyin. |
| `TIDLExecutionProvider` yok | `source /opt/t3-edgeai-env` yapılmamış ya da overlay etkin değil (1. adım). Çıkarım CPU ile yine çalışır. |
| `ModuleNotFoundError: numpy` | Edge AI paketi kurulu değil; 1. adımdaki nota bakın. |
