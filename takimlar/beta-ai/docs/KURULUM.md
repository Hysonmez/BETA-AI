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

## 3. Canlı demo

### Kartta

```bash
sudo su
source /opt/t3-edgeai-env
cd BETA-AI/takimlar/beta-ai
python3 src/canli.py --port 15000
```

Servis UDP 15000'de 10 Hz sensör satırlarını bekler; her satırda son 6,4 s'lik pencereyle çıkarım yapar, kararı gönderene geri yollar ve saniyede bir konsola yazar:

```
t=  20.0s  karar=suruklenme  P(spoof)=0.99  çıkarım=2.61 ms  [CPUExecutionProvider]
```

### Yer istasyonu PC'sinde

Gerekenler: Python 3.10+, `numpy`, Ethernet ile karta erişim (örnekte kart `192.168.137.26`).

```bash
git clone https://github.com/Hysonmez/BETA-AI.git
cd BETA-AI/takimlar/beta-ai
pip install numpy
python demo/arayuz.py --ucus <ucus.npy> --kart 192.168.137.26 --senaryo
```

Tarayıcıda `http://127.0.0.1:8080` açın. `--senaryo` ile saldırılar zaman çizelgesine göre otomatik başlar (14. s yavaş sürükleme, 40. s konum sıçraması, 60. s meaconing); vermezseniz arayüzdeki düğmelerle istediğiniz anda başlatırsınız.

`ucus.npy` bir oxipilot simülasyon uçuşudur (bkz. 4. adım).

## 4. Simülasyon uçuşları üretmek (oxipilot)

```bash
git clone https://github.com/abcmakine/oxipilot.git
cd oxipilot
cargo build --release -p sim-runner -p logdec
cd ../BETA-AI/takimlar/beta-ai/training
pip install numpy
python senaryo_uret.py --cikti senaryolar --adet 140 --tohum 1000      # eğitim uçuşları
python senaryo_uret.py --cikti senaryolar_test --adet 40 --tohum 5000  # test uçuşları (ayrı tohum)
python ucuslari_topla.py --oxipilot ../../../../oxipilot --senaryolar senaryolar --cikti ucuslar
python ucuslari_topla.py --oxipilot ../../../../oxipilot --senaryolar senaryolar_test --cikti ucuslar_test
```

Her senaryo `sim-runner --scenario` ile uçurulur, giriş-tam log `logdec` ile CSV'ye açılır ve 10 Hz ham sensör tablosuna (`ucuslar/*.npy`) çevrilir.

## 5. Modeli yeniden eğitmek

```bash
pip install torch onnx numpy
python egit.py --ucuslar ucuslar --cikti ../model/oxiguard.onnx --adet 24000 --tur 10
python test_seti_yaz.py --ucuslar ucuslar_test --cikti ../test-seti --adet 400
```

## 6. Sorun giderme

| Belirti | Çözüm |
|---|---|
| Arayüzde "Pencere doluyor…" kalıyor | Kart servisi çalışmıyor ya da UDP 15000'e ulaşılamıyor: `ssh` ile kartta `canli.py`'nin açık olduğunu, PC güvenlik duvarının UDP'ye izin verdiğini denetleyin. |
| `TIDLExecutionProvider` yok | `source /opt/t3-edgeai-env` yapılmamış ya da overlay etkin değil (1. adım). Çıkarım CPU ile yine çalışır. |
| `ModuleNotFoundError: numpy` | Edge AI paketi kurulu değil; 1. adımdaki nota bakın. |
