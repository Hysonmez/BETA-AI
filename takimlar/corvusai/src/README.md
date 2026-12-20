# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1'in C7x/MMA hızlandırıcısında (TIDL) yapılır; kurulumdan sonra internet gerekmez.

| Dosya | Ne yapar |
|---|---|
| `degerlendir.py` | Jüri değerlendirmesi. `test-seti/` içindeki görüntülerde modeli NPU'da çalıştırır; mAP@0.5 (ana metrik), sınıf bazında AP, gecikme, FPS ve görüntü düzeyinde alarm oranlarını hesaplayıp `sonuc.json` yazar. `degerlendir.sh` tarafından çağrılır. |
| `kart_kamera.py` | Canlı demo. Karta takılı USB kameradan görüntü alır, NPU'da duman/ateş tespiti yapar, sınıfa göre eşik (duman 0,50 / ateş 0,35) ve zamansal doğrulama (son 10 karenin 6'sı) ile alarm verir; sonucu tarayıcıda canlı yayın olarak sunar. |

Ön işleme (iki dosyada aynı): görüntü OpenCV ile BGR okunur, oran korunarak 416×416'ya küçültülür, sağ/alt boşluk 114 ile doldurulur, NCHW float32 (0–255) olarak modele verilir. Model BGR bekler; kanal çevrilmez.

## Canlı demoyu çalıştırma

```bash
sudo su
source /opt/t3-edgeai-env
python3 src/kart_kamera.py --model-dizini model --kamera /dev/video0
```

Ardından aynı ağdaki bir bilgisayarda tarayıcıdan `http://<kartın-ip-adresi>:8080` açılır. Ayarlar: `--esik-duman`, `--esik-ates`, `--pencere`, `--gerekli`, `--port`.

## Değerlendirmeyi elle çalıştırma

```bash
sudo su
source /opt/t3-edgeai-env
python3 src/degerlendir.py --model-dizini model --test-seti test-seti --cikti /tmp/sonuc.json
```
