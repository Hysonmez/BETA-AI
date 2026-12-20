# Kart oturumu kontrol listesi (T3-GEM-O1 uzak erişim)

Randevu gününde bu sırayla ilerleyin. Her adımın çıktısını (metin olarak) saklayın; README'deki
sonuç tabloları bunlardan doldurulur. Uzak erişim bilgileri repoya ya da başka bir yere **yazılmaz**.

> **Randevu ve forum kuralları:**
> - **Edge AI kurulumu (resmî forum yanıtı):** Uzaktan erişim kartlarında `t3-gem-o1-edgeai` paketi ve TIDL overlay'i **kurulu gelmez**; oturum başında sizin kurup `sudo reboot` ile kartı yeniden başlatmanız gerekir (yeniden başlatmada sakınca yoktur).
> - **Son 5 dakika:** Erişim, yedekleme ve kart sıfırlaması için randevu bitiminden 5 dk önce otomatik kesilir. Uzun testleri (`profil.py` ≈10 dk, `calistir.py` ≈3–5 dk) son 15 dakikaya bırakmayın; çıktıları son 10 dakikadan önce kaydedin.
> - **Yedekleme ve kota (2048 MB):** Oturum sonunda yalnızca normal kullanıcının home dizini (`/home/<kullanici>`) yedeklenir ve sonraki randevuda geri yüklenir; `/root` ve sistem paketleri sıfırlanır. Bu yüzden repoyu ve çıktıları mutlaka `/home/<kullanici>` altında tutun, `pip install` için `--no-cache-dir` kullanın ve büyük veri/video dosyalarını home dizininde biriktirmeyin.
> - **Slot önerisi:** Edge AI kurulumu + yeniden başlatma + testler için ilk oturumda en az 2–3 ardışık slot ayırtın.

## 0A. Edge AI paketi ve overlay kurulumu (≈5–8 dk, ilk bağlantı)

Kartta `/opt/t3-edgeai-env` yoksa (uzaktan erişimde sıfırdan başlar), şartname s.4 adımlarını çalıştırın:

```bash
# 1) Edge AI paketini ve git'i kur
sudo apt update
sudo apt install -y t3-gem-o1-edgeai git

# 2) Overlay'i ekle (/boot/uEnv.txt içindeki overlays= satırına bir kez ekler)
grep -q "k3-am67a-t3-gem-o1-edgeai-apps.dtbo" /boot/uEnv.txt || \
  sudo sed -i '/^overlays=/ s/$/ k3-am67a-t3-gem-o1-edgeai-apps.dtbo/' /boot/uEnv.txt
grep "^overlays=" /boot/uEnv.txt

# 3) Kartı yeniden başlat (≈30–60 sn sonra SSH ile tekrar bağlanın)
sudo reboot
```

## 0B. Repo ve ortam hazırlığı (≈2 dk, reboot sonrası)

```bash
# 1) Normal kullanıcı olarak repoyu yedeklenen home dizinine al (sonraki oturumda sadece git pull yapar)
cd ~
[ -d challenge-01 ] && (cd challenge-01 && git pull) || git clone https://github.com/ahmettarikturkmen/challenge-01.git
cd challenge-01

# 2) Bulunduğun dizini koruyarak root + EdgeAI ortamına geç (cd ~ yapma; /root yedeklenmez)
sudo -s
source /opt/t3-edgeai-env
pwd   # /home/<kullanici>/challenge-01 olmalı
```

Ek Python paketi kurmak gerekirse home kotasını (2048 MB) korumak için `pip install --no-cache-dir -r takimlar/gemdenetim/requirements.txt` kullanın.
Kartta internet yoksa repo, düzenleyicilerin önerdiği yolla (USB / scp) `/home/<kullanici>/challenge-01` altına kopyalanır.

## 1. Kart ve yazılım sürümleri (≈1 dk) — çıktıyı kopyalayın

```bash
cat /proc/device-tree/model; echo; uname -m; uname -r
dpkg -l | grep -E "tidl|onnxruntime|edgeai"
python3 -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
```

Beklenen: `aarch64` ve sağlayıcılar arasında `TIDLExecutionProvider`. Paket sürümü **11.0** değilse
(ör. 11.2) derleme çıktıları uyumsuz olabilir; bu durumda hemen haber verin.

## 2. Resmî değerlendirme (≈3–5 dk) — `sonuc.json`

```bash
python3 olcum/calistir.py --takim gemdenetim --cikti sonuclar/kart
cat sonuclar/kart/gemdenetim/cikti/sonuc.json
```

Kontrol: `ek_metrikler.tidl_kullanildi` **1** olmalı. 0 ise TIDL açılamamış, CPU'ya düşülmüştür;
`sonuclar/kart/gemdenetim/calistirma.log` içindeki `UYARI:` satırını kopyalayın.

## 3. Performans profili (≈10 dk) — `docs/profil.json`

```bash
cd takimlar/gemdenetim
python3 src/profil.py --yapilandirma b16=tidl:model/artifacts/b16 int8=tidl:model/artifacts/int8 cpu=cpu
cat docs/profil.json
```

## 4. Demo videosu (30–90 sn, tek çekim, kesintisiz)

Ekran kaydını başlatın, sonra aynı terminalde:

```bash
cat /proc/device-tree/model; echo; uname -m
python3 -c "import onnxruntime as o; print(o.get_available_providers())"
head -5 veri/bolme.csv          # demo görüntüleri yalnızca MVTec TEST kısmından
python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu
```

Pencerede NORMAL/ANORMAL kararı, ısı haritası, FPS ve gecikme görünür; birkaç sağlam ve kusurlu
kare geçince kaydı durdurun. Ekranda "SİMÜLASYON VERİSİ" etiketi sürekli durur. Video YouTube'a
**liste dışı** yüklenir.

> **SSH notu:** Yalnızca terminal (ekransız SSH) üzerinden bağlıysanız port yönlendirme (`ssh -L 8765:127.0.0.1:8765 ...`) ile yerleşik internetsiz web panelini açabilirsiniz:
> `python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu --web-port 8765 --gosterme`
> Ardından tarayıcıda `http://127.0.0.1:8765` canlı MJPEG akışını ve `/durum` JSON telemetrisini gösterir. Ekransız video kaydı için `--kaydet /tmp/demo_cikti.mp4 --gosterme` de desteklenir.

## 5. Geri getirilecekler

- Adım 1'in çıktısı (sürümler)
- `sonuc.json` (adım 2)
- `profil.json` (adım 3)
- Demo videosunun YouTube bağlantısı
- Uzak oturumun bir ekran görüntüsü (README'deki düzenek görseli için; erişim bilgisi görünmesin)
- Son 5 dakika kesintisinden önce home dizini kullanımını kontrol edin: `du -sh /home/*` (< 2048 MB olmalı)
