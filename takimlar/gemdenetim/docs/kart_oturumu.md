# Kart oturumu kontrol listesi (T3-GEM-O1 uzak erişim)

Randevu gününde bu sırayla ilerleyin. Her adımın çıktısını (metin olarak) saklayın; README'deki
sonuç tabloları bunlardan doldurulur. Kartın imajına, overlay ayarlarına ve sistem paketlerine
**dokunulmaz**; uzak erişim bilgileri repoya ya da başka bir yere yazılmaz.

## 0. Hazırlık (≈2 dk)

```bash
sudo su
source /opt/t3-edgeai-env
cd ~ && git clone https://github.com/ahmettarikturkmen/challenge-01.git
cd challenge-01
```

Kartta internet yoksa repo, düzenleyicilerin önerdiği yolla (USB / scp) kopyalanır.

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

## 5. Geri getirilecekler

- Adım 1'in çıktısı (sürümler)
- `sonuc.json` (adım 2)
- `profil.json` (adım 3)
- Demo videosunun YouTube bağlantısı
- Uzak oturumun bir ekran görüntüsü (README'deki düzenek görseli için; erişim bilgisi görünmesin)
