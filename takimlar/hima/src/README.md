# src/ — kart üzerinde çalışan kod

Kameradan ya da test setinden gelen görüntüde araçları bulur, her araca numara verip takip eder ve trafik durumunu ölçer. Her şey kart üzerinde, internetsiz çalışır. Ek paket gerekmez: `numpy`, `opencv` ve `onnxruntime` kartta hazırdır.

## Akış

```
görüntü ──> goruntu.py ──> dedektor.py ──> takipci.py ──> yogunluk.py ──> cizim.py
            (okuma,         (model,          (araç           (sayı, hız,      (kutu, numara,
             boyutlandırma)  TIDL / CPU)      numaraları)     durum)           durum paneli)
```

| Dosya | Ne yapar |
|---|---|
| `dedektor.py` | ONNX modelini çalıştırır. Kartta derlenmiş `model/artifacts/` varsa TIDL hızlandırıcısını, yoksa CPU'yu kullanır. YOLOX, YOLO (ultralytics) ve NMS'i içinde olan (TI model-maker) çıktıları tanır. Tüm araç türlerini tek sınıfa (`arac` = 0) indirir. |
| `takipci.py` | Araç takibi (ByteTrack fikri, sadece numpy). Kalman filtresiyle aracın bir sonraki yerini tahmin eder, Macar algoritmasıyla eşleştirir. Düşük puanlı (yarı kapanmış) tespitleri de kullanır. |
| `yogunluk.py` | Her kare için araç sayısı, ortanca hız (araç boyu / saniye), doluluk ve durum: **AKICI**, **YOGUN**, **KILITLI**. |
| `cizim.py` | Kutuları, araç numaralarını ve sol üstteki durum panelini çizer. |
| `degerlendir.py` | Test setinin tamamını işler; tahminleri, takip dosyasını, süreleri ve `yogunluk.csv`'yi yazar. `degerlendir.sh` bunu çağırır. |
| `canli.py` | Kamera, video ya da görüntü klasörüyle canlı çalışma (demo videosu için). |
| `metrikler.py`, `sonuc_json.py`, `metrik_hesapla.py` | Puan hesabı (mAP, MOTA, IDF1) ve `sonuc.json` yazımı. |

## Kullanım (takım klasöründen)

```bash
# Test setiyle tam değerlendirme (sonuc.json cikti/ klasörüne yazılır)
./degerlendir.sh

# Kamera ile canlı (ekran bağlıysa --goster; q ile çıkılır)
python3 src/canli.py --kaynak /dev/video2 --goster

# Video işle ve çizilmiş halini kaydet
python3 src/canli.py --kaynak video.mp4 --cikis sonuc.mp4 --csv yogunluk.csv

# Test setinde çizilmiş görüntüler üret (her 10 karede bir)
python3 src/degerlendir.py --test-seti test-seti --cikti cikti --gorsel 10

# Sadece takipçiyi dene: model yerine doğru etiketleri kullanır
python3 src/degerlendir.py --test-seti test-seti --cikti cikti-gt --gt-tespit
```

## Model değişirse

Şu an model: `model/` içindeki yolox_nano_lite paketi (`kurulum.sh` açar). Yeni model için:

1. Yeni paketi `model/` içine koyun (100 MB'tan büyükse HuggingFace'e yükleyip `model/indir.txt` yazın).
2. `model/model.json` içinde `"dosya"` alanına ONNX dosyasının yolunu yazın.
3. Model tek sınıflıysa (ya da tüm sınıfları araçsa) başka ayar gerekmez. Gerekirse:
   - `"tur"`: `"yolox"`, `"yolo"` ya da `"hazir"` (boş bırakılırsa kod kendisi anlar)
   - `"arac_siniflari"`: araç sayılacak sınıf numaraları, ör. `[0, 1, 2]`
   - `"renk"` (`"BGR"`/`"RGB"`), `"olcek"` (ör. `0.00392157` = 1/255), `"dolgu"` (`"sol_ust"`, `"orta"`, `"yok"`)
4. Kartta TIDL için derlenmiş klasörü `model/artifacts/` altına koyun. Başta yazan `cihaz=TIDL` satırı hızlandırıcının kullanıldığını gösterir.
5. `model/model.json` içindeki `"takip"` eşikleri modelin puanlarına göre seçildi; yeni modelde `--gt-tespit` ve test setiyle yeniden ayarlayın.

## Durum eşikleri

`yogunluk.py` içindeki başlangıç değerleri: hız < 0.15 boy/sn ise KILITLI, hız < 0.6 boy/sn ya da doluluk > %30 ise YOGUN (en az 3 araç varken). Değerler yaklaşık 2 saniyelik ortalamayla hesaplanır. Kendi videolarınızla ayarlayın.
