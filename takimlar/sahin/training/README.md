# training/

Kartta değil, **geliştirme bilgisayarında** (x86, Ubuntu 24.04) çalışan hazırlık betikleri. Kartın kullandığı her dosya
(`model/` altındakiler ve `test-seti/`) bunlarla üretildi. Betikler geliştirme klasör düzenini varsayar
(proje kökünde `veri/`, `model/`, `harici/accelerated_features` = XFeat deposu, commit e92685f); yollar betiklerin başındadır.

| Sıra | Betik | Ne yapar | Ortam |
|---|---|---|---|
| 1 | `harita_indir.py` | SWISSIMAGE 10 cm karolarını swisstopo'nun açık veri servisinden (data.geo.admin.ch) indirir, 0,25 m/piksel mozaik yapar (2018, 2021, 2024) | Python 3.12, OpenCV |
| 2 | `egitim_veri_indir.py` | İnce ayar için test bölgesinden 6–77 km uzak 8 bağımsız SWISSIMAGE bölgesinden 3'er yıl = 24 piksel-hizalı ortofoto indirir (testle %0 kesişim) | Python 3.12, OpenCV |
| 3 | `xfeat_finetune.py` | XFeat tanımlayıcı ve güven katmanlarını bu 8 bağımsız bölgenin çok-yıllı çiftleriyle ince ayarlar (`keypoint_head` dondurulur, dual-softmax + güven + öğretmen koruma, 2000 adım, GPU) | PyTorch (CUDA) |
| 4 | `xfeat_onnx.py` | İnce ayarlı XFeat ağını TIDL'e uygun hale getirip ONNX'e çevirir ve PyTorch ile eşdeğerliğini ölçer (fark ≤ 5·10⁻⁵) | PyTorch |
| 5 | `tidl_derle.py` | ONNX modeli AM67A hızlandırıcısı için derler (edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version=11_00_00_00`, 8 bit, 2021 harita yılından 16 kalibrasyon karesi) → `model/tidl_xfeat_1024/` | Python 3.10, onnxruntime-tidl 1.15 |
| 6 | `harita_ozellik.py` | 2021 haritasının (0,5 m/piksel) noktalarını ve tanımlarını tam hassasiyetle **bir kez** çıkarır → `model/harita_2021_0.5m.npz` (383 386 nokta) | PyTorch |
| 7 | `sinav_uret.py` (+ `konum_olcum.py`) | Başka yıllardan sınav kareleri üretir (tohum 1 = test seti) | Python 3.12, OpenCV |
| 8 | `test_seti_kur.py` | Sınav klasörlerini `test-seti/` biçimine kopyalar (dosya adına yıl öneki) | Python 3 |

Eğitim / ince ayar: XFeat'in hazır ağırlıklarından (verlab/accelerated_features, Apache-2.0) başlanarak test bölgesinden tamamen bağımsız (6–77 km uzak, %0 örtüşme) 8 İsviçre bölgesinin farklı yıllarına ait ortofotolarıyla çok-yıllı/mevsimsel dayanıklılık için ince ayar yapıldı (`egitim_veri_indir.py`, `xfeat_finetune.py`). Doğrulama ve zor şart setlerinde 10 m içinde bulma oranı %60–80 bandından %91–96'ya yükseldi, "yanlış ama emin" oranı %0'a indi.
Harita dosyası kayıpsız sıkıştırılmıştır (`np.savez_compressed`; içerik ilk çıkarılanla bit bit aynı, sha256 ile doğrulandı).

## Yöntem seçimi test setine bakılmadan yapıldı

`test-seti/` (tohum 1) yalnız sonuç bildirmek için kullanıldı. Yöntem kararları (ön eleme yarıçapı, oylama türü ve eşiği, yedek
aramanın kapatılması) **ayrı tohumlarla üretilmiş, test setiyle ortak karesi olmayan** doğrulama ve zor şart setlerinde verildi:

```bash
python sinav_uret.py --kamera 2018 --tohum 2 --cikti veri/dogrulama/t2_2018                     # dogrulama, 150 kare
python sinav_uret.py --kamera 2024 --tohum 2 --cikti veri/dogrulama/t2_2024                     # dogrulama, 150 kare
python sinav_uret.py --kamera 2018 --tohum 3 --n 100 --sapma 150 --cikti veri/zor/t3_2018_onceki150        # onceki konum ±150 m
python sinav_uret.py --kamera 2024 --tohum 4 --n 100 --yon-hata 20 --olcek-hata 0.2 --cikti veri/zor/t4_2024_yon20_olcek20  # pusula ±20°, olcek ±%20
```

| Betik | Ne yapar |
|---|---|
| `s5_teshis.py` | Ön elemede çıkan "yanlış ama emin" karelerin teşhisi: doğru modelin oyu ön elemede de var mı, oylama daha çok denemeyle buluyor mu |
| `s5_oylama_deney.py` + `s5_oylama_ozet.py` | Oylama yöntemlerini (doğrudan homografi 5000/50000 deneme, iki aşamalı 16/32 px) aynı eşlerde karşılaştırır |
| `s5_karsilastir.py` | `src/konum.py` koşularını karşılaştırır (özet, kare kare fark, yedeksiz hesap) |
| `merkez_esler.py` + `merkez_deney.py` | Oylamadan sonraki merkez hesabı seçeneklerini (homografi, afin, cezalı en küçük kareler) 500 doğrulama/zor karede karşılaştırır; `src/konum.py` içindeki ceza = 1 burada seçildi |
| `s5_xfeat_hiz.py` (+ `xfeat_np_eski.py`) | Hızlandırılmış son işlemin eski sürümle **bit bit aynı** sonuç verdiğini (`np.array_equal`) ve hızını ölçer |

## 16 bit çıkış denemesi (8 bit kaybı için)

`tidl_derle.py --katman16 tanimlar,nokta_logit` ağın son iki katmanını 16 bit, geri kalanını 8 bit derler (TIDL karma hassasiyet).
Doğrulama setinde (300 kare, 10 m içinde): tam hassas 222, 8 bit 219, 16 bit çıkışlı 218 kare; "yanlış ama emin" üçünde de 0.
Değişen kareler iki yöne de dönüyor (60 oy ve 10 m sınırında) → kazanç yok, 8 bitte kalındı; test setinde koşulmadı.

## Masa demosu hazırlığı

| Betik | Ne yapar |
|---|---|
| `demo_harita_bas.py` | Basılacak haritayı üretir: SWISSIMAGE **2024** (kartta saklı harita 2021), 1:2500, A3 ya da iki A4; bölge, sınav ve doğrulama karelerinin başarılı olduğu alandan seçildi |
| `demo_simule.py` | Kâğıdın üstünde gezdirilen kamerayı bilgisayarda taklit eder (baskı soluklaşması, masa, lamba, eğiklik, bulanıklık; kâğıttan çıkıp dönen rota) |
| `demo_degerlendir.py` | `src/demo.py` kaydını taklidin gerçeğiyle karşılaştırır |

Doğrulama (300 kare) ve zor şart (200 kare) setlerinde, ön elemeli aramada doğrudan homografi → iki aşamalı oylama (32 px):
10 m içinde bulma %66,0 → %74,0 ve %67,5 → %73,0; "yanlış ama emin" 1 → 0 ve 1 → 0 kare. Yedek (1 km) arama bu 500 karede
125 kez devreye girip hiç ek kare bulmadı → değerlendirmede kapalı.
