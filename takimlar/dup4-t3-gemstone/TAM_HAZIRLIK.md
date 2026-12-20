# Tam hazırlık planı

Hazırlık `feature/tam-hazirlik` dalında, yerel `teslim/final` (`e66e47f`) üzerinde yapıldı. Değişiklikler uzak `teslim/final` (`b3a3b94`) üzerine alındı. Tarih: 20 Aralık 2026.

Teslim tarihi depoda 20 Aralık 2026 23.59 olarak yazılıdır. Çelişkide şartname geçerlidir.

## Bu dalda doğrulanan durum

| Denetim | Ortam | Sonuç |
| --- | --- | --- |
| `python3 olcum/kontrol.py --takim dup4-t3-gemstone` | WSL Ubuntu, commit'li LF kopya | `uygun` |
| Aynı denetim | Windows çalışma kopyası | Hata. `olcum/kontrol.py` Windows yolunu bash'e ters bölüyle verir. Resmî betik değiştirilmez |
| `src/degerlendir.py`, V19, 301 görüntü | Windows, yerel CPU | Kutu F1 0,99884, 1296/2/1, `o1_olcumu` 0 |
| `sudo python3 olcum/calistir.py --takim dup4-t3-gemstone` | O1 `o1-02`, fork'taki `teslim/final` (`b3a3b94`) | `basarili`, kutu F1 0,99884, 2,27 FPS, P95 759,9 ms |
| `pytest tests` | Windows, Python 3.14, `e66e47f` tabanı | 260 geçti, 7 atlandı, 0 hata |
| `pytest tests --continue-on-collection-errors` | Windows, Python 3.14, `b3a3b94` tabanı | 228 geçti, 9 atlandı, 19 düştü, 2 dosya yüklenemedi. Hepsi bu tabanda olmayan `gelistirme/`, `training/v19/veri` ve `sentetik-montaj/` dosyalarına bağlıdır |
| Aynı test, çalışma zamanı alt kümesi eklendikten sonra | Windows, Python 3.14 | 237 geçti, 9 atlandı, 10 düştü, 2 dosya yüklenemedi. Kalanlar karar testi, V19 eğitim verisi, v24 ve inceleme kayıtlarına bağlıdır |
| `vision.pul_oturum` demo senaryoları | Windows, V20 CPU | Başarılı `SUCCESS`, süren hata `FAILED`, belirsiz `UNVERIFIED`, uzun oturum 8 kare |
| `vision.model_secim.katalog()` | Windows | V19, V20, V21 hazır. Aktif V21 |

Depodaki `degerlendir.sh` ve `degerlendir_v13.sh` blob'ları LF'tir. GitHub'dan çekilen kopya etkilenmez.

## Bu dalda yapılan düzeltmeler

- `.gitattributes`: `*.sh` her çıkışta LF olur. Windows çalışma kopyasında `core.autocrlf=true` iken `degerlendir.sh` CRLF çıkıyordu. Bu kopyadan alınan `git archive` Linux bash'te `unexpected end of file` verdi. Karta Windows'tan aktarılan paket de bu yoldan geçer.
- `tests/test_segman_geometri.py`: `gelistirme/v24/` `.gitignore` içindedir. Kareler yokken beş test hata yerine atlanır. Doğrudan çalıştırmadaki atlama mesajı korunur.
- `tests/test_yuva_otomatik.py`: `yuva_otomatik.calistir()` izlenen `gelistirme/kalibrasyon_aday/` dosyalarının üzerine yazıyordu. Test bitince dosyalar önceki baytlarına döner.
- `src/degerlendir.py`: `o1_olcumu` sabit 0 idi. Artık Linux, aarch64 ve `/opt/t3-edgeai-env` birlikteyse 1 olur. Ölçüt `src/vision/donanim.py` ile aynıdır. Kartta `o1_uzerinde True` döndü. Test: `tests/test_v19.py::test_o1_izi`.
- README, `SINIRLILIKLAR.md`, `TEST_RAPORU.md`, `docs/EGITIM_VE_KART.md`, `docs/O1_CPU_KAYITLARI.md`: kart jüri ölçümü yazıldı. TIDL ve karar Micro F1 ölçülmedi olarak kaldı.

## Teslimden önce: insan işi

| Madde | Durum | Yapılacak |
| --- | --- | --- |
| Üye GitHub kullanıcı adları | README'de yazıldı: Busenuryurdakul (kaptan), gokayys, bpengineer, tabareksaa | Tamam |
| Demo videosu | Yerel taslak `DUP4_Montaj_Demo.mp4`, 35,6 sn, sentetik | YouTube'a yüklenir, bağlantı README demo başlığına yazılır. Sentetik olduğu açıklamada kalır |
| Başvuru formu | Gönderilmedi | Fork bağlantısı ve video bağlantısı forma girilir |
| Geliştirme verisi | Yerel `teslim/final` üç commit'te yaklaşık 30 bin dosya taşır: `gelistirme/` 730 MB, `training/v19/veri` 123 MB. Uzak dalda yalnız çalışma zamanı alt kümesi vardır: V20 ve V21 ONNX, `gelistirme/v21/sabit-roi/` pul ve kalibrasyon kareleri, `gelistirme/v20/referans`, `gelistirme/v20/on-gorunum/profiller` ve `referans`; 224 dosya, yaklaşık 27 MB | Kalan veri gönderilmez. Kalan 10 test ve 2 test dosyası bu veriye bağlıdır. Jüri yolu bu dosyalara bağlı değildir |
| Model lisansı | V19 ONNX depoda. AGPL-3.0 notu README'de | Takım kararı yazılır. MIT metni ağırlık lisansını değiştirmez |

## Kart oturumu: jüri ortamının birebir denemesi

20 Aralık 2026, 14.38–14.41. Kart `o1-02`: Ubuntu 22.04.5, Python 3.10.12, `t3-gem-o1-edgeai` 11.0-3, `t3-onnxruntime` 1.15.0-3, `/opt/t3-edgeai-env` var. Kart boştaydı.

1. Fork'tan `teslim/final` klonlandı: `b3a3b94`, 69 MB. Windows arşivi kullanılmadı.
2. `sudo python3 olcum/calistir.py --takim dup4-t3-gemstone --cikti ~/juri-tam-2026-12-20/cikti`.
3. Kurulum: pip `opencv-python-headless` 4.10.0.84 ve `jsonschema` 4.23.0 ile bağımlılıklarını kurdu. NumPy ve ONNX Runtime kartın sistem paketinden geldi. Sabah görülen `jsonschema` eksikliği jüri kurulumunda kapanıyor.
4. Çalıştırma internetsiz ağ ad alanında, root olarak yapıldı. `commit_disi_degisiklik` false.
5. Sonuç: kutu F1 0,99884, 1296/2/1, 2,27 FPS, ortalama 440,1 ms, P95 759,9 ms, RAM 123617280 bayt. Kurulum 25,7 sn, çalıştırma 136,5 sn. Jüri zaman sınırı 1800 sn'dir.
6. Kayıtlar `o1-sonuclar/2026-12-20-juri-tam/` altına alındı. Arşiv SHA256 kartta ve bilgisayarda aynı: `a1370c29a27ff9aa0c8ff156a4f1b0a62923aca21d53f1cb741c759d5f2255e7`.

Kart hızı için öneri, ölçülmedi: `src/vision/runtime.py` oturumu `intra_op_num_threads=2` ile açar; kartta dört çekirdek vardır. Değişiklik yapılırsa jüri koşusu kartta tekrarlanır ve README yalnız yeni ölçümle güncellenir.

## Teslimden sonra: ölçülmemiş kısım

- Bağımsız sıralı karar oturumu ve insan doğrulamalı `expected.json`. Karar noktası Micro F1 bunsuz yazılmaz.
- Üretim reçetesinin fiziksel doğrulaması. E02 toleransı ölçülmeden yazılmaz.
- Gerçek kamera bağlantısı ve düzenek fotoğrafı.
- TIDL derlemesi ve hızlandırıcı ile CPU karşılaştırması.

## Birleştirme ölçütü

- `olcum/kontrol.py` Linux kopyada `uygun` kalır.
- `degerlendir.sh` aynı `sonuc.json` değerlerini yazar.
- Testler bu değişiklikle yeni hata almaz.
- README'ye yalnız ölçülmüş değer girer.
