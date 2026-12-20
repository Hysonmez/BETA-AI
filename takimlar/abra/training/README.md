# Engelsiz Rota v04 eğitimi

Kartta [test setini değerlendirmek](../README.md#kurulum-ve-çalıştırma) için repodaki model yeterlidir. Aşağıdaki adımlar bilgisayarda eğitim ve TIDL derlemesi içindir. Her komut bloğuna `takimlar/abra/` dizininden başlayın.

## Eğitim verisi

Eğitim görüntüleri için [veri kaynaklarına ve lisanslarına](../docs/veri_seti/LISANSLAR.md) bakın. [Veri hazırlama betikleri](veri_hazirlama/) kaynak etiketlerini [ortak sınıflara](../docs/veri_seti/esleme_tablosu.md) dönüştürür.

| İşlem | Betikler |
|---|---|
| SANPO ve GOOSE karelerini seçme, indirme ve eşleme | `sanpo_1_maske_tara.py`, `sanpo_2_indir_yaz.py`, `goose_1_etiket_tara.py`, `goose_2_indir_yaz.py` |
| RTK ve DNIT arşivlerini işleme ve bölümlere ayırma | `mendeley_yaz.py`, `rtk_dnit_val.json` |
| Kampüs karelerini ekleme | `kampus_ekle.py` |
| Mevcut bölümleri özel bir plana göre güncelleme (isteğe bağlı) | `yeniden_bol.py` |
| Listeleri, istatistikleri ve tutarlılık kontrollerini hazırlama | `sonlandir.py`, `kontrol.py` |

Veri kökünde `lists/train.txt` ve `lists/val.txt` dosyaları ile `images/`, `masks/` ve `depth/` dizinleri bulunur. SANPO derinlik haritalarındaki 16 bit değerler 256’ya bölündüğünde metre cinsinden uzaklığı verir.

## Eğitim ve ONNX çıktısı

Ubuntu üzerinde RTX 3090, Python 3.10, CUDA 12.1, PyTorch 2.5.1 ve torchvision 0.20.1 kullandık. Betikler ayrıca `numpy`, `pillow`, `onnx` ve `onnxruntime` kullanır.

[ayarlar.json](egitim/ayarlar.json) içindeki `veri_koku` alanına veri dizininin tam yolunu yazın. Eğitim, değerlendirme ve ONNX çıktıları `kosular/tam_v1_4/` altında toplanır.

```bash
cd training/egitim
python egit.py --ad tam_v1_4
python degerlendir.py --model kosular/tam_v1_4/en_iyi.pt
python disari_aktar.py --model kosular/tam_v1_4/en_iyi.pt --cikti kosular/tam_v1_4/model_v04.onnx
```

[Eğitim günlüğü ve sınıf başına doğrulama sonuçları](sonuclar_v04/)

## TIDL derleme ve doğrulama

TI edgeai-tidl-tools `11_00_06_00` (AM67A / J722S, SDK 11.0) ve uyumlu `onnxruntime_tidl` paketini kullanın. `VERI_KOKU` için veri dizininin tam yolunu girin.

Aşağıdaki komutlar repodaki [hazır ONNX modelini](../model/model_v04.onnx) derler. Kendi ONNX çıktınızı kullanmak için önce `onnx.shape_inference.infer_shapes_path` ile tensör boyutlarını çıkarın ve `DERLE_ONNX` değişkenini bu dosyanın yoluna ayarlayın.

```bash
cd training/tidl_derleme
export VERI_KOKU=/yol/veri_seti
python derle.py derle --bits 16 --cikti artifacts
python derle.py dogrula --cikti artifacts
```

Kalibrasyonda doğrulama bölümünden [12 görüntü](tidl_derleme/kalibrasyon_listesi.txt) ve 5 tekrar kullandık. [Derleme](tidl_derleme/v04_derle.log) 124 düğümün tamamını C7x/MMA’ya aktardı. Aynı görüntülerde [ONNX ve TIDL emülasyonu karşılaştırması](tidl_derleme/v04_dogrula.log) %99,73 piksel uyuşması ve 0,9994 ortalama derinlik korelasyonu verdi.

## Test seti

[Yarışma test seti](../test-seti/README.md) ekibin 014 numaralı kampüs kaydından alınmıştır. `test_seti_olustur.py` ise doğrulama bölümünden örnek seçer. Bu betiği denerseniz mevcut test dosyalarını korumak için `--cikti` ve `--kaynaklar` ile ayrı yollar belirtin.
