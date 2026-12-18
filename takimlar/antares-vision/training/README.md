# training/

Model, T3 Gemstone kartında değil, ekran kartlı bir bilgisayarda (NVIDIA RTX 5060 Laptop, Python 3.12) eğitildi.
Eğitim verisi repoda yoktur; aşağıdaki adımlar HERIDAL ve SARD kaynaklarından aynı seti yeniden üretir.

```bash
pip install -r requirements-egitim.txt

# TI'ın YOLOX kodu (commit cbdd9d85def4e55e3fbbf38c155e183e90ed5cc6) ve ön eğitimli ağırlığı
git clone https://github.com/TexasInstruments/edgeai-yolox.git
# ağırlık: yolox-s-ti-lite_39p1_57p9_checkpoint.pth (bağlantısı edgeai-yolox/pretrained_models/ içinde)
export PYTHONPATH=$PWD/edgeai-yolox

# 1) HERIDAL (VOC) ve SARD (YOLO) görüntülerinden 640x640 karolar
python veri_hazirla.py --heridal <heridal> --sard <sard> --out <karisik> --preview <onizleme>

# 2) Karanlık karoları sisli karolarla değiştirerek sis odaklı set, sonra COCO biçimi
python sis_veri_seti.py --heridal <heridal> --sard <sard> --karisik <karisik> --out <veri_seti>
python coco_donustur.py --veri <veri_seti> --out veri_coco

# 3) Eğitim (60 epoch) ve ONNX aktarımı (çıkan model.onnx = ../model/model.onnx)
python edgeai-yolox/tools/train.py -f yolox_s_lite_human.py -d 1 -b 16 --fp16 -c <on_egitimli.pth>
python disa_aktar.py --agirlik cikti/yolox_s_lite_human/best_ckpt.pth

# 4) İnce ayar (nihai model): 3. adımın en iyi ağırlığından, onda bir öğrenme oranıyla 10 epoch.
# Temel model ONNX'i: python disa_aktar.py --agirlik <temel_best_ckpt.pth> --out temel.onnx
python ince_ayar_veri.py --veri veri_coco --model temel.onnx --insansiz <insansiz_goruntuler> \
       --ek <etiketli_ek_goruntuler/train> --out veri_ince_ayar
python edgeai-yolox/tools/train.py -f yolox_s_lite_human_ince_ayar.py -d 1 -b 16 --fp16 -c <temel_best_ckpt.pth>
python disa_aktar.py --agirlik <ince_ayar_best_ckpt.pth> --out ../model/model.onnx
```

Ek veri yapay zekâ ile üretildi ve repoda değildir: zor negatifler için insansız hava görüntüleri (165 karo
çıktı) ve 20 insanlı (51 kişi), 20 insansız görüntü (346 karo). Toplam eğitim kümesi 3261 karo, RTX 5060
Laptop'ta yaklaşık 11 dakika. Bu görüntülerin hiçbiri `test-seti/` içinde değildir.

TIDL derlemesi x86 Ubuntu 22.04'te (WSL), `edgeai-tidl-tools` 11_00_06_00 ile yapılır:

```bash
TIDL_KUR=<edgeai-tidl-tools kurulumu> bash derle.sh ../model/model.onnx <kalibrasyon> <cikis>
```

Kalibrasyonda 88 adet 640×640 görüntü kullanıldı (48 HERIDAL/SARD eğitim karosu, yapay zekâ ile üretilmiş 40
görüntü), 5 iterasyon. Görüntüler repoda değildir ve hiçbiri `test-seti/` içinde yoktur. `<cikis>` içindeki
`*.bin` ve `*.txt` dosyaları `../model/tidl/` altına konur.

Windows'ta iki not: `PYTHONUTF8=1` ayarlanmalı ve `edgeai-yolox/yolox/utils/setup_env.py` içindeki
`configure_nccl` (Linux'a özgü) atlanmalıdır.

| Dosya | Görevi |
|---|---|
| `veri_hazirla.py` | Karo kesimi, sahne ayrık eğitim/doğrulama bölmesi, sızıntı denetimi |
| `sis_veri_seti.py` | Sentetik sis (hafif/orta/yoğun) ve Fast DCP ile iyileştirilmiş karolar |
| `imgproc/` | Sis üretimi (Koschmieder modeli) ve iyileştirme |
| `coco_donustur.py` | YOLO biçiminden COCO biçimine |
| `yolox_s_lite_human.py` | YOLOX-s-lite deney ayarı |
| `ince_ayar_veri.py` | İnce ayar kümesi: zor negatifler ve ek etiketli görüntülerden karolar |
| `yolox_s_lite_human_ince_ayar.py` | İnce ayar deney ayarı |
| `disa_aktar.py` | Ham çıktılı (p3, p4, p5) ONNX aktarımı |
| `derle.sh`, `derle.py` | Nihai modelin TIDL derlemesi (çıktısı `../model/tidl/`) |
