# training/

Bu klasördeki betikler kartta değil, eğitim bilgisayarında (Ubuntu 22.04, Python 3.10, NVIDIA GPU önerilir) çalışır. Eğitim verisi repoya konmaz.

| Dosya | Görev |
|---|---|
| `visdrone_ortak.py` | VisDrone ek açıklamalarını okur; insan = pedestrian + people; yok sayılan bölgeleri griyle örter. |
| `test_seti_hazirla.py` | VisDrone2019-DET **test-dev** bölümünden sabit tohumla 150 görüntülük test seti üretir (YOLO biçimi). |
| `visdrone_coco_donustur.py` | VisDrone2019-DET **train** ve **val** bölümlerini edgeai-modelmaker COCO biçimine çevirir (tek sınıf: person). |
| `config_visdrone_person.yaml` | edgeai-modelmaker yapılandırması: YOLOX-nano-lite ince ayarı + AM67A (TIDL, SDK 11.0) için 8 bit derleme. |
| `paketle.sh` | modelmaker derleme çıktısını `model/` klasörüne kopyalar. |
| `demo_girdisi_hazirla.py` | Demo videosu için VisDrone2019-VID dizisinden (ya da bir videodan) 1280×720, 6 FPS girdi videosu üretir; kartta `src/canli.py --video ... --gercek-zaman` ile işlenir. |

Ayrım: eğitim = train, eğitim sırasında doğrulama = val, yarışma test seti = test-dev. Bölmeler VisDrone ekibinin resmî bölmeleridir; aynı görüntü iki bölmede yer almaz.
