# TIDL derleme (yalnız PC, x86)

Model kartta derlenmez. TI `edgeai-tidl-tools` **11_00_06_00** = Processor SDK Linux 11.00.00.08
(kart SDK 11.0; 11_00_08_00 ek C7x firmware yaması ister, 11_01 kartta güncelleme ister).
Karttaki sürüm 16 Aralık 2026'da doğrulandı: `arm-tidl-j722s` 11.0.0-2 (SDK 11.0).

```bash
docker build --build-arg REL=11_00_06_00 -t gagahertz-tidl:11_00_06_00 training/tidl          # Ubuntu 22.04 + onnxruntime_tidl + AM67A araçları
~/.cache/gagahertz/venv-egitim/bin/python training/tidl/derle.py kalibrasyon   # 102 eğitim penceresi, sınıf dengeli
docker run --rm -u $(id -u):$(id -g) -v $PWD:/is -v ~/.cache/gagahertz/veri/ogrenci:/veri \
    gagahertz-tidl:11_00_06_00 python3 training/tidl/derle.py derle --kalibrasyon /veri/kalibrasyon.npy
# 8-bit kaybı: test setini PC'de TIDL emülasyonuyla çalıştır (gecikmesi kartı temsil etmez)
docker run --rm -u $(id -u):$(id -g) -v $PWD:/is gagahertz-tidl:11_00_06_00 \
    python3 src/degerlendir.py --test-seti test-seti --cikti /tmp/sonuc-tidl --saglayici tidl
```

Çıktı: `model/ogrenci-tidl/` (repoya girmez) ve `model/ogrenci-tidl.tar` (repoda; `kurulum.sh` açar).
Ayarlar: 8 bit (son katmanın çıkışı 16 bit, `--cikis16`; yoksa kart yanlış sonuç verir), `accuracy_level` 1, 5 kalibrasyon yinelemesi, giriş float (dönüşüm C7x'te).

## Kartta sürüm farklı çıkarsa

`model/` içindeki derleme 11_00_06_00 içindir. Yedekler `~/.cache/gagahertz/tidl/artifact/<sürüm>/` altında durur:

```bash
training/tidl/yedek_derle.sh                  # üç sürümü derler; model/ değişmez (ogrenci.onnx değişince yinele)
training/tidl/surum_sec.sh 11_00_08_00        # kartın sürümünü model/ogrenci-tidl.tar yapar
```

| Sürüm | TI uyumluluk tablosunda AM67A | Not |
| --- | --- | --- |
| 11_00_06_00 | Processor SDK Linux 11.00.00.08 | teslimdeki derleme |
| 11_00_07_00 | Processor SDK Linux 10.01.00.04 | SDK 11.0 için listelenmiyor |
| 11_00_08_00 | Processor SDK Linux 11.00.00.08 | karta C7x yazılım yaması ister; `c7x_firmware_version` ile derlenir |

Kartta 11_00_07_00 ve 11_00_08_00 yüklenmiyor; 11_00_06_00 çalışıyor
(son katman 16-bit iken; [README](../../README.md#tidl-bulgusu)).
