# TIDL derleme (yalnız PC, x86)

Model kartta derlenmez. TI `edgeai-tidl-tools` **11_00_06_00** = Processor SDK Linux 11.00.00.08
(kart SDK 11.0; 11_00_08_00 ek C7x firmware yaması ister, 11_01 kartta güncelleme ister).
Kartta sürüm `dpkg -l arm-tidl-j722s` ile doğrulanmalıdır (henüz doğrulanmadı).

```bash
docker build -t gagahertz-tidl:11_00_06_00 training/tidl          # Ubuntu 22.04 + onnxruntime_tidl + AM67A araçları
~/.cache/gagahertz/venv-egitim/bin/python training/tidl/derle.py kalibrasyon   # 102 eğitim penceresi, sınıf dengeli
docker run --rm -u $(id -u):$(id -g) -v $PWD:/is -v ~/.cache/gagahertz/veri/ogrenci:/veri \
    gagahertz-tidl:11_00_06_00 python3 training/tidl/derle.py derle --kalibrasyon /veri/kalibrasyon.npy
# 8-bit kaybı: test setini PC'de TIDL emülasyonuyla çalıştır (gecikmesi kartı temsil etmez)
docker run --rm -u $(id -u):$(id -g) -v $PWD:/is gagahertz-tidl:11_00_06_00 \
    python3 src/degerlendir.py --test-seti test-seti --cikti /tmp/sonuc-tidl --saglayici tidl
```

Çıktı: `model/ogrenci-tidl/` (repoya girmez) ve `model/ogrenci-tidl.tar` (repoda; `kurulum.sh` açar).
Ayarlar: 8 bit, `accuracy_level` 1, 5 kalibrasyon yinelemesi, giriş float (dönüşüm C7x'te).
