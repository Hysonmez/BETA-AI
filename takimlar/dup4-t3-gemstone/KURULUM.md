# Kurulum

Takım klasörü: `takimlar/dup4-t3-gemstone`.

Jüri sözdizimi Python 3.10'dur. Yerel geliştirmede `py -3` veya izole `py -3.10` kullanılabilir.

## Kurulum

```bash
python3 -m pip install -r requirements.txt
```

Windows:

```bash
py -3.10 -m pip install -r requirements.txt
```

`requirements.txt` NumPy, OpenCV headless, jsonschema ve x86/Windows için ONNX Runtime kurar. aarch64 O1 üzerinde pip `onnxruntime` ve NumPy kurulmaz; kartın `onnxruntime-tidl` 1.15 ve NumPy 1.26.4 paketleri kullanılır. NumPy 2, NumPy 1.x ile derlenmiş TI ONNX Runtime'ı açılamaz hale getirir. Eğitim paketleri `training/v19/requirements.txt` ve `requirements-egitim.txt` içindedir ve jüri kurulumu onları kurmaz. Eğitim kişisel bilgisayarda yapılır. Kart kurulumu çıkarım içindir.

## Yerel denetim

```bash
python3 tests/test_contracts.py
python3 tests/test_decision.py
python3 tests/test_gozlem_talebi.py
```

Bütün testler tek tek çalıştırılır. Tek pytest toplaması kullanılmaz.

## Çalıştırma

Operatör ekranı V21 seçimini kullanır:

```bash
python3 src/ui_server.py --kayit kayitlar --port 8765
```

Adres `http://127.0.0.1:8765/ui/index.html` olur. Sunucu yalnız yerel adresi dinler.

## Demo

Pul demonstrasyonu V20 CPU kullanır ve sentetiktir:

```bash
python3 src/ui_server.py --kayit kayitlar/ui-canli --port 8791
```

Adres `http://127.0.0.1:8791/ui/demo.html` olur.

## Değerlendirme

Jüri modeli `model/v19_best.onnx` dosyasıdır. `degerlendir.sh` bu dosyayı çağırır. V21 ürün modeli jüri sonucunun yerine geçmez.

```bash
python3 src/degerlendir.py --test-seti test-seti --model model/v19_best.onnx --sonuc sonuc.json
```

`calistir_v13.py` için `--test-seti` ve `--cikti` gerekir:

```bash
python3 src/evaluation/calistir_v13.py --test-seti test-seti --cikti <klasör>
```

Repo kökünden jüri komutu:

```bash
sudo python3 olcum/calistir.py --takim dup4-t3-gemstone
```

## Model seçimi

`configs/gelistirme_model.json` aktif değeri `v21`dir. V19 dosyaları ve O1 arşivleri yerinde durur. Pul demonstrasyonu V20 CPU dosyasına sabitlenmiştir.
