# training/

Eğitim kartta yapılmaz. Adımlar sırasıyla, takım klasöründen (`takimlar/haven/`) çalıştırılır.
Eğitim verisi bu klasöre ve repoya konmaz; `--cikti` için repo DIŞINDA bir klasör kullanın.

## 0. Ortam (bilgisayarda)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # GPU yoksa
pip install numpy pillow onnx onnxruntime onnxscript
```

## 1. Veri hazırlama

```bash
python training/veri_hazirla.py --kaynak "C:/veri/deepsolareye" --cikti "C:/veri/haven-calisma"
```

Günlerin listesini ve otomatik seçilen test/doğrulama günlerini yazdırır. İsterseniz
`--test-gunleri 2017-06-29 2017-06-30 --val-gunleri 2017-06-20` ile elle seçin.
`test-seti/` klasörünü doldurur; `C:/veri/haven-calisma/demo/` canlı demo karelerini içerir.

## 2. Klasik yöntem (karşılaştırma)

```bash
python training/baseline.py --bolumler "C:/veri/haven-calisma/bolumler.csv" --cikti "C:/veri/haven-calisma/baseline.json"
```

## 3. Eğitim ve ONNX

```bash
python training/egit.py --bolumler "C:/veri/haven-calisma/bolumler.csv" --cikti "C:/veri/haven-calisma/egitim" --isci 0
```

- GPU yoksa hız için: `--adim 6 --epok 5`. GPU'lu bir bilgisayar ya da Colab'da varsayılanlar (`--adim 3 --epok 8`).
- Çıktı: `egitim/model.onnx`, `egitim/kalibrasyon/`, `egitim/egitim_ozeti.json`.
- `model.onnx` dosyasını `model/` klasörüne kopyalayın.

## 3b. Dağılım dışı tespit (desteklenmeyen görüntüler)

```bash
python training/dagilim_disi.py --bolumler "C:/veri/haven-calisma/bolumler.csv"
```

`model/model.onnx` (iki çıktılı) ile benzerlik bankasını ve eşiği üretir (`model/dagilim.npz`).
Eğitimden sonra ilk kez çalıştırılıyorsa `--agirlik <egitim>/en_iyi.pt` ekleyin.

## 4. TIDL derlemesi (x86 Ubuntu 22.04: WSL2 veya Docker)

Kart kendi modelini derleyemez. Windows'ta WSL2 + Ubuntu 22.04 içinde:

```bash
git clone -b 11_00_06_00 https://github.com/TexasInstruments/edgeai-tidl-tools.git
cd edgeai-tidl-tools
export SOC=am67a
source ./setup.sh            # TIDL araçlarını ve Python paketlerini kurar (TI README'sine bakın)
export TIDL_TOOLS_PATH=$(pwd)/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH

cd <repo>/takimlar/haven
python3 training/tidl_derle.py --onnx model/model.onnx \
    --bolumler /mnt/c/veri/haven-calisma/bolumler.csv --cikti model/artifacts
```

Betik, `tidl_net.bin` başlığının karttaki firmware ile uyumlu olduğunu (`0x20250429`) kontrol eder.
`11_00_08_00` ile derlemeyin; kartta açılmıyor.
