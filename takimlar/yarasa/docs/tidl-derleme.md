# TIDL derlemesi — 11_00_06_00 (AM67A)

Bu belge, `model/model.onnx` dosyasının kartın C7x/MMA hızlandırıcısı için nasıl
derlendiğini ve hangi sürümlerin eşleştiğini kaydeder. Jüri için model hazır
gelir (`model/artifacts/`); bu adımlar yalnızca modeli yeniden derlemek isteyen
içindir.

## Sürüm zinciri

| Bileşen | Sürüm |
|---|---|
| Derleyici | edgeai-tidl-tools **11_00_06_00** (commit `95ba2c7`) |
| Hedef | `SOC=am67a` (J722S ailesi) |
| C7x firmware | `11_00_00_00` |
| ONNX Runtime (host) | 1.15.0, `TIDLCompilationProvider` |
| Karttaki runtime | arm-tidl-j722s 11.0.0 / SDK 11_00_00 |

Sürüm kayması en sık hata kaynağıdır: `rel_11_00` dalı 11_00_08'e ilerlemiştir;
dal başını değil **tag**'i kullanın. 11_00_08 ile derlenen artefakt kartta
`Network version ... Expected version ...` hatası verir.

## Minimal ortam

Tam `setup.sh` (Docker, ARM GCC, C7000 CGT, osrt bağımlılıkları) gerekmedi.
Yalnızca şunlar yeterli:

```bash
# Python 3.10 (uv ile)
uv venv --python 3.10 wip/tidl/venv
source wip/tidl/venv/bin/activate
uv pip install numpy==1.23.0 onnx==1.14.0 protobuf==3.20.3
uv pip install onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
# tidl_tools.tar.gz -> tools/AM67A/tidl_tools
export TIDL_TOOLS_PATH="$PWD/wip/tidl/tools/AM67A/tidl_tools"
export SOC=am67a
export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH"
```

İndirilenler (REL=11_00_06_00 yolları):

| Dosya | Boyut | sha256 |
|---|---|---|
| `tidl_tools.tar.gz` | 30.381.563 B | `24506b955d2059ebf6890d3b8be507dc0f3e427d2f54a99ead6eab762386e318` |
| `onnxruntime_tidl-1.15.0-cp310…whl` | 7.562.184 B | `d96e1f8823cecf58444924103d98697d8d7df96007b604eb613f437e2d3b64ab` |

> **Arch Linux tuzağı:** TI tekerleğindeki `onnxruntime_pybind11_state.so`
> yürütülebilir GNU_STACK taşır; güncel glibc `dlopen`'u reddeder
> (`cannot enable executable stack`). Düzeltme:
> `patchelf --clear-execstack venv/lib/python3.10/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.so`.
> Ubuntu 22.04'te bu adım gerekmez.

## Derleme

`onnx.shape_inference.infer_shapes_path()` **zorunlu**: onsuz TIDL her düğümü
"Unknown input dimension" diye reddeder ve 0 düğümlü artefakt yazar.

```python
import json, onnx, onnxruntime as ort

onnx.shape_inference.infer_shapes_path("real.onnx", "real.onnx")  # şart
so = ort.SessionOptions()
so.log_severity_level = 2
opts = {
    "tidl_tools_path": TIDL_TOOLS_PATH,
    "artifacts_folder": "artifacts",
    "tensor_bits": 8,
    "debug_level": 1,
    "max_num_subgraphs": 16,
    "accuracy_level": 1,
    "advanced_options:calibration_frames": 48,
    "advanced_options:calibration_iterations": 10,
    "advanced_options:quantization_scale_type": 4,
    "advanced_options:add_data_convert_ops": 3,
    "advanced_options:c7x_firmware_version": "11_00_00_00",
}
sess = ort.InferenceSession("real.onnx",
    providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
    provider_options=[opts, {}], sess_options=so)
for i in range(48):
    sess.run(None, {"girdi": kalibrasyon[i:i+1]})   # (1,1,64,128) float32
del sess   # artefakt yazımı burada tamamlanır
```

Kalibrasyon, eğitim özniteliklerinden 48 gerçek kare ile yapıldı; her kare
eğitimdeki gibi ortalama/std ile normalize edildi. Test seti kalibrasyona
karıştırılmadı.

## Ölçülen sonuç

| Ölçüm | Değer |
|---|---|
| Derleme süresi | 30.7 s (48 kare, 10 iterasyon) |
| Alt grafik | 1 |
| Hızlandırıcıya atanan düğüm | **15 / 15** (`allowedNode.txt`) |
| ARM'e düşen düğüm | 0 |
| Dağıtılabilir artefakt | **1.752.965 B** |
| Toplam (debug `tempDir` dahil) | ~17 MB |

Dağıtılabilir dosyalar: `allowedNode.txt`, `onnxrtMetaData.txt`,
`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`. `tempDir/` yalnızca
derleme zamanı debug çıktısıdır, karta gitmez.

## Kartta yükleme

```bash
sudo su
source /opt/t3-edgeai-env       # TIDL_TOOLS_PATH ve kütüphane yolları
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
# TIDLExecutionProvider listede olmalı
```

`model.py` oturumu şu seçeneklerle açar:

```python
{"artifacts_folder": "<model dizini>/artifacts", "tensor_bits": 8,
 "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH")}
```

Derleme zamanı seçenekleri (`calibration_frames`, `quantization_scale_type`,
`c7x_firmware_version`) yüklemede tekrar okunmaz; yalnızca artefakt klasörü ve
`tensor_bits` anlamlıdır.

## Bilinen tuzaklar

- **Çoklu alt grafik / CPU'ya düşen düğüm:** düğümlerden biri TIDL'e
  atanamazsa grafik ikiye bölünür; bu durumda kalibrasyon sonrası
  `TIDL_runtimesPostProcessNet` içinde derleme **asılı kalabilir** (ölçüldü:
  3:42 ve 14+ dk, %100 CPU, çıktı yok). Kural: modeli tam eşlenecek şekilde
  tut; kısmi eşleme temiz bir geri düşüş değil.
- **Grafviz uyarısı:** sistemde `libcgraph.so.6` yoksa TIDL "Skipping Graph
  Visualization" der; derleme etkilenmez.
- **IR sürümü:** ONNX IR 8, opset 17. Karttaki onnxruntime 1.15 IR 10 okuyamaz.
- **Softmax:** modelin çıkışı logit; softmax CPU'da. `[1,4]` softmax TIDL'de
  CPU'ya düşer ve boşuna alt grafik böler.
- **Tıkanan TIDL IPC'si:** yarıda kesilen veya üst üste açılan TIDL oturumları
  C7x IPC kanallarını bırakabilir. 18 Aralık 2026'da `IPC: ERROR: Unable to
  create TX channels for CPU [c7x_2]` ve `APP: ERROR: IPC init failed` ile
  değerlendirme ilerlemedi; `remoteproc` çalışır görünse de kartın yeniden
  başlatılması sorunu çözdü. Aynı hatada önce kartı yeniden başlatın.


## Kart üzerinde doğrulama (18 Aralık 2026)

- Kart: T3 Gemstone O1, EdgeAI 11.0, C7x/MMA.
- Model: `model/model.onnx` (Faz3 CNN, 241.124 parametre).
- `olcum/calistir.py --takim yarasa` → `basarili`; `tidl_aktif=1`.
- 54 kliplik test setinde makro-F1 **0.9145** (51/54), doğruluk **0.9444**
  (CPU ile aynı).
- **20.69–20.84 klip/s**, ortalama **48.0–48.3 ms**, p95 **48.6–53.5 ms**
  (18 Aralık'taki iki koşu).
- Aynı set, CPU (`YARASA_CPU=1`): **2.97 klip/s**, **336.96 / 413.43 ms**.
  Hız kazancı **~7.0×**.
- Artefaktlar: tek alt grafik, 15/15 düğüm.

### Bu kartta karşılaşılan firmware uyumsuzluğu (12 Aralık 2026)

`t3-edgeai-firmware 11.0.1` ile `libti-vision-apps 11.0.0` birlikte TIDL
oturumunu TIOVX'te düşürdü:
`ownContextCreateCmdObj: context object descriptor allocation failed` ve
`Exceeded max object descriptors available`. Aynı hata önceden derlenmiş
`/opt/model_zoo` modelinde de görüldü; yani model/artefakt sorunu değildi.
C7x firmware symlink'leri imajın orijinal `.distrib` dosyalarına çevrilip
reboot edilince TIDL çalıştı:

```bash
cd /lib/firmware
sudo ln -sfn vision_apps_eaik/vx_app_rtos_linux_c7x_1.out.distrib j722s-c71_0-fw
sudo ln -sfn vision_apps_eaik/vx_app_rtos_linux_c7x_2.out.distrib j722s-c71_1-fw
sudo reboot
```

Referans imajda host kütüphanesi ve firmware sürümleri eşleşiyorsa bu adım
gerekmez; `model.py` TIDL açılamazsa CPU'ya düşer ve aynı sonucu verir.
