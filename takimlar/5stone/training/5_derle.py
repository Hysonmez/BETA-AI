"""ONNX modelini T3 Gemstone O1 (AM67A) hızlandırıcısı için derler. Yalnızca x86 Ubuntu 22.04 / Python 3.10'da çalışır.
Ortamı derle_kur.sh kurar. Sürüm: edgeai-tidl-tools 11_00_06_00 (TI uyumluluk tablosu: AM67A, SDK 11.0)."""
import argparse, os, shutil, tempfile
from pathlib import Path
import onnxruntime as ort
from ortak import oku, on_isle

a = argparse.ArgumentParser()
a.add_argument("--model", required=True, help="model.onnx")
a.add_argument("--veri", required=True, help="kalibrasyon görüntüleri (eğitim bölümünden; test seti KULLANILMAZ)")
a.add_argument("--cikti", required=True, help="derlenmiş dosyaların klasörü, ör. model/artifacts")
a.add_argument("--kare", type=int, default=20, help="kalibrasyon görüntüsü sayısı (TI önerisi: en az 10)")
a.add_argument("--tur", type=int, default=20, help="kalibrasyon turu (TI önerisi: en az 10)")
a.add_argument("--bit", type=int, default=16, choices=(8, 16),
               help="16: doğruluk korunur; 8: daha küçük, doğruluk biraz düşer")
a.add_argument("--ayar", action="append", default=[], metavar="AD=DEGER", help="ek TIDL derleme ayarı; verilen değer varsayılanı ezer")
a = a.parse_args()

if "TIDLCompilationProvider" not in ort.get_available_providers():
    raise SystemExit("TIDL derleyicisi yok: önce derle_kur.sh çalıştırılmalı")
araclar = os.environ.get("TIDL_TOOLS_PATH")
if not araclar or not Path(araclar).is_dir():
    raise SystemExit("TIDL_TOOLS_PATH tanımlı değil ya da klasör yok")
cikti = Path(a.cikti)
if cikti.exists() and any(cikti.iterdir()):
    raise SystemExit(f"{cikti} dolu; üzerine yazılmadı. Eski derlemeyi taşıyıp yeniden deneyin")
tumu = sorted(p for p in Path(a.veri).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
if len(tumu) < a.kare:
    raise SystemExit(f"{a.veri} içinde {a.kare} görüntü yok (bulunan: {len(tumu)})")
secilen = [tumu[i * len(tumu) // a.kare] for i in range(a.kare)]  # bütün uçuşlara yayılır

with tempfile.TemporaryDirectory() as gecici:
    ayar = {"tidl_tools_path": araclar, "artifacts_folder": gecici, "platform": "J7", "version": "7.2",
            "tensor_bits": a.bit, "debug_level": 0, "max_num_subgraphs": 16, "accuracy_level": 1,
            "advanced_options:calibration_frames": a.kare, "advanced_options:calibration_iterations": a.tur,
            "advanced_options:c7x_firmware_version": "11_00_00_00"}
    if a.bit == 8:
        # 11_00_06_00 sürümünde ArgMax 8 bitte hızlandırıcıya verilince derleyici sonsuz döngüye giriyor
        # (TIDL_convert8bitLayersTo16Bit); ArgMax CPU'da kalınca derleme bitiyor.
        ayar["deny_list:layer_type"] = "ArgMax"
    for s in a.ayar:
        ad, deger = s.split("=", 1)
        ayar[ad] = int(deger) if deger.lstrip("-").isdigit() else deger
    oturum = ort.InferenceSession(a.model, ort.SessionOptions(), provider_options=[ayar, {}],
                                  providers=["TIDLCompilationProvider", "CPUExecutionProvider"])
    giris = oturum.get_inputs()[0].name
    for i, p in enumerate(secilen, 1):
        print(f"kalibrasyon {i}/{a.kare}: {p.name}", flush=True)
        oturum.run(None, {giris: on_isle(oku(p))})
    del oturum
    if not list(Path(gecici).glob("*tidl_net.bin")):
        raise SystemExit("Derleme bitmedi: *tidl_net.bin oluşmadı. Yukarıdaki TIDL iletilerine bakın")
    shutil.copytree(gecici, cikti, dirs_exist_ok=True)

print("Derlendi:", cikti)
for p in sorted(cikti.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(cikti)}  {p.stat().st_size / 1e6:.2f} MB")
