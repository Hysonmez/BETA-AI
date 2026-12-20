#!/usr/bin/env python3
"""
HATGOZ modelini AM67A icin TIDL ile derler.   x86 Linux'ta calisir.

Onceden:
    source ~/edgeai-tidl-tools/setup.sh        (ya da ortam degiskenleri elle)
    export SOC=am67a
    export TIDL_TOOLS_PATH=~/edgeai-tidl-tools/tools/AM67A/tidl_tools

Kullanim (artifacts_v2 bu ayarlarla uretildi):
    python3 derle.py --onnx model.onnx --kalibrasyon /yol/kareler --cikti artifacts

TI'nin onerdigi nicemleme (11_00_06_00 belgeleri):
    python3 derle.py --onnx model.onnx --kalibrasyon kalibrasyon_50 \
        --kare 50 --dongu 10 --olcek-tipi 4 --cikti artifacts_ti
  docs/tidl_fsg_quantization.md: quantization_scale_type 4 (asimetrik) destekleyen
  cihazlar icin onerilir; AM67A destekler.  accuracy_level 1 icin 50 ve uzeri kare
  "considerable accuracy boost" verir.  osrt_python/README.md: calibration_iterations
  icin "min 10 recommended".

ONEMLI: kalibrasyon kareleri egitim verisiyle AYNI dunyadan olmali
(su alti, bulanik, yesilimsi).  Parlak ve net goruntulerle kalibre
edersen TIDL yanlis sayi araliklari olcer ve model kartta sacmalar.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

# ---- veri.py ile BIREBIR AYNI olmak zorunda --------------------------------
GIRDI = 512
ORT = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
# ---------------------------------------------------------------------------

UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")


def on_isle(yol):
    im = Image.open(yol).convert("RGB").resize((GIRDI, GIRDI), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    g = (g - ORT) / STD
    return np.ascontiguousarray(g.transpose(2, 0, 1)[None], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--kalibrasyon", required=True, help="ornek goruntu klasoru")
    ap.add_argument("--cikti", default="artifacts")
    ap.add_argument("--kare", type=int, default=20, help="kalibrasyon kare sayisi")
    ap.add_argument("--dongu", type=int, default=5,
                    help="calibration_iterations; TI en az 10 onerir (varsayilani 50)")
    ap.add_argument("--olcek-tipi", type=int, default=0, choices=(0, 1, 4),
                    help="quantization_scale_type: 0 ikinin kuvveti olmayan simetrik, "
                         "1 ikinin kuvveti, 4 asimetrik kanal basina (TI onerisi)")
    ap.add_argument("--cekirdek", type=int, default=1, help="C7x cekirdek sayisi")
    ap.add_argument("--gecikme-modu", action="store_true",
                    help="inference_mode=2 (dusuk gecikme, cok cekirdek)")
    ap.add_argument("--ayrinti", type=int, default=1, help="debug_level")
    ap.add_argument("--firmware", default=None,
                    help="C7x firmware surumu, orn 11_00_00_00. Bos birakirsan "
                         "araclarin kendi varsayilani kullanilir; 11_00_06_00 "
                         "etiketinde zaten SDK 11.00 icin dogru olmasi beklenir. "
                         "Kart artifacts'i reddederse burayi acikca ver.")
    a = ap.parse_args()

    tidl = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl:
        sys.exit("TIDL_TOOLS_PATH tanimli degil. setup.sh'i source ettin mi?")
    print(f"TIDL_TOOLS_PATH = {tidl}")
    print(f"SOC             = {os.environ.get('SOC', '(tanimsiz)')}")

    import onnxruntime as ort
    saglayicilar = ort.get_available_providers()
    print(f"saglayicilar    = {saglayicilar}")
    if "TIDLCompilationProvider" not in saglayicilar:
        sys.exit("TIDLCompilationProvider yok. TI'in onnxruntime catalli surumu "
                 "kurulu degil; PyPI'deki duz onnxruntime bu saglayiciyi icermiyor.")

    kareler = []
    for u in UZANTILAR:
        kareler += glob.glob(os.path.join(a.kalibrasyon, u))
    kareler = sorted(kareler)[: a.kare]
    if not kareler:
        sys.exit(f"kalibrasyon goruntusu bulunamadi: {a.kalibrasyon}")
    print(f"kalibrasyon     = {len(kareler)} kare\n")

    os.makedirs(a.cikti, exist_ok=True)

    secenekler = {
        "tidl_tools_path": tidl,
        "artifacts_folder": os.path.abspath(a.cikti),
        "debug_level": a.ayrinti,
        "tensor_bits": 8,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(kareler),
        "advanced_options:calibration_iterations": a.dongu,
        "advanced_options:quantization_scale_type": a.olcek_tipi,
        "advanced_options:pre_batchnorm_fold": 1,
        # activation_clipping, weight_clipping, bias_calibration ve
        # channel_wise_quantization yalnizca accuracy_level = 9 iken kullanilir,
        # aksi halde TI araclari bunlari atar (osrt_python/README.md).  Bu yuzden
        # burada yazilmiyor; accuracy_level 1 bunlari kendi on ayariyla yapar.
        "advanced_options:add_data_convert_ops": 3,   # giris/cikis donusumu DSP'de
        "advanced_options:num_cores": a.cekirdek,
        "advanced_options:inference_mode": 2 if a.gecikme_modu else 0,
        "ti_internal_nc_flag": 1601,
    }
    if a.firmware:
        secenekler["advanced_options:c7x_firmware_version"] = a.firmware
    for k, v in secenekler.items():
        print(f"  {k} = {v}")
    if a.dongu < 10 or len(kareler) < 10:
        print("\n  NOT: TI en az 10 kare ve en az 10 kalibrasyon dongusu oneriyor.")

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3

    print("\nderleme basliyor, birkac dakika surebilir ...\n")
    t0 = time.time()
    oturum = ort.InferenceSession(
        a.onnx,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}],
        sess_options=so)

    ad = oturum.get_inputs()[0].name
    for i, y in enumerate(kareler, 1):
        oturum.run(None, {ad: on_isle(y)})
        print(f"  kalibrasyon {i}/{len(kareler)}  {os.path.basename(y)}")
    del oturum
    print(f"\nderleme bitti, {time.time() - t0:.1f} sn")

    # ------------------------------------------------------- sonuc denetimi
    aglar = sorted(glob.glob(os.path.join(a.cikti, "*tidl_net.bin")))
    print(f"\nuretilen subgraph sayisi: {len(aglar)}")
    for y in aglar:
        print(f"  {os.path.basename(y)}  {os.path.getsize(y)/1024:.0f} KB")

    izin = os.path.join(a.cikti, "allowedNode.txt")
    if os.path.exists(izin):
        n = sum(1 for _ in open(izin))
        print(f"allowedNode.txt: {n} dugum C7x'e devredildi")

    if len(aglar) == 1:
        print("\nTEK SUBGRAPH. Zincir saglam, karta tasiyabilirsin.")
    elif len(aglar) == 0:
        print("\nHIC SUBGRAPH URETILMEDI. Loga bak, derleme basarisiz.")
    else:
        print(f"\nDIKKAT: {len(aglar)} subgraph. Graf bolunmus, veri CPU'ya "
              f"gidip geliyor ve yavas calisacak. Karta tasimadan once bak.")

    # ------------------------------------------------------- derleme kaydi
    # README'deki ayarlar tahmin degil kayit olsun diye artifacts'in yanina yazilir.
    def surum():
        kok = os.path.abspath(os.path.join(tidl, "..", "..", ".."))
        try:
            return subprocess.run(["git", "-C", kok, "describe", "--tags", "--always"],
                                  capture_output=True, text=True, timeout=5).stdout.strip() or None
        except Exception:
            return None

    with open(a.onnx, "rb") as f:
        ozet = hashlib.sha256(f.read()).hexdigest()
    kayit = {
        "onnx": os.path.basename(a.onnx),
        "onnx_sha256": ozet,
        "edgeai_tidl_tools": surum(),
        "soc": os.environ.get("SOC"),
        "secenekler": {k: v for k, v in secenekler.items()
                       if k not in ("tidl_tools_path", "artifacts_folder")},
        "kalibrasyon_kareleri": [os.path.basename(y) for y in kareler],
        "subgraph_sayisi": len(aglar),
        "c7x_dugum_sayisi": n if os.path.exists(izin) else None,
        "derleme_sn": round(time.time() - t0, 1),
        "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(a.cikti, "hatgoz_derleme.json"), "w") as f:
        json.dump(kayit, f, indent=2, ensure_ascii=False)
    print(f"\nderleme kaydi: {a.cikti}/hatgoz_derleme.json")
    print(f"karta tasinacaklar: {a.onnx} VE {a.cikti}/ klasoru (tempDir haric)")


if __name__ == "__main__":
    main()
