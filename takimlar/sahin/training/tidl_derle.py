"""XFeat ONNX modelini O1 kartinin hizlandiricisina (C7x, TIDL 11_00_06_00) derler.

Ayar (kalibrasyon) verisi: HARITA yilinin (2021) 0,5 m/px gri parcalari. Sinav kareleri baska yillardan
(2018/2024) uretildigi icin ayar verisi sinava sizmaz.

Calistirma (Python 3.10 ortami, ortam degiskenleri ONCEDEN):
  export TIDL_TOOLS_PATH=$PWD/harici/tidl/am67a/tidl_tools LD_LIBRARY_PATH=$PWD/harici/tidl/am67a/tidl_tools SOC=am67a
  .venv-tidl/bin/python deney/tidl_derle.py --model model/xfeat_640x640.onnx --cikti model/tidl_xfeat_640x640
"""
import argparse, os, pathlib, shutil, sys, time
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
KOK = pathlib.Path(__file__).resolve().parent.parent


def ayar_kareleri(n, H, W, yil="2021", tohum=7):
    yol = KOK / "veri/harita" / f"swissimage_{yil}_x2595-2596_y1196-1197_0.25m.jpg"
    im = Image.open(yol).convert("L")
    im = im.resize((im.width // 2, im.height // 2), Image.BOX)  # 0,25 -> 0,5 m/px (karttaki harita cozunurlugu)
    a = np.asarray(im, dtype=np.float32)
    rng = np.random.default_rng(tohum)
    kareler = []
    for _ in range(n):
        y = rng.integers(0, a.shape[0] - H); x = rng.integers(0, a.shape[1] - W)
        p = a[y:y + H, x:x + W]
        p = (p - p.mean()) / np.sqrt(p.var() + 1e-5)  # agdan cikarilan InstanceNorm (CPU on-islemesi)
        kareler.append(p[None, None].astype(np.float32))
    return kareler


def main():
    an = argparse.ArgumentParser()
    an.add_argument("--model", default=str(KOK / "model/xfeat_640x640.onnx"))
    an.add_argument("--cikti", default=str(KOK / "model/tidl_xfeat_640x640"))
    an.add_argument("--ayar-kare", type=int, default=16)
    an.add_argument("--ayar-tur", type=int, default=5)
    an.add_argument("--bit", type=int, default=8)
    an.add_argument("--katman16", default="",
                    help="yalniz bu katmanlarin ciktisi 16 bit (virgulle, ONNX cikti adlari; ornek: tanimlar,nokta_logit)")
    a = an.parse_args()

    tt = os.environ.get("TIDL_TOOLS_PATH")
    if not tt or tt not in os.environ.get("LD_LIBRARY_PATH", ""):
        sys.exit("HATA: TIDL_TOOLS_PATH ve LD_LIBRARY_PATH python baslamadan once ayarlanmali (dosya basindaki ornege bak)")
    import onnx, onnxruntime as rt
    # TIDL her katmanin giris boyutunu dosyada hazir ister; yoksa "Unknown input dimension" deyip
    # BUTUN agi CPU'ya birakir (14.12'de ilk denemede boyle oldu). TI'nin ornekleri de bunu yapiyor.
    sekilli = pathlib.Path(a.model).with_suffix(".sekilli.onnx")
    onnx.shape_inference.infer_shapes_path(a.model, str(sekilli))
    a.model = str(sekilli)
    m = onnx.load(a.model)
    giris = m.graph.input[0]
    _, _, H, W = [d.dim_value for d in giris.type.tensor_type.shape.dim]
    print(f"model {a.model}: giris {giris.name} 1x1x{H}x{W}", flush=True)

    cikti = pathlib.Path(a.cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    cikti.mkdir(parents=True)
    secenek = {
        "tidl_tools_path": tt,
        "artifacts_folder": str(cikti),
        "tensor_bits": a.bit,
        "debug_level": 1,
        "max_num_subgraphs": 16,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": a.ayar_kare,
        "advanced_options:calibration_iterations": a.ayar_tur,
        "advanced_options:add_data_convert_ops": 3,
        # forum konu 1068: kartin C7x yazilimi 11_00_00_00 ile uyumlu derleme sart
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }
    if a.katman16:
        # TIDL karma hassasiyet (docs/tidl_fsg_quantization.md C.1): agin geri kalani 8 bit kalir
        secenek["advanced_options:output_feature_16bit_names_list"] = a.katman16
    print("secenekler:", {k: v for k, v in secenek.items() if k != "tidl_tools_path"}, flush=True)
    so = rt.SessionOptions()
    t0 = time.time()
    s = rt.InferenceSession(a.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                            provider_options=[secenek, {}], sess_options=so)
    kareler = ayar_kareleri(a.ayar_kare, H, W)
    for i, k in enumerate(kareler):
        s.run(None, {giris.name: k})
        print(f"ayar karesi {i + 1}/{len(kareler)}", flush=True)
    del s
    print(f"DERLEME BITTI: {time.time() - t0:.0f} sn -> {cikti}", flush=True)

    binler = sorted(cikti.rglob("*_tidl_net.bin"))
    if not binler:
        print("UYARI: *_tidl_net.bin uretilmedi -> ag hizlandiriciya GITMEDI (tamami CPU'da kalir)")
    for b in binler:
        ilk = int.from_bytes(b.read_bytes()[:4], "little")
        print(f"{b.relative_to(cikti)}: ilk 4 bayt 0x{ilk:08x} (kartta acilmasi icin 0x20250429 beklenir)")
    izin = cikti / "allowedNode.txt"
    if izin.exists():
        print("allowedNode.txt:", izin.read_text().split()[:1], "dugum hizlandiricida")


if __name__ == "__main__":
    main()
