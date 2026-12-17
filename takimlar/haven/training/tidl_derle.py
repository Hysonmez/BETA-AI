"""model.onnx dosyasını T3-GEM-O1 (AM67A) hızlandırıcısı için TIDL'e derler.

Kart kendi modelini derleyemez; bu betik x86 Ubuntu 22.04 (WSL2 veya Docker) üzerinde,
TI edgeai-tidl-tools 11_00_06_00 ortamında çalıştırılır. Kurulum: training/README.md.

Kartın C7x firmware'i 11_00_00_00 olduğu için derleme bu sürüme göre yapılır
(forum: 11_00_08_00 ile derlenen dosyalar kartta açılmıyor).

Kullanım:
    export TIDL_TOOLS_PATH=<edgeai-tidl-tools>/tidl_tools
    python3 training/tidl_derle.py --onnx model/model.onnx --kalibrasyon <klasor> --cikti model/artifacts
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
from pathlib import Path

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
from onisleme import goruntu_oku, tensore_cevir  # noqa: E402

BEKLENEN_BASLIK = 0x20250429  # karttaki firmware ile uyumlu tidl_net.bin başlığı


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, default=KLASOR / "model" / "model.onnx")
    p.add_argument("--kalibrasyon", type=Path, default=None, help="kalibrasyon görüntüleri klasörü")
    p.add_argument("--bolumler", type=Path, default=None,
                   help="klasör yerine: bolumler.csv'deki eğitim görüntülerinden rastgele seç")
    p.add_argument("--cikti", type=Path, default=KLASOR / "model" / "artifacts")
    p.add_argument("--kare", type=int, default=50, help="kalibrasyon karesi sayısı")
    p.add_argument("--bit", type=int, default=8, choices=[8, 16])
    args = p.parse_args()

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar:
        sys.exit("HATA: TIDL_TOOLS_PATH tanımlı değil (training/README.md'ye bakın).")

    import onnxruntime as ort

    if args.cikti.exists():
        shutil.rmtree(args.cikti)
    args.cikti.mkdir(parents=True)
    if args.kalibrasyon:
        goruntuler = sorted(q for q in args.kalibrasyon.iterdir() if q.suffix.lower() in {".jpg", ".png"})
    elif args.bolumler:
        import csv
        import random

        with open(args.bolumler, encoding="utf-8", newline="") as f:
            yollar = [r["yol"] for r in csv.DictReader(f) if r["bolum"] == "egitim"]
        def linux_yolu(y: str) -> str:  # WSL'de çalışırken C:\... yollarını /mnt/c/... yap
            if os.name != "nt" and len(y) > 2 and y[1] == ":":
                return f"/mnt/{y[0].lower()}/" + y[3:].replace("\\", "/")
            return y

        secim = random.Random(1).sample(yollar, min(args.kare, len(yollar)))
        goruntuler = [Path(linux_yolu(y)) for y in secim]
    else:
        sys.exit("HATA: --kalibrasyon ya da --bolumler verin.")
    goruntuler = goruntuler[: args.kare]

    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(args.cikti),
        "tensor_bits": args.bit,
        "accuracy_level": 1,
        "debug_level": 1,
        "advanced_options:calibration_frames": len(goruntuler),
        "advanced_options:calibration_iterations": 5,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }
    oturum = ort.InferenceSession(
        str(args.onnx),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}],
        sess_options=ort.SessionOptions(),
    )
    giris = oturum.get_inputs()[0].name
    for yol in goruntuler:  # kalibrasyon: her kare bir kez modelden geçirilir
        oturum.run(None, {giris: tensore_cevir(goruntu_oku(yol))})
    del oturum

    binler = sorted(args.cikti.glob("*tidl_net.bin"))
    if not binler:
        sys.exit("HATA: tidl_net.bin üretilmedi; derleme günlüğüne bakın.")
    for b in binler:
        baslik = struct.unpack("<I", b.read_bytes()[:4])[0]
        durum = "UYUMLU" if baslik == BEKLENEN_BASLIK else "UYUMSUZ olabilir!"
        print(f"{b.name}: başlık {hex(baslik)} -> {durum}")
    izinli = args.cikti / "allowedNode.txt"
    if izinli.exists():
        print(f"Hızlandırıcıya atanan düğüm bilgisi: {izinli} (README'deki TIDL/CPU tablosu için)")
    print(f"Alt grafik sayısı: {len(binler)} (1 ise modelin tamamı hızlandırıcıda)")


if __name__ == "__main__":
    main()
