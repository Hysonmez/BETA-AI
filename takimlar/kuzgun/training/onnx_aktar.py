#!/usr/bin/env python3
"""PyTorch ağırlıklarını TIDL uyumlu ONNX'e aktarır ve grafı denetler.

    python3 training/onnx_aktar.py --agirlik ckpt.pt --cikti model/sismonet.onnx
    python3 training/onnx_aktar.py --rastgele --cikti /tmp/deneme.onnx     # derleme denemesi için

Denetimler: yalnızca Conv/Relu/Add, sabit giriş boyutu [1,3,1,3000], opset 11, ONNX Runtime CPU çıktısının
PyTorch çıktısıyla aynı olması.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_tanimi import mac_sayisi, model_olustur  # noqa: E402

IZINLI_OPLAR = {"Conv", "Relu", "Add"}
OPSET = 11


def aktar(model: torch.nn.Module, cikti: Path) -> None:
    import onnx

    model = model.eval().katla()
    girdi = torch.randn(1, 3, 1, 3000)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, girdi, str(cikti), input_names=["ivme"], output_names=["logit"],
                      opset_version=OPSET, do_constant_folding=True, dynamic_axes=None)
    onnx.shape_inference.infer_shapes_path(str(cikti), str(cikti))
    m = onnx.load(str(cikti))
    onnx.checker.check_model(m)
    oplar = {n.op_type for n in m.graph.node}
    if not oplar <= IZINLI_OPLAR:
        raise SystemExit(f"TIDL için beklenmeyen operatörler: {sorted(oplar - IZINLI_OPLAR)}")
    print(f"ONNX: {cikti}  IR {m.ir_version}, opset {m.opset_import[0].version}, "
          f"{len(m.graph.node)} düğüm, operatörler {sorted(oplar)}")

    import onnxruntime as ort
    oturum = ort.InferenceSession(str(cikti), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        beklenen = model(girdi).numpy()
    gercek = oturum.run(None, {"ivme": girdi.numpy()})[0]
    fark = float(np.abs(beklenen - gercek).max())
    print(f"PyTorch / ORT-CPU en büyük fark: {fark:.2e}  çıktı {gercek.shape}")
    if fark > 1e-3:
        raise SystemExit("ONNX çıktısı PyTorch çıktısından farklı")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agirlik", help="eğitilmiş state_dict (.pt)")
    ap.add_argument("--rastgele", action="store_true", help="eğitilmemiş ağırlıklarla (yalnız derleme denemesi)")
    ap.add_argument("--varyant", choices=("tam", "genislemesiz", "bulanik"),
                    help="verilmezse eğitim dosyasındaki varyant, o da yoksa 'tam'")
    ap.add_argument("--cikti", required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    durum = torch.load(args.agirlik, map_location="cpu", weights_only=False) if args.agirlik else None
    kayitli = durum.get("varyant") if isinstance(durum, dict) else None
    if args.varyant and kayitli and args.varyant != kayitli:
        raise SystemExit(f"--varyant {args.varyant}, ama eğitim dosyası {kayitli} varyantıyla eğitilmiş")
    args.varyant = args.varyant or kayitli or "tam"
    model = model_olustur(args.varyant)
    if durum is not None:
        model.load_state_dict(durum.get("model", durum))
    elif args.rastgele:
        # BatchNorm istatistiklerini gerçekçi kılmak için birkaç ileri geçiş (eğitim kipinde)
        model.train()
        with torch.no_grad():
            for _ in range(20):
                model(torch.randn(8, 3, 1, 3000) * 1.5)
    else:
        raise SystemExit("--agirlik ya da --rastgele verin")
    print(f"Model: {args.varyant}, {sum(p.numel() for p in model.parameters())} parametre, "
          f"{mac_sayisi(model) / 1e6:.1f} M MAC")
    aktar(model, Path(args.cikti))
    return 0


if __name__ == "__main__":
    sys.exit(main())
