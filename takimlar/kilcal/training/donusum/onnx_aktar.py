"""Eğitilmiş EfficientAD-S'yi kart için tek ONNX'e aktarır ve işlem türlerini denetler.

Giriş: "goruntu" float32 1x3x256x256, RGB, 0..255 (normalizasyon ağın içinde ya da --normalize-disarda ile
TIDL input_mean/input_scale'e bırakılır). Batch=1, statik boyut, opset 11 (varsayılan; 11-13 arası).

    python onnx_aktar.py --model ../egitim/ciktilar/pcb1/efficientad_s.pth --cikti model/efficientad_s.onnx
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "egitim"))
from modeller import GIRIS, KANAL, Birlesik, Otokodlayici, pdn_kucuk  # noqa: E402

# TIDL'in (edgeai-tidl-tools docs/operators.md) hızlandırdığı ve bizim beklediğimiz işlemler
BEKLENEN = {"Conv", "Relu", "AveragePool", "Resize", "Mul", "Add", "Sub", "Slice", "Constant"}


def yukle(yol: Path, cikis: str, normalize_icerde: bool) -> Birlesik:
    k = torch.load(yol, map_location="cpu")
    dolgu = k["dolgu"]
    t = pdn_kucuk(KANAL, dolgu); t.load_state_dict(k["ogretmen"])
    s = pdn_kucuk(2 * KANAL, dolgu); s.load_state_dict(k["ogrenci"])
    if k["ae"] is None:
        raise SystemExit("otokodlayıcısız model (ablasyon a) için birleşik çıkış henüz yazılmadı")
    a = Otokodlayici(KANAL, dolgu); a.load_state_dict(k["ae"])
    return Birlesik(t, s, a, k["ogr_ort"], k["ogr_std"], k["nicel"], cikis, normalize_icerde).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--opset", type=int, default=11, choices=[11, 12, 13])
    p.add_argument("--cikis", default="haritalar", choices=["haritalar", "ozellikler"])
    p.add_argument("--normalize-disarda", action="store_true",
                   help="ImageNet normalizasyonunu ağdan çıkar (TIDL input_mean/input_scale ile yapılır)")
    o = p.parse_args()
    m = yukle(o.model, o.cikis, not o.normalize_disarda)
    x = torch.rand(1, 3, GIRIS, GIRIS) * 255
    adlar = ["harita", "harita_st", "harita_ae"] if o.cikis == "haritalar" else ["ogretmen", "ogrenci", "ae"]
    o.cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, x, str(o.cikti), opset_version=o.opset, input_names=["goruntu"], output_names=adlar,
                      do_constant_folding=True, dynamo=False)

    import numpy as np
    import onnx
    import onnxruntime as ort
    g = onnx.load(str(o.cikti))
    onnx.checker.check_model(g)
    sayim = collections.Counter(n.op_type for n in g.graph.node)
    print("işlemler:", dict(sayim))
    beklenmeyen = set(sayim) - BEKLENEN
    if beklenmeyen:
        print("UYARI: TIDL'de CPU'ya düşebilecek işlemler:", beklenmeyen)
    for n in g.graph.node:
        if n.op_type == "Resize":
            print("Resize:", n.name, [a.name for a in n.attribute])
    oturum = ort.InferenceSession(str(o.cikti), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        beklenen = [t.numpy() for t in m(x)]
    gelen = oturum.run(None, {"goruntu": x.numpy()})
    for ad, b, gl in zip(adlar, beklenen, gelen):
        print(f"{ad}: {gl.shape}, en büyük fark PyTorch-ORT {np.abs(b - gl).max():.2e}")
    if o.cikis == "ozellikler":
        # fark/kare/kanal ortalaması CPU'da yapılır; quantile normalizasyon sabitleri yan dosyaya yazılır
        import json
        yan = {"cikis": "ozellikler", "kanal": KANAL,
               **{k: float(getattr(m, k)) for k in ("st_a", "st_b", "ae_a", "ae_b")}}
        o.cikti.with_suffix(".json").write_text(json.dumps(yan, indent=1), encoding="utf-8")
        print("yan dosya:", o.cikti.with_suffix(".json"))


if __name__ == "__main__":
    main()
