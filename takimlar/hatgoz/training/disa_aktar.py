#!/usr/bin/env python3
"""
Egitilmis modeli TIDL'in kabul edecegi bicimde ONNX'e aktarir ve dogrular.

Kurallar:
  - Girdi boyutu SABIT (1,3,512,512).  dynamic_axes YOK, TIDL kabul etmiyor.
  - Cikti HAM LOGIT.  argmax / softmax grafa girmiyor, o dugumler
    grafi bolebiliyor; sinifa cevirmeyi Python tarafinda yap.
  - Disa aktarim sonrasi graftaki TUM islem turleri listeleniyor.
    Listede beklenmedik bir sey varsa (ConvTranspose, DepthToSpace,
    Resize disinda bir yukseltici) TIDL'da subgraph bolunmesi olur.

Ornek:
    python3 disa_aktar.py --ckpt calismalar/augmentasyonlu/en_iyi.pt
"""
import argparse, collections, os
import numpy as np
import torch

from model import model_kur
from veri import GIRDI

# TIDL'da sorun cikarabilecek islemler
SUPHELI = {"ConvTranspose", "DepthToSpace", "SpaceToDepth", "GridSample",
           "Upsample", "NonMaxSuppression", "TopK", "ScatterND",
           "Einsum", "LSTM", "GRU"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="egitilmis agirliklar; --rastgele ile gerekmez")
    ap.add_argument("--rastgele", action="store_true",
                    help="egitimsiz model aktar, SADECE derleme zincirini sinamak icin")
    ap.add_argument("--cikti-adimi", type=int, default=16, choices=(16, 32))
    ap.add_argument("--cikti", default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--boyut", type=int, default=GIRDI)
    a = ap.parse_args()

    if a.rastgele:
        os_adim = a.cikti_adimi
        model = model_kur(2, os_adim, on_egitimli=False).eval()
        print(f"EGITIMSIZ model aktariliyor (cikti_adimi={os_adim}).")
        print("Bu dosya yalnizca TIDL derleme zincirini sinamak icindir.")
        print("Graf yapisi egitilmis modelle AYNIDIR, sadece agirliklar rastgele.")
        varsayilan = "model_rastgele.onnx"
    else:
        if not a.ckpt:
            raise SystemExit("--ckpt ver ya da --rastgele kullan")
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        os_adim = ck.get("cikti_adimi", 16)
        model = model_kur(2, os_adim, on_egitimli=False)
        model.load_state_dict(ck["model"])
        model.eval()
        print(f"yuklendi: {a.ckpt}  (cikti_adimi={os_adim}, "
              f"val_iou={ck.get('val_iou', float('nan')):.4f})")
        varsayilan = os.path.join(os.path.dirname(a.ckpt) or ".", "model.onnx")

    hedef = a.cikti or varsayilan
    ornek = torch.randn(1, 3, a.boyut, a.boyut)

    torch.onnx.export(
        model, ornek, hedef,
        input_names=["input"], output_names=["output"],
        opset_version=a.opset,
        do_constant_folding=True,
        dynamic_axes=None,                 # SABIT bicim, TIDL sarti
    )
    # --- TIDL uyumu: tek dosya + IR 9 -------------------------------------
    # PyTorch buyuk modelleri .onnx + .onnx.data diye ikiye bolebiliyor ve
    # TI'in onnxruntime catali en fazla IR 9 okuyor.  Ikisini de duzeltiyoruz.
    import onnx as _onnx
    _m = _onnx.load(hedef)                       # varsa dis veriyi de yukler
    _eski_ir = _m.ir_version
    if _m.ir_version > 9:
        _m.ir_version = 9
    _onnx.save(_m, hedef, save_as_external_data=False)
    for _yan in (hedef + ".data", os.path.splitext(hedef)[0] + ".data"):
        if os.path.exists(_yan):
            os.remove(_yan)
    print(f"yazildi: {hedef}  (opset {a.opset}, ir_version {_eski_ir} -> "
          f"{_m.ir_version}, tek dosya {os.path.getsize(hedef)/1048576:.1f} MB)")

    # ---------------------------------------------------------- graf denetimi
    import onnx
    g = onnx.load(hedef)
    onnx.checker.check_model(g)
    sayac = collections.Counter(n.op_type for n in g.graph.node)
    print(f"\ngraf: {sum(sayac.values())} dugum, {len(sayac)} farkli islem turu")
    for op, n in sayac.most_common():
        isaret = "  <-- TIDL'da sorun cikarabilir" if op in SUPHELI else ""
        print(f"  {op:22s} {n:4d}{isaret}")

    bulunan = SUPHELI & set(sayac)
    if bulunan:
        print(f"\nDIKKAT: {sorted(bulunan)} graftadir, subgraph bolunebilir.")
    else:
        print("\nSupheli islem yok. Tek subgraph bekleniyor.")

    # giris/cikis bicimi
    for d, ad in ((g.graph.input, "girdi"), (g.graph.output, "cikti")):
        for t in d:
            bicim = [x.dim_value if x.dim_value else x.dim_param
                     for x in t.type.tensor_type.shape.dim]
            print(f"{ad}: {t.name} {bicim}")
            if any(isinstance(x, str) or x == 0 for x in bicim):
                print("   DIKKAT: dinamik boyut var, TIDL reddeder")

    # ------------------------------------------------------- sayisal dogrulama
    import onnxruntime as ort
    s = ort.InferenceSession(hedef, providers=["CPUExecutionProvider"])
    o_ort = s.run(None, {"input": ornek.numpy()})[0]
    with torch.no_grad():
        o_torch = model(ornek).numpy()
    fark = float(np.abs(o_ort - o_torch).max())
    print(f"\ntorch ile onnxruntime arasindaki en buyuk fark: {fark:.2e}")
    print("saglam" if fark < 1e-3 else "DIKKAT: fark buyuk, disa aktarimi incele")


if __name__ == "__main__":
    main()
