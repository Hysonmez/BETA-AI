"""Eğitilmiş bir modeli kart (AM67A/TIDL) derlemesine hazırlar.

1. egitim/cikti/<ad>/en_iyi.pth -> sigmoid'siz 9 çıkışlı ONNX (çıkışta sigmoid TIDL kalibrasyonunu kilitliyor;
   sigmoid kartta CPU'da uygulanır), onnxsim ile sadeleştirilir, CPU'da eşdeğerliği denetlenir.
2. tidl-derleme/modeller/<ad>_640_ayri_logit.onnx olarak kopyalanır.
3. İş akışı matrisi bu modeller için 16 bit derleme olarak yeniden yazılır (8 bit gövdede tespit kaybettiriyor,
   22.11.2026: 18 tespitin 10'u; 16 bit 18/18).

Kullanım: .venv/bin/python araclar/kart_icin_hazirla.py hepsi_v1 [başka_model ...]
Sonra: cd tidl-derleme && git add -A && git commit && git push  (iş akışı push ile tetiklenir)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt
import torch
from onnxsim import simplify

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "egitim"))
from model import onnx_disa_aktar_ayri, model_agirliktan, yolox_lite, yolox_nano_lite  # noqa: E402

TIDL = KOK / "tidl-derleme"


def hazirla(ad: str) -> str:
    m = model_agirliktan(torch.load(KOK / "egitim/cikti" / ad / "en_iyi.pth", map_location="cpu",
                                 weights_only=False)["model"])
    m.eval()
    hedef = TIDL / "modeller" / f"{ad}_640_ayri_logit.onnx"
    onnx_disa_aktar_ayri(m, hedef, 640, sigmoid=False)
    sade, ok = simplify(onnx.load(str(hedef)))
    assert ok, "onnxsim doğrulayamadı"
    onnx.save(sade, str(hedef))
    m.head.decode_in_inference = False
    x = torch.rand(1, 3, 640, 640) * 255
    with torch.no_grad():
        ref = m(x)[0].numpy()
    o = rt.InferenceSession(str(hedef), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})
    sig = lambda t: 1 / (1 + np.exp(-t))  # noqa: E731
    p = [np.concatenate([o[i], sig(o[i + 1]), sig(o[i + 2])], 1).reshape(1, 6, -1).transpose(0, 2, 1)[0]
         for i in range(0, 9, 3)]
    fark = float(np.abs(np.concatenate(p) - ref).max())
    assert fark < 1e-3, f"eşdeğerlik bozuk: {fark}"
    print(f"{ad}: {hedef.relative_to(KOK)} (PyTorch ile en büyük fark {fark:.1e})")
    return hedef.name


def matris_yaz(modeller: list[str]):
    yol = TIDL / ".github/workflows/derle-ozel.yml"
    s = yol.read_text()
    girdiler = "".join(f'          - ad: {Path(m).stem}\n            model: {m}\n            bits: "16"\n'
                       f'            cikis16: ""\n' for m in modeller)
    s = re.sub(r"(        include:\n)(?:          - .*\n(?:            .*\n)*)+", lambda k: k.group(1) + girdiler, s)
    yol.write_text(s)


if __name__ == "__main__":
    adlar = sys.argv[1:]
    if not adlar:
        sys.exit(__doc__)
    for eski in (TIDL / "modeller").glob("*.onnx"):
        eski.unlink()
    matris_yaz([hazirla(a) for a in adlar])
