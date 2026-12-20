"""KulakNöbet CNN (docs/04) + ONNX export rules for TIDL (opset 13, static 1x1x96x64, no Softmax)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

GIRIS_ADI = "giris"
CIKIS_ADI = "logit"
GIRIS_SEKLI = (1, 1, 96, 64)


def _asama(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
    )


class KulakNobetCNN(nn.Module):
    """4 stages x [Conv3x3-BN-ReLU]x2 + MaxPool2x2 -> GAP -> Dropout -> Linear(2). Default ~1.17 M params."""

    def __init__(self, kanallar=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        katmanlar, c = [], 1
        for k in kanallar:
            katmanlar.append(_asama(c, k))
            c = k
        self.govde = nn.Sequential(*katmanlar)
        self.gap = nn.AdaptiveAvgPool2d(1)          # exports as GlobalAveragePool
        self.dropout = nn.Dropout(dropout)          # identity in eval/export
        self.cikis = nn.Linear(c, 2)                # exports as Gemm (transA=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gap(self.govde(x))
        x = torch.flatten(x, 1)                     # Flatten node, not Shape/Gather/Reshape
        return self.cikis(self.dropout(x))


def kucuk_model() -> KulakNobetCNN:
    """Ablation variant (16/32/64/128)."""
    return KulakNobetCNN((16, 32, 64, 128))


def parametre_sayisi(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def onnx_aktar(model: nn.Module, yol: str | Path, sadelestir: bool = True, meta: dict | None = None) -> Path:
    """Export for TIDL: eval mode, opset 13, static shape, legacy (TorchScript) exporter, then onnxsim."""
    import onnx
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    ornek = torch.zeros(GIRIS_SEKLI, dtype=torch.float32)
    secenekler = dict(input_names=[GIRIS_ADI], output_names=[CIKIS_ADI], opset_version=13,
                      do_constant_folding=True, dynamic_axes=None)
    try:
        torch.onnx.export(model, (ornek,), str(yol), dynamo=False, **secenekler)
    except TypeError:   # older torch without the dynamo kwarg
        torch.onnx.export(model, (ornek,), str(yol), **secenekler)
    m = onnx.load(str(yol))
    if sadelestir:
        try:
            from onnxsim import simplify
            m2, ok = simplify(m)
            if ok:
                m = m2
        except ImportError:
            print("[onnx_aktar] onnxsim not installed; run it in derle.py (WSL)")
    for k, v in (meta or {}).items():          # e.g. model_kimligi: ties model.onnx to normalizasyon/esik.json
        e = m.metadata_props.add()
        e.key, e.value = str(k), str(v)
    onnx.checker.check_model(m)
    opset = {o.domain: o.version for o in m.opset_import}
    assert opset.get("", opset.get("ai.onnx")) == 13, f"opset must be 13, got {opset}"
    giris = m.graph.input[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in giris] == list(GIRIS_SEKLI), "input must be static 1x1x96x64"
    turler = sorted({n.op_type for n in m.graph.node})
    assert "Softmax" not in turler
    onnx.save(m, str(yol))
    print(f"[onnx_aktar] {yol} ops={turler}")
    return yol
