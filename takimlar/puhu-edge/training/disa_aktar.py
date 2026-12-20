"""Statik ONNX sözleşmesi ve sayısal denetim."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
from torch import nn

from modeller import Evrisim, Kazanc, gmac
from ti_modeli import Algilayici
from degerlendir_ablasyon import aglar, sec
from veri_hazirla import yaz

IZIN = {"Conv", "Relu", "Clip", "Resize", "Concat", "Add", "MaxPool"}


def sadelestir(ag):
    grafik = ag.graph
    adlar = {}
    for n in list(grafik.node):
        for i, ad in enumerate(n.input):
            n.input[i] = adlar.get(ad, ad)
        if n.op_type == "Constant":
            t = n.attribute[0].t
            t.name = n.output[0]
            grafik.initializer.append(t)
            grafik.node.remove(n)
        elif n.op_type == "Identity":
            adlar[n.output[0]] = n.input[0]
            grafik.node.remove(n)


def denetle(ag, girdi, boy, cikti):
    onnx.checker.check_model(ag, full_check=True)
    if ag.ir_version > 8 or len(ag.opset_import) != 1 or ag.opset_import[0].version != 11:
        raise ValueError("Uyumsuz ONNX sürümü")
    grafik = onnx.shape_inference.infer_shapes(ag, strict_mode=True).graph
    for alan in [*grafik.input, *grafik.output, *grafik.value_info]:
        if any(not d.HasField("dim_value") or d.dim_value < 1 for d in alan.type.tensor_type.shape.dim):
            raise ValueError("Dinamik boyut")
    def tanim(alanlar):
        return {a.name: [d.dim_value for d in a.type.tensor_type.shape.dim] for a in alanlar}
    if tanim(grafik.input) != {girdi: [1, 3, boy, boy]} or tanim(grafik.output) != cikti:
        raise ValueError("Giriş veya çıkış sözleşmesi bozuk")
    sabit = {t.name: numpy_helper.to_array(t) for t in grafik.initializer}
    for n in grafik.node:
        if n.domain or n.op_type not in IZIN:
            raise ValueError(f"İzinsiz işlem {n.op_type}")
        if n.op_type == "MaxPool" and list(next(a.ints for a in n.attribute if a.name == "kernel_shape")) != [3, 3]:
            raise ValueError("TIDL için yalnız 3×3 havuz kullanılabilir")
        if n.op_type == "Resize" and any(a and a not in sabit for a in n.input[1:]):
            raise ValueError("Dinamik ölçek")
        if n.op_type == "Clip" and [sabit[a].item() for a in n.input[1:]] != [0, 6]:
            raise ValueError("Geçersiz kırpma")


def aktar(ag, yol, girdi, boy, cikti, butce):
    referans = ag.cpu().eval()
    ag = deepcopy(ag).cpu().eval()
    mac = gmac(ag, boy)
    if mac >= butce:
        raise ValueError("İşlem bütçesi aşıldı")
    for m in list(ag.modules()):
        if isinstance(m, Evrisim):
            m.conv = nn.utils.fuse_conv_bn_eval(m.conv, m.bn)
            m.bn = nn.Identity()
    x = torch.rand(1, 3, boy, boy, generator=torch.Generator().manual_seed(67))
    torch.onnx.export(ag, x, str(yol), input_names=[girdi], output_names=list(cikti),
                      opset_version=11, do_constant_folding=True, dynamo=False)
    onx = onnx.load(yol)
    sadelestir(onx)
    denetle(onx, girdi, boy, cikti)
    onnx.save(onx, yol)
    ayar = ort.SessionOptions()
    ayar.intra_op_num_threads = 2
    oturum = ort.InferenceSession(str(yol), ayar, providers=["CPUExecutionProvider"])
    hata = {}
    with torch.no_grad():
        for veri in (x, torch.zeros_like(x)):
            beklenen = referans(veri)
            if isinstance(beklenen, torch.Tensor):
                beklenen = (beklenen,)
            for ad, a, b in zip(cikti, beklenen, oturum.run(list(cikti), {girdi: veri.numpy()})):
                np.testing.assert_allclose(a.numpy(), b, atol=5e-4, rtol=2e-4, equal_nan=False)
                hata[ad] = max(hata.get(ad, 0), float(abs(a.numpy()-b).max()))
    return dict(GMAC=mac, en_buyuk_mutlak_fark=hata, IR=onx.ir_version,
                islemler=sorted({n.op_type for n in onx.graph.node}))


def disa_aktar(kok, ortak=None):
    if ortak is None:
        secim = sec(kok)
        ag, g = aglar(kok, "cpu")[secim]
    else:
        durum = torch.load(ortak, map_location="cpu", weights_only=True)
        ag, g = Algilayici(), Kazanc()
        ag.load_state_dict(durum["ema"])
        g.load_state_dict(durum["kazanc"])
        secim = "ortak"
        kok.mkdir(parents=True, exist_ok=True)
    rapor = {"secim": secim,
             "kazanc": aktar(g, kok / "gain_net.onnx", "lowres", 160,
                             {"gain": [1, 3, 640, 640]}, .6),
             "algilayici": aktar(ag, kok / "detector.onnx", "image", 640,
                                 {f"p{s}": [1, 7, 640//s, 640//s] for s in (8, 16, 32)},
                                 {"nano": 4, "tiny": 9, "s": 14}[ag.boyut])}
    yaz(kok / "onnx.json", rapor)
    print(rapor)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kok", type=Path, help="Çıktı dizini")
    p.add_argument("--ortak", type=Path, help="Ortak ince ayar kaydı (en_iyi_ortak.pt)")
    a = p.parse_args()
    disa_aktar(a.kok, a.ortak)
