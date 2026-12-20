"""Ağ hesabının C7x (TIDL) / Arm bölüşümü: ONNX Conv katmanlarının MAC sayısı (giriş 1x3x256x256).

Her PCB için model/tidl16_pcbN/ altındaki efficientad_s.onnx (öğretmen, C7x_1), ogrenci.onnx (öğrenci, C7x_2) ve
ae.onnx (otokodlayıcı, Arm FP32) okunur; şekil çıkarımıyla her Conv'un çıkış boyutu bulunur;
MAC = çıkış öğe sayısı × (giriş kanalı / grup) × kH × kW. Hangi düğümün TIDL'e (C7x) gittiği derleyicinin yazdığı tidl*/allowedNode.txt'den.
Yeniden üretme (takım klasöründen, kurulum.sh sonrası; onnx paketi gerekir):
    python3 docs/kanit/uret/gmac.py model > docs/kanit/gmac.csv
"""
import sys
from pathlib import Path
import onnx
from onnx import shape_inference


def maclar(yol: Path, izinli: set[int]):
    m = onnx.load(str(yol))
    for g in m.graph.input:
        d = g.type.tensor_type.shape.dim
        if len(d) == 4:
            for i, v in enumerate((1, 3, 256, 256) if d[1].dim_value in (0, 3) else [x.dim_value for x in d]):
                if d[i].dim_value == 0:
                    d[i].dim_value = v
    m = shape_inference.infer_shapes(m)
    sek = {v.name: [x.dim_value for x in v.type.tensor_type.shape.dim] for v in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)}
    ini = {i.name: list(i.dims) for i in m.graph.initializer}
    for sira, n in enumerate(m.graph.node):
        if n.op_type != "Conv":
            continue
        w = ini[n.input[1]]
        grup = next((a.i for a in n.attribute if a.name == "group"), 1)
        cik = sek.get(n.output[0])
        if not cik or 0 in cik:
            raise SystemExit(f"şekil yok: {yol.name} {n.name}")
        mac = cik[0] * cik[1] * cik[2] * cik[3] * (w[1]) * w[2] * w[3]
        tidl = sira in izinli
        yield n.name or n.output[0], w, grup, cik, mac, tidl


def izinli_dugumler(d: Path) -> set[int]:
    """allowedNode.txt: alt grafik sayısı, sonra her alt grafik için düğüm sayısı + graf düğüm sıra numaraları."""
    s = set()
    if d.exists():
        t = [int(x) for x in d.read_text().split()]
        i = 1
        for _ in range(t[0]):
            n = t[i]; s.update(t[i + 1:i + 1 + n]); i += 1 + n
    return s


def main():
    kok = Path(sys.argv[1] if len(sys.argv) > 1 else "model")
    print("pcb,ag,yurutucu,conv_sayisi,gmac")
    for k in ("pcb1", "pcb2", "pcb3", "pcb4"):
        d = kok / f"tidl16_{k}"
        top = {"C7x": 0, "Arm": 0}
        for dosya, ag, tdir in (("efficientad_s.onnx", "ogretmen", "tidl"), ("ogrenci.onnx", "ogrenci", "tidl_ogrenci"), ("ae.onnx", "otokodlayici", None)):
            if not (d / dosya).exists():
                continue
            iz = izinli_dugumler(d / tdir / "allowedNode.txt") if tdir else set()
            c7 = arm = 0; n7 = na = 0
            for ad, w, g, cik, mac, tidl in maclar(d / dosya, iz):
                if tdir:  # öğretmen/öğrenci Conv'ları allowedNode'da; yoksa Arm sayılır
                    if tidl: c7 += mac; n7 += 1
                    else: arm += mac; na += 1
                else:
                    arm += mac; na += 1
            if n7: print(f"{k},{ag},C7x,{n7},{c7/1e9:.3f}")
            if na: print(f"{k},{ag},Arm,{na},{arm/1e9:.3f}")
            top["C7x"] += c7; top["Arm"] += arm
        t = top["C7x"] + top["Arm"]
        print(f"{k},TOPLAM,C7x_orani,,{top['C7x']/t:.4f}")


if __name__ == "__main__":
    main()
