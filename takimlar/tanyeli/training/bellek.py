"""Derlenen modelde kartin dondugu bellek duzenini arar ve o katmanlari ikiye boler.
Sorun: C7x yazilimi 11.0'da, sonucu ic bellekten (L2) DDR'a tasinan carpma (SiLU) katmani karti donduruyor.
  python bellek.py bak ARTIFACTS              sorunlu katman adlarini yazar (yoksa cikis kodu 0)
  python bellek.py bol GIRIS.onnx CIKIS.onnx KATMAN [KATMAN...]   Conv+SiLU'yu iki yariya boler, sonuc degismez"""
import csv
import glob
import sys


def sorunlular(artifacts, genis=False):
    d = glob.glob(artifacts + "/tempDir/**/bufinfolog_0.csv", recursive=True)[0]
    ad = {}
    for s in open(glob.glob(artifacts + "/tempDir/*layer_info.txt")[0]):
        p = s.split()
        if len(p) >= 3:
            ad[int(p[0])] = p[2]
    r = [[h.strip() for h in x] for x in csv.reader(open(d))]
    oku, yaz = r[0].index("Out-Read-memSpace"), r[0].index("Out-Write-memSpace")
    return [ad[int(x[0])] for x in r[1:] if len(x) > yaz and x[1] == "TIDL_EltWiseLayer"
            and x[yaz].startswith("DDR") and (genis or x[oku] == "L2")]


def bol(giris, cikis, katmanlar):
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(giris)
    g = m.graph
    for k in katmanlar:
        ureten = {c: n for n in g.node for c in n.output}
        sabit = {t.name: t for t in g.initializer}
        mul = ureten.get(k)
        if mul is None or mul.op_type != "Mul":
            sys.exit("bolunemez, carpma degil: " + k)
        sig = next((ureten[i] for i in mul.input if i in ureten and ureten[i].op_type == "Sigmoid"), None)
        conv = ureten.get(sig.input[0]) if sig else None
        if conv is None or conv.op_type != "Conv" or set(mul.input) != {sig.output[0], conv.output[0]}:
            sys.exit("bolunemez, Conv+SiLU degil: " + k)
        if any(a.name == "group" and a.i != 1 for a in conv.attribute):
            sys.exit("bolunemez, gruplu conv: " + k)
        w = [numpy_helper.to_array(sabit[i]) for i in conv.input[1:]]
        yari, yeni, uc = w[0].shape[0] // 2, [], []
        for p, dilim in (("_a", slice(0, yari)), ("_b", slice(yari, None))):
            ad = [i + p for i in conv.input[1:]]
            g.initializer.extend(numpy_helper.from_array(v[dilim].copy(), a) for v, a in zip(w, ad))
            c = helper.make_node("Conv", [conv.input[0], *ad], [conv.output[0] + p], conv.output[0] + p)
            c.attribute.extend(conv.attribute)
            yeni += [c, helper.make_node("Sigmoid", c.output, [sig.output[0] + p], sig.output[0] + p),
                     helper.make_node("Mul", [c.output[0], sig.output[0] + p], [k + p], k + p)]
            uc.append(k + p)
        yeni.append(helper.make_node("Concat", uc, [k], k + "_birlestir", axis=1))
        yer = list(g.node).index(conv)
        for n in (conv, sig, mul):
            g.node.remove(n)
        for i, n in enumerate(yeni):
            g.node.insert(yer + i, n)
    kullanilan = {i for n in g.node for i in n.input}
    for t in [t for t in g.initializer if t.name not in kullanilan]:
        g.initializer.remove(t)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, cikis)
    print("bolundu:", *katmanlar)


if __name__ == "__main__":
    if sys.argv[1] == "bak":
        s = sorunlular(sys.argv[2], "--genis" in sys.argv)
        print(*s, sep="\n")
        sys.exit(1 if s else 0)
    bol(sys.argv[2], sys.argv[3], sys.argv[4:])
