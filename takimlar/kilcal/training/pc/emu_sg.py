"""TIDL artefaktının her alt grafiğini tek başına emülatörde koşturur (girdi = CPU FP32'nin tam doğru ara tensörü).
Alt grafik i -> sgtest/<ad>_sg<i>/ (subgraph_i_* -> subgraph_0_*, onnxrtMetaData/allowedNode yeniden yazılır).
    python emu_sg.py <N> <stf|ttf> <artefakt> [sayi=2]"""
import sys, shutil, re
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import utils
sys.path.insert(0, "${DEPO}/proje-efficientad/donusum")
from tidl_derle import oku, kor
N, P, A = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(); S = int(sys.argv[4]) if len(sys.argv) > 4 else 2
G = A.parent / (A.name + "_girdi.onnx"); W = A.parent / "sgtest"; W.mkdir(exist_ok=True)
md = dict(re.findall(r"^(\S+?)=(.*)$", (A / "onnxrtMetaData.txt").read_text(), re.M))
ns = len({k.split(":")[0] for k in md if ":" in k})
T = Path(f"${TIDL_KOK}/veri_pcb{N}/test" if N != "1" else "${TIDL_KOK}/veri2/test")
ys = sorted(T.glob("*.png")); ys = [p for p in ys if p.name[0] == "n"][:S // 2] + [p for p in ys if p.name[0] != "n"][:S - S // 2]
m = onnx.load(str(G)); tum = [o for n in m.graph.node for o in n.output]
for o in tum:
    if o not in [x.name for x in m.graph.output]: m.graph.output.append(onnx.ValueInfoProto(name=o))
cpu = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
ref = [dict(zip(tum + ["goruntu"], cpu.run(tum, {"goruntu": oku(p)}) + [oku(p)])) for p in ys]
for i in range(ns):
    gi, go = md[f"{i}:inDataNames"], md[f"{i}:outDataNames"]
    D = W / f"{A.name}_sg{i}"; shutil.rmtree(D, ignore_errors=True); D.mkdir()
    yol = W / f"{A.name}_sg{i}.onnx"; utils.extract_model(str(G), str(yol), [gi], [go])
    k = len(onnx.load(str(yol)).graph.node)
    for f in A.glob(f"subgraph_{i}_*"): shutil.copy(f, D / f.name.replace(f"subgraph_{i}_", "subgraph_0_"))
    (D / "allowedNode.txt").write_text(f"1\n{k}\n" + "".join(f"{j}\n" for j in range(k)))
    (D / "onnxrtMetaData.txt").write_text(f"numGraphNodes={k}\n" + "".join(
        f"0:{a}={md[f'{i}:{a}'] if a != 'subGraphName' else 'subgraph_0'}\n"
        for a in ("subGraphName", "numInputs", "numOutputs", "inputIdx", "inDataNames", "outDataNames")))
    t = ort.InferenceSession(str(yol), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                             provider_options=[{"artifacts_folder": str(D), "debug_level": 0}, {}])
    for p, r in zip(ys, ref):
        a = r[go]; b = t.run([go], {gi: r[gi]})[0]; kk = a.shape[-1] * 6 // 64
        ai, bi = a[..., kk:-kk, kk:-kk], b[..., kk:-kk, kk:-kk]
        e = np.abs(ai - bi); ch = e.mean(axis=(0, 2, 3)); c = int(ch.argmax())
        print(f"pcb{N} {P} sg{i} {go.split('/')[-2] if '/' in go else go} {p.name} kor {kor(a.ravel(), b.ravel()):.5f} ic {kor(ai.ravel(), bi.ravel()):.6f} "
              f"bmae {e.mean() / np.abs(ai).mean():.5f} maks_hata {e.max():.4f} kotu_kanal {c} ({ch[c]:.4f}, kanal maks cpu {np.abs(a[0, c]).max():.3f} ti {np.abs(b[0, c]).max():.3f})", flush=True)
    del t
