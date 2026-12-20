"""TIDL katman izlerini (debug_level=4, PC emülasyonu) ONNX ara çıkışlarıyla katman katman karşılaştırır.

Önce izleri üret: TIDLExecutionProvider'ı debug_level=4 ile tek görüntüde çalıştır (izler /tmp/*tidl_trace*),
izleri <iz>/izler/ altına, girdiyi <iz>/girdi.npy olarak koy. Sonra:
    python tidl_iz_kiyas.py <artefakt_klasoru> <iz> <artefakt>_girdi.onnx
Her TIDL katmanı için korelasyon ve bağıl ortalama mutlak fark yazar (INT8 bozulmasının başladığı katman).
"""
import onnx, onnxruntime as ort, numpy as np, glob, re, sys
from pathlib import Path
art=Path(sys.argv[1]); izd=Path(sys.argv[2]); model=sys.argv[3]
m=onnx.load(model)
var={o.name for o in m.graph.output}
for n in m.graph.node:
    for o in n.output:
        if o not in var and n.op_type!='Constant':
            m.graph.output.append(onnx.helper.make_value_info(o, onnx.TypeProto())); var.add(o)
s=ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider'])
x=np.load(izd/'girdi.npy')
adlar=[o.name for o in s.get_outputs()]
ref=dict(zip(adlar,s.run(None,{s.get_inputs()[0].name:x})))
ref[s.get_inputs()[0].name]=x
li=[l.split() for l in (art/'tempDir/subgraph_0_tidl_net.bin.layer_info.txt').read_text().splitlines() if l.strip()]
ad={int(a[0]):a[2] for a in li if len(a)>=3}
for f in sorted(glob.glob(str(izd/'izler/*_float.bin'))):
    k=int(re.search(r'subgraph_0_(\d+)_',f).group(1))
    nm=ad.get(k,'?'); t=np.fromfile(f,np.float32)
    r=ref.get(nm)
    if r is None:
        r=ref.get(nm.replace('_cropLayer',''))
    if r is None: print(k,nm,'ref yok',t.size); continue
    r=r.ravel().astype(np.float64)
    if r.size!=t.size: print(k,nm,'boyut',r.size,t.size); continue
    c=np.corrcoef(r,t)[0,1] if r.std()>0 and t.std()>0 else float('nan')
    print(f"{k:3d} {nm[:55]:55s} kor {c:8.4f} bagil_mae {np.abs(r-t).mean()/max(np.abs(r).mean(),1e-12):.4f} ref[{r.min():.3g},{r.max():.3g}] ti[{t.min():.3g},{t.max():.3g}]")
