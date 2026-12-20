"""V19 ONNX dugumlerini TIDL alt graflarina gore listeler. Model ve artifacts okunur, degistirilmez.

Kullanim: py -3 model_yapisi.py <v19_best_sekilli.onnx> <allowedNode.txt> [<allowedNode.txt> ...] <cikti.json>
"""

import collections
import hashlib
import json
import sys
from pathlib import Path

import onnx


def alt_graflar(yol):
    sayilar = [int(x) for x in Path(yol).read_text().split()]
    adet, i, sonuc = sayilar[0], 1, []
    for _ in range(adet):
        n = sayilar[i]
        sonuc.append(sayilar[i + 1:i + 1 + n])
        i += 1 + n
    return sonuc


def temel_optimize(yol):
    """TIDL saglayicisi bolumlemeden once ORT temel optimizasyonundan gecmis grafi gorur."""
    import tempfile

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    hedef = Path(tempfile.mkdtemp()) / "temel.onnx"
    so.optimized_model_filepath = str(hedef)
    ort.InferenceSession(yol, sess_options=so, providers=["CPUExecutionProvider"])
    return onnx.load(str(hedef))


model_yolu, *izinler, cikti = sys.argv[1:]
model = temel_optimize(model_yolu)
dugumler = [d for d in model.graph.node]
rapor = {
    "model": Path(model_yolu).name,
    "model_sha256": hashlib.sha256(Path(model_yolu).read_bytes()).hexdigest(),
    "opset": [o.version for o in model.opset_import],
    "dugum_sayisi": len(dugumler),
    "op_sayilari": dict(sorted(collections.Counter(d.op_type for d in dugumler).items())),
    "dikkat_blogu": sorted({d.name.split("/")[1] for d in dugumler
                            if d.op_type in ("MatMul", "Softmax") and d.name.count("/") > 1}),
    "artifacts": {},
}
for yol in izinler:
    graflar = alt_graflar(yol)
    ozet = []
    for k, idx in enumerate(graflar):
        sayac = collections.Counter(dugumler[i].op_type for i in idx)
        ozet.append({
            "alt_graf": k,
            "dugum": len(idx),
            "op_sayilari": dict(sorted(sayac.items())),
            "matmul_softmax": [dugumler[i].name for i in idx if dugumler[i].op_type in ("MatMul", "Softmax")],
        })
    tidl = {i for g in graflar for i in g}
    cpu = [i for i in range(len(dugumler)) if i not in tidl]
    rapor["artifacts"][Path(yol).parent.name] = {
        "alt_graflar": ozet,
        "cpu_dugum": len(cpu),
        "cpu_op_sayilari": dict(sorted(collections.Counter(dugumler[i].op_type for i in cpu).items())),
        "cpu_dugum_adlari": [dugumler[i].name for i in cpu],
    }
Path(cikti).write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in rapor.items() if k != "artifacts"}, ensure_ascii=False, indent=2))
for ad, v in rapor["artifacts"].items():
    print(ad, [(g["dugum"], g["matmul_softmax"]) for g in v["alt_graflar"]], v["cpu_dugum"])
