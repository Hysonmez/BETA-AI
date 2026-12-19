"""Accelerator vs CPU split report from the ONNX graph and the compiled artifacts.

    python3 training/layer_report.py --onnx model/model.onnx --artifacts model/artifacts [--log derleme.log]

Units are ONNX NODES (not TIDL layers). Nodes inside offloaded subgraphs are read from the
artifacts' *allowedNode.txt. Its entries are indexes in the graph ONNX Runtime has already simplified,
so they cannot be matched to names in model.onnx; the split comes from onnxrtMetaData.txt instead. When a
subgraph produces the model outputs itself, the ONNX post-processing nodes are replaced by TIDL's
detection layer and nothing is left for the A53 CPU. The report never claims "100% TIDL"; on-device proof
comes from TI counters in scripts/probe_model.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def metadata(artifacts: Path) -> dict:
    """onnxrtMetaData.txt: 'key=value' lines, subgraph keys prefixed with '<n>:'."""
    text = (artifacts / "onnxrtMetaData.txt").read_text(encoding="utf-8")
    return dict(x.strip().split("=", 1) for x in text.splitlines() if "=" in x)


def offloaded(artifacts: Path) -> int:
    """Each subgraph line group is '<id> <count> <index>...'; only the total number of indexes is used."""
    count = 0
    for f in sorted(artifacts.glob("*allowedNode.txt")):
        values = [int(x) for x in f.read_text(encoding="utf-8").split()]
        groups, pos = values[0], 1
        for _ in range(groups):
            count += values[pos]
            pos += 1 + values[pos]
        if pos != len(values):
            raise SystemExit(f"HATA: {f.name} biçimi beklenenden farklı")
    return count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--artifacts", type=Path, required=True)
    a = ap.parse_args(argv)
    import onnx

    g = onnx.load(str(a.onnx)).graph
    meta, inside = metadata(a.artifacts), offloaded(a.artifacts)
    total = int(meta["numGraphNodes"])
    made = {x for k, v in meta.items() if k.endswith(":outDataNames") for x in v.split(",")}
    report = {
        "unit": "onnx_node_after_ort_simplification",
        "onnx_file_nodes": len(g.node),
        "graph_nodes": total,
        "accelerator_nodes": inside,
        "cpu_nodes": total - inside,
        "outputs_from_accelerator": {o.name for o in g.output} <= made,
        "subgraphs": sorted(p.name for p in a.artifacts.glob("*_tidl_net.bin")),
        "note": "compile-time split; on-device proof is the TI counters (scripts/probe_model.py)",
    }
    print(json.dumps(report, indent=2))
    if not report["subgraphs"]:
        raise SystemExit("HATA: derlenmiş alt çizge yok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
