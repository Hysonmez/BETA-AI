"""Aynı karelerde O1 CPU ve TIDL tahminlerini ve füzyon kararlarını ölç."""
import argparse
import json
import statistics
import time
from pathlib import Path

from fuzyon import replay
from goruntu import Onnx, classify


class Measurement:
    def __init__(self, tidl, artifacts):
        self.model = Onnx(tidl, artifacts)
        self.latency_ms = []
        self.labels = []
        self.subgraph_ns = []

    def predict(self, pixels):
        start = time.perf_counter_ns()
        logits = self.model.predict(pixels)
        self.latency_ms.append((time.perf_counter_ns() - start) / 1e6)
        self.labels.append(classify(logits)[0])
        if self.model.tidl:
            stats = self.model.session.get_TI_benchmark_data()
            self.subgraph_ns.append(sum(
                stats[key.removesuffix("start") + "end"] - value
                for key, value in stats.items()
                if key.startswith("ts:subgraph_") and key.endswith("_proc_start")
            ))
        return logits

    def report(self):
        return {
            "saglayicilar": self.model.session.get_providers(),
            "kare": len(self.labels),
            "medyan_ms": statistics.median(self.latency_ms),
            "p95_ms": statistics.quantiles(self.latency_ms, n=100)[94],
            "tidl_olculen_kare": sum(t > 0 for t in self.subgraph_ns),
            "tidl_toplam_ns": sum(self.subgraph_ns),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cpu = Measurement(False, None)
    reference = replay(args.directory, cpu)
    accelerator = Measurement(True, args.artifacts.resolve())
    actual = replay(args.directory, accelerator)
    report = {
        "senaryo": "sentetik",
        "cpu": cpu.report(),
        "tidl": accelerator.report(),
        "ayni_sinif": sum(a == b for a, b in zip(cpu.labels, accelerator.labels)),
        "cpu_olaylari": reference["olaylar"],
        "tidl_olaylari": actual["olaylar"],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
