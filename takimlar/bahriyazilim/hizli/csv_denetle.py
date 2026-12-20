"""python3 -B csv_denetle.py mac [o111 ...]

Girdi dizinlerinde yalnız summary.json, scores.csv ve requests.csv okunur.
Ölçümü tekrar çalıştırmaz. CSV dışındaki wall_ms değerlerinin tur özetlerini
ve alt sınırını, hareket kazanımının ise özet içindeki aritmetiğini denetler.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

METHODS = ("ref", "o111", "claude", "joint")
ORDER = [
    ["ref", "o111", "joint", "claude"],
    ["o111", "claude", "ref", "joint"],
    ["claude", "joint", "o111", "ref"],
    ["joint", "ref", "claude", "o111"],
]
GROUPS = {"all": (0, 3286), "legacy": (0, 1686), "unseen": (1686, 3286),
          "Pohang": (0, 192), "prior": (192, 372), "additional": (372, 1686)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def equal(got, expected, label):
    if isinstance(expected, (float, np.floating)):
        ok = (type(got) in (int, float) and math.isfinite(got)
              and math.isclose(got, expected, rel_tol=1e-11, abs_tol=1e-11))
    else:
        ok = type(got) is type(expected) and got == expected
    if not ok:
        raise ValueError(f"{label}: {got!r}, beklenen {expected!r}")


def blocks(path, rounds, single):
    """Dosya sırasını korur. Eksik, yinelenmiş ya da fazla satır kabul etmez."""
    header = ["round", "method"] + (["window", "ns"] if single
                                    else ["request", "slot", "decision", "ms"])
    width = 500 if single else 3286
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        equal(next(reader, None), header, path.name)
        for r in range(rounds):
            for method in ORDER[r % 4]:
                times, actions = [], []
                for idx in range(width):
                    row = next(reader, None)
                    line = f"{path.name} satır {reader.line_num}"
                    require(row is not None and len(row) == len(header), line + " eksik veya fazla alan")
                    equal(row[:3], [str(r+1), method, str(idx)], line)
                    duration = int(row[-1]) if single else float(row[-1])
                    require(math.isfinite(duration) and duration > 0, line + " geçersiz süre")
                    times.append(duration)
                    if not single:
                        require(row[3] in "0123456789" and len(row[3]) == 1, line + " slot")
                        require(row[4] in ("oner", "temkinli"), line + " karar")
                        actions.append((int(row[3]), row[4]))
                yield r+1, method, np.asarray(times, dtype=np.float64), actions
        require(next(reader, None) is None, f"{path.name} fazla satır")


def check_aggregate(summary, rows, fields):
    equal(set(summary), set(fields), "ölçütler")
    result = {}
    for k in fields:
        equal(set(summary[k]), set(METHODS), k)
        matrix = {name: np.array([v[k] for v in rows if v["method"] == name])
                  for name in METHODS}
        base = matrix["o111"]
        result[k] = {}
        for name, values in matrix.items():
            metrics = dict(
                median=np.median(values), min=values.min(), max=values.max(),
                ratio_ref=np.median(matrix["ref"]/values),
                saved_vs_o111_percent=100*np.median(1-values/base),
                wins_vs_o111=int(np.count_nonzero(values < base)))
            for field, value in metrics.items():
                equal(summary[k][name][field], value, f"{k}.{name}.{field}")
            result[k][name] = metrics
    return result


def audit(folder):
    report = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    equal(report["order"], ORDER, "tur sırası")
    cycles = report["cycles"]
    require(type(cycles) is int and cycles in (1, 2, 3), "geçersiz çevrim")
    rounds = 4*cycles
    evaluation = report["evaluation"]
    reference = None
    for single in (True, False):
        filename = "scores.csv" if single else "requests.csv"
        expected = report["scores"] if single else evaluation["rounds"]
        count = 8 if single else rounds
        equal(len(expected), 4*count, filename + " tur sayısı")
        rows = []
        for r, method, times, actions in blocks(folder/filename, count, single):
            row = dict(round=r, method=method)
            given = expected[len(rows)]
            if single:
                row.update(median_us=np.median(times)/1000, p95_us=np.percentile(times, 95)/1000)
            else:
                if reference is None:
                    reference = actions
                if actions != reference:
                    idx = next(i for i, a in enumerate(actions) if reference[i] != a)
                    raise ValueError(f"tur {r} {method}, istek {idx}, slot veya karar farklı")
                changed = given["changed"]
                require({"slot", "decision"} <= set(changed) and not any(changed.values()),
                        f"tur {r} {method} sıfır olmayan çıktı farkı")
                wall = given["wall_ms"]
                require(type(wall) in (float, int) and math.isfinite(wall) and wall >= times.sum(),
                        f"tur {r} {method} geçersiz wall_ms")
                row.update(n=len(actions), slots=sum(slot+1 for slot, _ in actions),
                           mean_ms=np.mean(times), median_ms=np.median(times),
                           p95_ms=np.percentile(times, 95), p99_ms=np.percentile(times, 99),
                           wall_ms=float(wall))
            for k, value in row.items():
                equal(given[k], value, f"{filename} tur {r} {method}.{k}")
            rows.append(row)
        if single:
            check_aggregate(report["single"], rows, ("median_us", "p95_us"))
        else:
            stats = check_aggregate(report["requests"], rows,
                                    ("mean_ms", "median_ms", "p95_ms", "p99_ms", "wall_ms"))
    for name, (start, stop) in GROUPS.items():
        group = evaluation["groups"][name]
        equal(group["n"], stop-start, name + ".n")
        accepted = sum(d == "oner" for _, d in reference[start:stop])
        equal(group["accepted"], accepted, name + ".accepted")
        require(group["first"] > 0 and group["selected"] >= 0, name + " hareket")
        equal(group["gain"], 100*(1-group["selected"]/group["first"]), name + ".gain")
    digest = hashlib.sha256(bytes(2*s + (d == "oner") for s, d in reference)).hexdigest()
    print(f"{folder} OK | {rounds} görev turu | 16000 tek çağrı | "
          f"{rounds*4*3286} istek süresi | geçiş başına {rows[0]['slots']} tahmin | "
          f"{evaluation['groups']['all']['accepted']} öneri | slot/karar SHA256 {digest}")
    for name in METHODS:
        mean, p95 = (stats[k][name] for k in ("mean_ms", "p95_ms"))
        print(f"  {name:6s} ortalama {mean['median']:.6f} ms, p95 {p95['median']:.6f} ms, "
              f"o111'e göre ortalama süre kazancı %{mean['saved_vs_o111_percent']:.4f}, "
              f"p95 kazancı %{p95['saved_vs_o111_percent']:.4f}")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dizin", nargs="+", type=Path)
    args = parser.parse_args()
    signatures = set()
    for folder in args.dizin:
        try:
            signatures.add(audit(folder))
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError, csv.Error) as err:
            print(f"{folder} HATA: {err}", file=sys.stderr)
            return 1
    if len(signatures) != 1:
        print("HATA: dizinler arasında slot veya karar farkı var.", file=sys.stderr)
        return 1
    print("CSV ölçümleri doğrulandı. wall_ms ve hareket kazanımı için yalnız özet içi denetim yapıldı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
