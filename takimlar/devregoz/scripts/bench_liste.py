"""Fixed image list for the benchmarks (B01: 100 balanced test frames, B04/I04: the same 20 images). Stdlib only.

    python3 scripts/bench_liste.py --goruntu test-seti/goruntuler --n 100 --cikti /tmp/b01.txt
    python3 scripts/bench_liste.py --goruntu ~/devregoz-gorseller --n 20 --tekrarla --cikti /tmp/i04.txt

Deterministic: files are grouped by the board in <session>_<board>_<NNNN> (other names form one group),
sorted by SHA256 and taken round-robin, so every run and machine picks the same files. --tekrarla repeats
the images when the folder holds fewer than N (timing only). Absolute paths are written.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

NAME = re.compile(r"^s0[1-4][ab]?_([a-z0-9-]+)_\d{4}$")
SUFFIXES = (".jpg", ".jpeg", ".png")


def balanced(files, n: int):
    groups = defaultdict(list)
    for p in files:
        m = NAME.match(p.stem)
        groups[m.group(1) if m else "-"].append((hashlib.sha256(p.read_bytes()).hexdigest(), p))
    columns = [[p for _, p in sorted(groups[k], key=lambda t: t[0])] for k in sorted(groups)]
    return [p for row in zip_longest(*columns) for p in row if p is not None][:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goruntu", type=Path, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--tekrarla", action="store_true")
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args(argv)
    files = [p.resolve() for p in sorted(a.goruntu.iterdir()) if p.suffix.lower() in SUFFIXES]
    if a.n <= 0 or not files or (len(files) < a.n and not a.tekrarla):
        print(f"HATA: {a.goruntu}: {len(files)} görüntü, istenen {a.n}", file=sys.stderr)
        return 1
    chosen = balanced(files, a.n)
    chosen = (chosen * (a.n // len(chosen) + 1))[:a.n]
    a.cikti.write_text("".join(f"{p}\n" for p in chosen), encoding="utf-8")
    print(f"{len(chosen)} satır, {len(set(chosen))} farklı görüntü -> {a.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
