"""Demo client checks over HTTP (PC through the SSH tunnel, or O1 itself). Stdlib only.

    python3 scripts/goruntu_istemci.py yukle --jpeg a.jpg --png b.png          # I03: 200/200/400 + shown
    python3 scripts/goruntu_istemci.py bekle --ad yeni.jpg --saniye 60         # I02: file copied by scp shows up
    python3 scripts/goruntu_istemci.py izle --saniye 120 --cikti h05.csv       # H05: state changes at 10 Hz

Common option: --url http://127.0.0.1:8080. Exit 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def call(url: str, data: bytes | None = None, ctype: str = "application/json"):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_for(url: str, ok, seconds: float):
    """Poll /durum until ok(status); returns elapsed seconds or None."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if ok(call(url + "/durum")[1]):
            return time.monotonic() - t0
        time.sleep(0.1)
    return None


def upload(a) -> bool:
    good = True
    for name, body, want in (("jpeg", a.jpeg.read_bytes(), 200), ("png", a.png.read_bytes(), 200),
                             ("bozuk", b"not an image", 400)):
        before = call(a.url + "/durum")[1].get("seq", 0)
        code, reply = call(a.url + "/goruntu", body, "application/octet-stream")
        shown = None
        if want == 200 and code == 200:
            shown = wait_for(a.url, lambda s, b=before: s.get("goruntu") == "upload" and s.get("seq", 0) > b, 10)
        good &= code == want and (want != 200 or shown is not None)
        print(f"{name}: kod={code} beklenen={want} yanit={reply} goruldu_s={shown}")
    return good


def wait_file(a) -> bool:
    t = wait_for(a.url, lambda s: s.get("goruntu") == a.ad, a.saniye)
    print(f"{a.ad}: goruldu_s={t}")
    return t is not None


def transitions(rows):
    """[(t, state, boxes)] -> [(t_lost, t_back)]; boxes must be 0 while the camera is not streaming."""
    out, lost, stale = [], None, 0
    for t, state, boxes in rows:
        if state != "streaming":
            lost = t if lost is None else lost
            stale += boxes > 0
        elif lost is not None:
            out.append((lost, t))
            lost = None
    if lost is not None:
        out.append((lost, None))
    return out, stale


def watch(a) -> bool:
    rows, t0 = [], time.monotonic()
    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "kamera", "kutu", "seq", "kart"])
        while (t := time.monotonic() - t0) < a.saniye:
            try:
                s = call(a.url + "/durum")[1]
                state = s.get("kamera", "?")
            except (OSError, ValueError) as e:
                s, state = {}, type(e).__name__
            boxes = sum(r["bulunan"] for r in s.get("sayim", []))
            rows.append((t, state, boxes))
            w.writerow([f"{t:.2f}", state, boxes, s.get("seq", ""), (s.get("kart") or {}).get("ad", "")])
            time.sleep(0.1)
    events, stale = transitions(rows)
    for lost, back in events:
        print(f"kayıp t={lost:.1f} s, taze kare t={'-' if back is None else f'{back:.1f}'} s, "
              f"kesinti={'-' if back is None else f'{back - lost:.1f}'} s (söküp takma anını kronometreyle yaz)")
    print(f"olay={len(events)} kopukken_kutu={stale}")
    return bool(events) and stale == 0 and all(back is not None for _, back in events)


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default="http://127.0.0.1:8080")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("yukle", parents=[common])
    p.add_argument("--jpeg", type=Path, required=True)
    p.add_argument("--png", type=Path, required=True)
    p.set_defaults(fn=upload)
    p = sub.add_parser("bekle", parents=[common])
    p.add_argument("--ad", required=True)
    p.add_argument("--saniye", type=float, default=60)
    p.set_defaults(fn=wait_file)
    p = sub.add_parser("izle", parents=[common])
    p.add_argument("--saniye", type=float, default=120)
    p.add_argument("--cikti", type=Path, required=True)
    p.set_defaults(fn=watch)
    a = ap.parse_args(argv)
    ok = a.fn(a)
    print(("PASS " if ok else "FAIL ") + a.cmd)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
