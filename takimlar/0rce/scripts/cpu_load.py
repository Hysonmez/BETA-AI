"""CPU load generator for ADR-0031 (stdlib only, nothing to install).

    python3 scripts/cpu_load.py --procs 3 --cpus 0-2 --seconds 180 --pidfile /tmp/load.pid [--out load.json]

Starts ``--procs`` worker processes, each a pure-Python integer busy loop. Worker i is pinned to the i-th CPU of
``--cpus`` (modulo its length) with ``os.sched_setaffinity`` where available; where it is not (macOS) or not
permitted, the worker runs unpinned and the summary says so. The pidfile holds the parent pid on the first line and
one worker pid per line after it; it is removed on exit.

Stops after ``--seconds`` (0 = until signalled) or on SIGTERM/SIGINT: workers are terminated and joined, then a
JSON summary is printed (and written to ``--out``). Workers also exit by themselves when the parent disappears,
so a killed parent never leaves load behind. Exit code 0 on a clean stop, 2 on bad arguments.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def _parse_cpus(text):
    from tiny_aero.rt import parse_cpu_list  # same parser as live --cpu-affinity

    return parse_cpu_list(text)


def _worker(cpu, parent, conn) -> None:  # child process: pure Python, imports nothing heavy
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    pinned, err = None, None
    if cpu is not None:
        setter = getattr(os, "sched_setaffinity", None)
        if setter is None:
            err = f"unsupported on this platform ({sys.platform})"
        else:
            try:
                setter(0, {cpu})
                pinned = sorted(os.sched_getaffinity(0))
            except OSError as exc:
                err = f"{type(exc).__name__}: {exc}"
    conn.send({"pid": os.getpid(), "cpu": cpu, "pinned": pinned, "error": err})
    conn.close()
    x = 1
    n = 0
    while True:
        for _ in range(200_000):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        n += 1
        if os.getppid() != parent:  # parent gone: never leave load behind
            os._exit(0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="pure-Python CPU load generator (ADR-0031)")
    ap.add_argument("--procs", type=int, required=True, help="number of busy-loop worker processes (>= 1)")
    ap.add_argument("--cpus", default=None, help="CPU list for pinning (e.g. 0-2 or 0,1,2); default: unpinned")
    ap.add_argument("--seconds", type=float, default=0.0, help="run time; 0 = until SIGTERM/SIGINT")
    ap.add_argument("--pidfile", default=None, help="write parent + worker pids here (removed on exit)")
    ap.add_argument("--out", default=None, help="also write the JSON summary to this file")
    a = ap.parse_args(argv)
    if a.procs < 1 or a.seconds < 0:
        ap.error("--procs must be >= 1 and --seconds >= 0")
    try:
        cpus = _parse_cpus(a.cpus) if a.cpus else None
    except ValueError as exc:
        ap.error(f"--cpus: {exc}")

    stop = {"sig": None}

    def on_signal(signum, _frame):
        stop["sig"] = signal.Signals(signum).name

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    ctx = mp.get_context("spawn")  # fresh interpreters: nothing inherited from this process
    t0 = time.monotonic()
    workers, infos = [], []
    pidfile = Path(a.pidfile) if a.pidfile else None
    try:
        for i in range(a.procs):
            cpu = cpus[i % len(cpus)] if cpus else None
            rx, tx = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_worker, args=(cpu, os.getpid(), tx), daemon=True, name=f"cpu-load-{i}")
            p.start()
            tx.close()
            workers.append(p)
            try:
                infos.append(rx.recv() if rx.poll(30) else {"pid": p.pid, "cpu": cpu, "pinned": None,
                                                              "error": "no start report"})
            except EOFError:
                infos.append({"pid": p.pid, "cpu": cpu, "pinned": None, "error": "worker exited at start"})
            rx.close()
        if pidfile is not None:
            tmp = pidfile.with_name(pidfile.name + ".tmp")
            tmp.write_text("\n".join(str(v) for v in [os.getpid()] + [p.pid for p in workers]) + "\n")
            os.replace(tmp, pidfile)  # appears complete or not at all
        print(f"[cpu_load] {a.procs} busy-loop process(es) started, cpus={cpus}, seconds={a.seconds:g}",
              file=sys.stderr, flush=True)
        while stop["sig"] is None and (a.seconds <= 0 or time.monotonic() - t0 < a.seconds):
            time.sleep(0.1)
            if not any(p.is_alive() for p in workers):
                break
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
        for p in workers:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=2)
        if pidfile is not None:
            try:
                pidfile.unlink()
            except FileNotFoundError:
                pass
    elapsed = time.monotonic() - t0
    pinned_ok = bool(cpus) and all(i.get("pinned") == [i.get("cpu")] for i in infos)
    out = {"arac": "scripts/cpu_load.py", "procs": a.procs, "cpus_requested": cpus, "pinned": pinned_ok,
           "workers": infos, "elapsed_s": round(elapsed, 3), "seconds_requested": a.seconds,
           "stopped_by": stop["sig"] or ("time" if a.seconds > 0 and elapsed >= a.seconds else "workers_exited"),
           "platform": sys.platform}
    text = json.dumps(out, indent=1)
    print(text, flush=True)
    if a.out:
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
