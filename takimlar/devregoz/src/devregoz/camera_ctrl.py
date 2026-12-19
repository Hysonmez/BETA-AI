"""Lock focus, exposure and white balance of the USB camera on O1 (v4l2-ctl), then read them back.

    PYTHONPATH=src python3 -m devregoz.camera_ctrl --kamera /dev/v4l/by-id/<id>-video-index0 --odak 45
    ... --odak 45 --pozlama-us 31250 --wb 4600      # also exposure and white balance
    ... --uygula                                    # repeat the saved values

--odak uses the camera's own scale (C920: 0..250, step 5), the value found by the PC capture tool. Without
--pozlama-us / --wb these stay automatic. Control names differ between kernels, so both spellings are tried.
A successful run saves the values to ~/devregoz-kamera.json. The camera forgets them when it is unplugged, so
camera.Camera repeats them after every open (relock). Some cameras accept focus only while streaming.
Exit 0 = every requested value was read back; 1 = not supported or not kept.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from . import log

SAVED = Path.home() / "devregoz-kamera.json"
CTRL = re.compile(r"^\s*(\w+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:\s*(.*)$", re.M)


def parse_ctrls(text: str) -> dict:
    """`v4l2-ctl --list-ctrls` output -> {name: {"min": .., "max": .., "step": .., "value": ..}}."""
    return {m[1]: {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m[3])} for m in CTRL.finditer(text)}


def plan(ctrls: dict, odak=None, pozlama_us=None, wb=None) -> tuple:
    """Ordered [(control, value)] (automatic modes off first) and the list of unsupported requests."""
    steps, missing = [], []

    def add(names, value, required=True):
        name = next((n for n in names if n in ctrls), None)
        if name is None:
            if required:
                missing.append("/".join(names))
            return
        c = ctrls[name]
        if "min" in c and "max" in c:
            step = max(c.get("step", 1), 1)
            value = min(max(value, c["min"]), c["max"])
            value = c["min"] + round((value - c["min"]) / step) * step
        steps.append((name, value))

    add(("power_line_frequency",), 1, required=False)  # 50 Hz mains
    # Low light must not lower the frame rate below 30 FPS.
    add(("exposure_dynamic_framerate", "exposure_auto_priority"), 0, required=False)
    if odak is not None:
        add(("focus_automatic_continuous", "focus_auto"), 0)
        add(("focus_absolute",), odak)
    if pozlama_us is not None:
        add(("auto_exposure", "exposure_auto"), 1)  # 1 = manual
        add(("exposure_time_absolute", "exposure_absolute"), round(pozlama_us / 100))  # unit 100 us
    if wb is not None:
        add(("white_balance_automatic", "white_balance_temperature_auto"), 0)
        add(("white_balance_temperature",), wb)
    return steps, missing


def v4l2(device: str, *args: str) -> str:
    r = subprocess.run(["v4l2-ctl", "-d", device, *args], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip() or f"v4l2-ctl çıkış {r.returncode}")
    return r.stdout


def apply(device: str, values: dict) -> list:
    """Set and read back; returns the problems found (empty list = locked)."""
    steps, problems = plan(parse_ctrls(v4l2(device, "--list-ctrls")), **values)
    problems = [f"desteklenmiyor: {m}" for m in problems]
    for name, value in steps:
        try:
            v4l2(device, f"--set-ctrl={name}={value}")
        except RuntimeError as e:
            problems.append(f"{name}={value}: {e}")
    now = parse_ctrls(v4l2(device, "--list-ctrls"))
    for name, value in steps:
        got = now[name].get("value")
        log.info("camera", "control", name=name, wanted=value, got=got)
        if got != value:
            problems.append(f"{name}: {value} istendi, {got} okundu")
    return problems


def relock(device: str) -> bool:
    """Repeat the saved values on an already streaming camera. Without a saved file only the base settings
    (50 Hz mains, no frame rate drop in low light) are applied, e.g. for a fixed-focus camera."""
    try:
        values = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
        problems = apply(device, values)
    except (OSError, RuntimeError, ValueError, TypeError) as e:
        problems = [str(e)]
    if problems:
        log.warn("camera", "lock_failed", problems="; ".join(problems))
    else:
        log.info("camera", "locked")
    return not problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", required=True)
    ap.add_argument("--odak", type=int)
    ap.add_argument("--pozlama-us", type=int)
    ap.add_argument("--wb", type=int)
    ap.add_argument("--uygula", action="store_true", help="use the values saved by the last successful run")
    a = ap.parse_args(argv)
    values = {"odak": a.odak, "pozlama_us": a.pozlama_us, "wb": a.wb}
    if a.uygula:
        if any(v is not None for v in values.values()):
            ap.error("--uygula başka değerle birlikte verilmez")
        if not SAVED.exists():
            print("UYARI: kayıtlı kamera ayarı yok, kamera otomatik odakla çalışacak", file=sys.stderr)
            return 0
        values = json.loads(SAVED.read_text(encoding="utf-8"))
    elif a.odak is None:
        ap.error("--odak ya da --uygula gerekli")
    stream = None
    try:
        stream = subprocess.Popen(["v4l2-ctl", "-d", a.kamera, "--stream-mmap", "--stream-count=300"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)
        problems = apply(a.kamera, values)
    except (OSError, RuntimeError) as e:
        problems = [str(e)]
    finally:
        if stream is not None:
            stream.terminate()
            stream.wait()
    for p in problems:
        print(f"HATA: {p}", file=sys.stderr)
    if not problems and not a.uygula:
        SAVED.write_text(json.dumps(values), encoding="utf-8")
    print("FAIL kamera ayarı" if problems else "OK kamera ayarı kilitli")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
