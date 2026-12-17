#!/usr/bin/env python3
"""Compile model.onnx to TIDL INT8 artifacts with edgeai-tidl-tools 11_00_06_00 (WSL, x86 only).

Run after:  source ~/t3/tidl_env.sh   (exports SOC=am67a, TIDL_TOOLS_PATH, LD_LIBRARY_PATH; python from TI's env)

  # real compile gate (trained model + 200 real calibration windows from egit.py)
  python training/derle.py --onnx run/model.onnx --calib run/calib_200.npy --cikis ~/t3/artifacts/kulaknobet_int8

  # Step-2 smoke test (operator support only): random-weight CNN + random normalised inputs
  python training/derle.py --rastgele-model --rastgele-calib 50 --cikis ~/t3/artifacts/smoke_int8

The compile runs in a child process so the native TIDL log (printed by C code, not Python) is captured into
<cikis>/../<name>_derleme.log. Gate: 'Final number of subgraphs created are : 1' and
'Offloaded Nodes - N, Total Nodes - N'. Exit code 0 = gate passed, 3 = gate failed, other = error.

Option names are those of examples/osrt_python/common_utils.py at tag 11_00_06_00 (see docs_internal/TIDL_NOTES.md);
anything else can be added with --secenek '{"advanced_options:...": value}'.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BURASI = Path(__file__).resolve().parent
C7X_FIRMWARE = "11_00_00_00"     # frozen decision (CLAUDE.md §4); never compile with tools 11_00_08_00
BEKLENEN_TAG = "11_00_06_00"


def sha256(yol: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def derlenen_onnx(ozet_yolu: Path, verilen: Path | None = None) -> Path:
    """Return the ONNX file that was actually compiled (from *_derleme_ozet.json), verifying its sha256.
    Refuses a different file: artifacts and graph must come from the same compile."""
    ozet = json.loads(Path(ozet_yolu).read_text(encoding="utf-8"))
    yol = Path(ozet["onnx"])
    if sha256(yol) != ozet["onnx_sha256"]:
        raise SystemExit(f"{yol} changed since it was compiled (sha256 mismatch)")
    if verilen is not None and sha256(Path(verilen)) != ozet["onnx_sha256"]:
        raise SystemExit(f"{verilen} is not the graph that was compiled; use {yol}")
    return yol


def kapi_dogrula(ozet_yolu: Path, karsilastirma_yolu: Path | None) -> dict:
    """The full upload gate: compile gate (1 subgraph, all nodes offloaded) from derle.py AND host-emulation gate
    (F1 gap <= 2 pts, logit cosine >= 0.99) from tidl_karsilastir.py, both for the same compiled ONNX (sha256)."""
    ozet = json.loads(Path(ozet_yolu).read_text(encoding="utf-8"))
    if not ozet.get("kapi_gecti"):
        raise SystemExit("compile gate (subgraphs / offloaded nodes) not passed")
    if karsilastirma_yolu is None:
        raise SystemExit("--karsilastirma (tidl_karsilastir.py report) required: host-emulation gate")
    k = json.loads(Path(karsilastirma_yolu).read_text(encoding="utf-8"))
    if k.get("onnx_sha256") != ozet.get("onnx_sha256"):
        raise SystemExit("comparison report was made with a different ONNX than the compiled one")
    if not k.get("kapi", {}).get("gecti"):
        raise SystemExit(f"host-emulation gate not passed (F1 gap {k.get('f1_bosluk_puan')}, cosine {k.get('logit_kosinus')})")
    derlenen_onnx(ozet_yolu)
    return ozet


def derleme_secenekleri(args, cikis: Path) -> dict:
    s = {
        "tidl_tools_path": args.tidl_tools,
        "artifacts_folder": str(cikis),
        "tensor_bits": args.tensor_bits,
        "accuracy_level": args.accuracy_level,
        "debug_level": args.debug_level,
        "advanced_options:calibration_frames": args.calib_kare,
        "advanced_options:calibration_iterations": args.calib_iterasyon,
        "advanced_options:c7x_firmware_version": C7X_FIRMWARE,
        "deny_list": "",
    }
    if args.secenek:
        s.update(json.loads(args.secenek))
    return s


def ic_derle(args) -> int:
    """Child process: the actual compile (all native output goes to our stdout -> captured by the parent)."""
    import numpy as np
    import onnxruntime as rt

    cikis = Path(args.cikis)
    if cikis.exists():
        shutil.rmtree(cikis)          # TIDL must not reuse stale artifacts
    cikis.mkdir(parents=True)
    calib = np.load(args.calib, allow_pickle=False).astype(np.float32)
    if calib.ndim != 4 or calib.shape[1:] != (1, 96, 64):
        raise ValueError(f"calibration array must be (N,1,96,64), got {calib.shape}")
    n = min(args.calib_kare, len(calib))
    args.calib_kare = n
    secenek = derleme_secenekleri(args, cikis)
    print("[derle] onnxruntime", rt.__file__, rt.__version__, rt.get_available_providers(), flush=True)
    print("[derle] options", json.dumps(secenek, indent=1), flush=True)
    so = rt.SessionOptions()
    sess = rt.InferenceSession(args.onnx, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                               provider_options=[secenek, {}], sess_options=so)
    ad = sess.get_inputs()[0].name
    t = time.time()
    for i in range(n):
        sess.run(None, {ad: calib[i:i + 1]})
    print(f"[derle] fed {n} calibration frames in {time.time() - t:.1f} s", flush=True)
    del sess
    return 0


def tee_calistir(komut: list[str], log_yolu: Path) -> int:
    with open(log_yolu, "w", encoding="utf-8", errors="replace") as log:
        p = subprocess.Popen(komut, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for satir in p.stdout:
            sys.stdout.write(satir)
            log.write(satir)
        return p.wait()


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def log_incele(metin: str, onnx_dugum: int | None = None) -> dict:
    """Parse the compile log. 11_00_06_00 prints a 'Subgraph Information Summary' table:
         | C7x | <nodes> | <subgraphs> |
         | CPU | <nodes> | x           |
    Older tags print 'Final number of subgraphs created are : N' / 'Offloaded Nodes - A, Total Nodes - B'
    (kept as fallback). If onnx_dugum is given, the total must equal the ONNX graph's node count."""
    metin = ANSI.sub("", metin)
    c7x = re.findall(r"^\|\s*C7x\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", metin, re.M)
    cpu = re.findall(r"^\|\s*CPU\s*\|\s*(\d+)\s*\|", metin, re.M)
    if c7x and cpu:
        alt, aktarilan = int(c7x[-1][1]), int(c7x[-1][0])
        toplam = aktarilan + int(cpu[-1])
        kaynak = "summary_table"
    else:
        a = re.findall(r"Final number of subgraphs created are\s*:\s*(\d+)", metin)
        o = re.findall(r"Offloaded Nodes\s*-\s*(\d+)\s*,\s*Total Nodes\s*-\s*(\d+)", metin)
        alt = int(a[-1]) if a else None
        aktarilan, toplam = (int(o[-1][0]), int(o[-1][1])) if o else (None, None)
        kaynak = "offloaded_line" if o else None
    sonuc = {"alt_grafik": alt, "aktarilan_dugum": aktarilan, "toplam_dugum": toplam, "onnx_dugum": onnx_dugum,
             "log_bicimi": kaynak, "derleme_basarili": "Subgraph Compiled Successfully" in metin}
    sonuc["kapi_gecti"] = bool(alt == 1 and aktarilan is not None and aktarilan == toplam
                               and (onnx_dugum is None or toplam == onnx_dugum) and sonuc["derleme_basarili"])
    return sonuc


def araclari_kontrol(tidl_tools: str) -> dict:
    """Record which edgeai-tidl-tools checkout/tag produced the artifacts (refuse 11_00_08_00)."""
    bilgi = {"tidl_tools_path": tidl_tools}
    for aday in [Path(tidl_tools)] + list(Path(tidl_tools).parents)[:4]:
        if (aday / ".git").exists():
            r = subprocess.run(["git", "describe", "--tags", "--always"], cwd=aday, capture_output=True, text=True)
            bilgi["git_tag"] = r.stdout.strip()
            break
    if "11_00_08" in json.dumps(bilgi):
        raise SystemExit("edgeai-tidl-tools 11_00_08_00 detected: artifacts would fail on the O1. Use 11_00_06_00.")
    if bilgi.get("git_tag") and BEKLENEN_TAG not in bilgi["git_tag"]:
        print(f"[uyari] tidl-tools checkout is '{bilgi['git_tag']}', expected {BEKLENEN_TAG}", flush=True)
    return bilgi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--cikis", type=Path, required=True, help="artifacts folder (recreated)")
    ap.add_argument("--tidl-tools", default=os.environ.get("TIDL_TOOLS_PATH", ""))
    ap.add_argument("--tensor-bits", type=int, default=8)
    ap.add_argument("--accuracy-level", type=int, default=1)
    ap.add_argument("--debug-level", type=int, default=1)
    ap.add_argument("--calib-kare", type=int, default=200)
    ap.add_argument("--calib-iterasyon", type=int, default=10)
    ap.add_argument("--secenek", help="extra/override options as JSON")
    ap.add_argument("--onnxsim-yok", action="store_true", help="do not run onnxsim before compiling")
    ap.add_argument("--rastgele-model", action="store_true", help="smoke test: export a random-weight CNN")
    ap.add_argument("--rastgele-calib", type=int, default=0, metavar="N", help="smoke test: N random N(0,1) inputs")
    ap.add_argument("--ic", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.ic:
        return ic_derle(args)

    if not args.tidl_tools or not Path(args.tidl_tools).is_dir():
        raise SystemExit("TIDL_TOOLS_PATH not set: run `source ~/t3/tidl_env.sh` first")
    araclar = araclari_kontrol(args.tidl_tools)
    cikis = args.cikis.resolve()
    hazirlik = cikis.parent / f"{cikis.name}_girdi"
    hazirlik.mkdir(parents=True, exist_ok=True)

    import numpy as np
    if args.rastgele_model:
        sys.path.insert(0, str(BURASI))
        import torch
        from model import KulakNobetCNN, onnx_aktar
        torch.manual_seed(0)
        args.onnx = onnx_aktar(KulakNobetCNN().eval(), hazirlik / "model_rastgele.onnx")
    if args.rastgele_calib:
        rng = np.random.default_rng(0)
        args.calib = hazirlik / "calib_rastgele.npy"
        np.save(args.calib, rng.standard_normal((args.rastgele_calib, 1, 96, 64)).astype(np.float32), allow_pickle=False)
    if not args.onnx or not args.calib:
        raise SystemExit("--onnx and --calib are required (or --rastgele-model / --rastgele-calib for the smoke test)")

    # The exact graph that is compiled becomes the canonical model.onnx shipped next to the artifacts
    # (TIDL pairs artifacts with the graph passed at runtime; never ship a different export/simplification).
    import onnx
    m = onnx.load(str(Path(args.onnx).resolve()))
    meta = {p.key: p.value for p in m.metadata_props}
    if not args.onnxsim_yok:
        from onnxsim import simplify
        m, ok = simplify(m)
        if not ok:
            raise SystemExit("onnxsim check failed")
        del m.metadata_props[:]
        for k, v in meta.items():
            e = m.metadata_props.add()
            e.key, e.value = k, v
    onnx_derlenen = cikis.parent / f"{cikis.name}_model.onnx"
    onnx.save(m, str(onnx_derlenen))

    log_yolu = cikis.parent / f"{cikis.name}_derleme.log"
    komut = [sys.executable, str(Path(__file__).resolve()), "--ic", "--onnx", str(onnx_derlenen),
             "--calib", str(Path(args.calib).resolve()), "--cikis", str(cikis), "--tidl-tools", args.tidl_tools,
             "--tensor-bits", str(args.tensor_bits), "--accuracy-level", str(args.accuracy_level),
             "--debug-level", str(args.debug_level), "--calib-kare", str(args.calib_kare),
             "--calib-iterasyon", str(args.calib_iterasyon)] + (["--secenek", args.secenek] if args.secenek else [])
    t = time.time()
    kod = tee_calistir(komut, log_yolu)
    sonuc = log_incele(log_yolu.read_text(encoding="utf-8", errors="replace"), onnx_dugum=len(m.graph.node))
    bin_dosyalari = sorted(cikis.glob("*tidl_net.bin")) if cikis.is_dir() else []
    basliklar = {p.name: p.read_bytes()[:4][::-1].hex() for p in bin_dosyalari}   # little-endian u32 as hex
    ozet = {"onnx": str(onnx_derlenen), "onnx_sha256": sha256(onnx_derlenen),
            "model_kimligi": meta.get("model_kimligi", ""), "calib": str(args.calib), "artifacts": str(cikis), "cikis_kodu": kod,
            "sure_s": round(time.time() - t, 1), **sonuc, "artifact_dosyalari": sorted(p.name for p in cikis.iterdir())
            if cikis.is_dir() else [], "net_bin_baslik_hex": basliklar, "araclar": araclar,
            "secenekler": derleme_secenekleri(args, cikis), "log": str(log_yolu)}
    (cikis.parent / f"{cikis.name}_derleme_ozet.json").write_text(json.dumps(ozet, indent=1) + "\n", encoding="utf-8")
    print("\n[derle] ==== summary ====")
    print(f"[derle] subgraphs={sonuc['alt_grafik']} offloaded={sonuc['aktarilan_dugum']} total={sonuc['toplam_dugum']} "
          f"header={basliklar} exit={kod}")
    print(f"[derle] GATE {'PASSED' if sonuc['kapi_gecti'] and kod == 0 else 'FAILED'}  (log: {log_yolu})")
    if kod != 0:
        return kod
    return 0 if sonuc["kapi_gecti"] else 3


if __name__ == "__main__":
    sys.exit(main())
