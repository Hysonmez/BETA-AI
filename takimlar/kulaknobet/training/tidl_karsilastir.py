#!/usr/bin/env python3
"""Compile gate, part 2: FP32 (ONNX on CPU) vs INT8 (TIDL host emulation) on held-out windows (docs/07).

  source ~/t3/tidl_env.sh
  python training/tidl_karsilastir.py --derleme-ozet ~/t3/artifacts/kulaknobet_int8_derleme_ozet.json \
      --artifacts ~/t3/artifacts/kulaknobet_int8 \
      --pencereler ~/t3/data/itu_aris/pencereler.csv --split test \
      --norm run/normalizasyon.json --esik run/esik.json --rapor ~/t3/artifacts/karsilastirma.json \
      --gunluk ~/t3/challenge-01/docs_internal/GUNLUK.md

Gate: |F1_fp32 - F1_int8| <= 2 points AND cosine(logits_fp32, logits_int8) >= 0.99. Exit 0 pass, 3 fail.
FP32 runs in a separate subprocess (one TIDL session per process rule). Features use src/ozellik.py.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
import ozellik  # noqa: E402
from metrikler import kosinus, ozet_metrikler, softmax  # noqa: E402

F1_BOSLUK_PUAN = 2.0
KOSINUS_ESIK = 0.99


def ozellikleri_hazirla(pencereler: Path, split: str, norm_yolu: Path, en_fazla: int) -> tuple[np.ndarray, np.ndarray, list]:
    kok = pencereler.parent
    satirlar = []
    with open(pencereler, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:
                satirlar.append(r)
    satirlar.sort(key=lambda r: (r["file"], int(r["start_sample"])))
    if en_fazla and len(satirlar) > en_fazla:     # deterministic thinning
        satirlar = [satirlar[i] for i in np.linspace(0, len(satirlar) - 1, en_fazla).round().astype(int)]
    norm = ozellik.normalizasyon_yukle(norm_yolu)
    onbellek, G, y = {}, [], []
    for r in satirlar:
        if r["file"] not in onbellek:
            x, sr = ozellik.wav_oku(kok / r["file"])
            onbellek[r["file"]] = ozellik.yeniden_ornekle(x, sr) if sr != ozellik.SR else x
        b = int(r["start_sample"])
        G.append(ozellik.ozellik(onbellek[r["file"]][b:b + ozellik.PENCERE], norm)[0])
        y.append(int(r["label"] == "drone"))
    return np.stack(G).astype(np.float32), np.array(y), [(r["file"], r["start_sample"]) for r in satirlar]


def calistir(onnx: str, G: np.ndarray, saglayici: str, artifacts: str | None) -> tuple[np.ndarray, float]:
    import onnxruntime as rt
    if saglayici == "TIDL":
        sess = rt.InferenceSession(onnx, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                   provider_options=[{"artifacts_folder": artifacts, "debug_level": 0}, {}])
        if sess.get_providers()[0] != "TIDLExecutionProvider":
            raise RuntimeError(f"TIDL provider not active: {sess.get_providers()}")
    else:
        sess = rt.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    ad = sess.get_inputs()[0].name
    t = time.perf_counter()
    L = np.concatenate([sess.run(None, {ad: G[i:i + 1]})[0] for i in range(len(G))]).astype(np.float32)
    sure = (time.perf_counter() - t) / max(len(G), 1) * 1e3
    del sess
    return L, sure


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derleme-ozet", type=Path, help="*_derleme_ozet.json from derle.py (gives the compiled ONNX)")
    ap.add_argument("--onnx", type=Path, help="FP32 ONNX; must be the compiled graph (checked against --derleme-ozet)")
    ap.add_argument("--artifacts", type=Path, required=True)
    ap.add_argument("--pencereler", type=Path, required=True, help="pencereler.csv from veri_hazirla_itu.py")
    ap.add_argument("--split", default="test")
    ap.add_argument("--norm", type=Path, required=True)
    ap.add_argument("--esik", type=Path, required=True)
    ap.add_argument("--en-fazla", type=int, default=0, help="limit number of windows (0 = all)")
    ap.add_argument("--rapor", type=Path, required=True)
    ap.add_argument("--gunluk", type=Path, help="append a one-line result to this markdown log")
    ap.add_argument("--fp32-alt-surec", nargs=2, metavar=("GIRDI_NPY", "CIKTI_NPY"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    model_kimligi = ""
    if args.derleme_ozet and not args.fp32_alt_surec:
        from derle import derlenen_onnx
        args.onnx = derlenen_onnx(args.derleme_ozet, args.onnx)
        model_kimligi = json.loads(args.derleme_ozet.read_text(encoding="utf-8")).get("model_kimligi", "")
        for ad, yol in (("normalizasyon", args.norm), ("esik", args.esik)):
            k = json.loads(yol.read_text(encoding="utf-8")).get("model_kimligi", "")
            if k != model_kimligi:
                raise SystemExit(f"{yol} belongs to model {k!r}, compiled model is {model_kimligi!r}: use the "
                                 "normalizasyon.json/esik.json of the same training run")
    if args.onnx is None:
        raise SystemExit("give --derleme-ozet (preferred) or --onnx")
    if args.fp32_alt_surec:
        L, sure = calistir(str(args.onnx), np.load(args.fp32_alt_surec[0]), "CPU", None)
        np.save(args.fp32_alt_surec[1], L)
        print(json.dumps({"ms": sure}))
        return 0

    G, y, kimlik = ozellikleri_hazirla(args.pencereler, args.split, args.norm, args.en_fazla)
    esik = float(json.loads(args.esik.read_text(encoding="utf-8"))["esik"])
    print(f"[karsilastir] {len(y)} windows ({int(y.sum())} drone) from split '{args.split}', threshold {esik:.4f}")

    gecici = args.rapor.parent / (args.rapor.stem + "_gecici")
    gecici.mkdir(parents=True, exist_ok=True)
    np.save(gecici / "G.npy", G)
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--onnx", str(args.onnx), "--artifacts",
                        str(args.artifacts), "--pencereler", str(args.pencereler), "--norm", str(args.norm),
                        "--esik", str(args.esik), "--rapor", str(args.rapor),
                        "--fp32-alt-surec", str(gecici / "G.npy"), str(gecici / "L32.npy")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("FP32 subprocess failed")
    L32, ms32 = np.load(gecici / "L32.npy"), json.loads(r.stdout.strip().splitlines()[-1])["ms"]
    L8, ms8 = calistir(str(args.onnx), G, "TIDL", str(args.artifacts))

    p32, p8 = softmax(L32)[:, 1], softmax(L8)[:, 1]
    m32, m8 = ozet_metrikler(y, p32, esik), ozet_metrikler(y, p8, esik)
    tekil = [kosinus(a, b) for a, b in zip(L32, L8)]
    bosluk = abs(m32["f1"] - m8["f1"]) * 100.0
    cos = kosinus(L32, L8)
    gecti = bosluk <= F1_BOSLUK_PUAN and cos >= KOSINUS_ESIK
    rapor = {
        "tarih": dt.datetime.now().isoformat(timespec="seconds"), "onnx": str(args.onnx),
        "onnx_sha256": __import__("hashlib").sha256(Path(args.onnx).read_bytes()).hexdigest(),
        "model_kimligi": model_kimligi,
        "artifacts": str(args.artifacts), "split": args.split, "pencere": int(len(y)), "drone": int(y.sum()),
        "esik": esik, "f1_fp32": m32["f1"], "f1_int8": m8["f1"], "f1_bosluk_puan": bosluk,
        "dengeli_dogruluk_fp32": m32["dengeli_dogruluk"], "dengeli_dogruluk_int8": m8["dengeli_dogruluk"],
        "auc_fp32": m32["roc_auc"], "auc_int8": m8["roc_auc"],
        "logit_kosinus": cos, "logit_kosinus_pencere_min": float(np.min(tekil)),
        "logit_kosinus_pencere_ort": float(np.mean(tekil)), "max_abs_logit_fark": float(np.abs(L32 - L8).max()),
        "tahmin_uyumu": float(np.mean((p32 >= esik) == (p8 >= esik))),
        "ms_pencere_fp32_cpu_pc": ms32, "ms_pencere_int8_emulasyon_pc": ms8,
        "karisiklik_fp32": {k: m32[k] for k in ("tp", "fp", "tn", "fn")},
        "karisiklik_int8": {k: m8[k] for k in ("tp", "fp", "tn", "fn")},
        "kapi": {"f1_bosluk_max_puan": F1_BOSLUK_PUAN, "kosinus_min": KOSINUS_ESIK, "gecti": gecti},
    }
    args.rapor.write_text(json.dumps(rapor, indent=1) + "\n", encoding="utf-8")
    with open(args.rapor.with_suffix(".csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "baslangic", "gercek", "logit32_0", "logit32_1", "logit8_0", "logit8_1", "p32", "p8"])
        for (d, b), yy, a, c, q32, q8 in zip(kimlik, y, L32, L8, p32, p8):
            w.writerow([d, b, yy, *map(float, a), *map(float, c), float(q32), float(q8)])
    satir = (f"- {rapor['tarih']} compile gate (host emulation, {args.split}, n={len(y)}): F1 FP32 {m32['f1']:.4f} / "
             f"INT8 {m8['f1']:.4f} (gap {bosluk:.2f} pts), logit cosine {cos:.4f} (min/window "
             f"{rapor['logit_kosinus_pencere_min']:.4f}), agreement {rapor['tahmin_uyumu']:.4f} → "
             f"**{'PASSED' if gecti else 'FAILED'}**")
    print(satir)
    if args.gunluk:
        args.gunluk.parent.mkdir(parents=True, exist_ok=True)
        with open(args.gunluk, "a", encoding="utf-8") as f:
            f.write(satir + "\n")
    return 0 if gecti else 3


if __name__ == "__main__":
    sys.exit(main())
