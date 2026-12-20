"""ADR-0026 rule D on the O1: TIDL vs CPU argmax agreement on shipped validation windows, and the verdict.

    python3 scripts/wide_model_check.py agree --model-dir <dir> --windows val_windows.npy --labels val_labels.npy \
        --out uyum_<id>.json [--probe-timeout 180]
    python3 scripts/wide_model_check.py verdict --perf genis_perf.json --agree uyum_<id>.json --candidate <id> \
        --out karar.json [--ozet OZET.md]

``agree``: the raw windows [N, 128, 6] are normalised with the model's own manifest (mean/std, accel DC removal)
exactly like the runtime, then every window goes through the TIDL session (``tiny_aero.inference.OnnxModel``,
backend tidl, artifact hashes checked) and the FP32 CPU session of the same ONNX file, one window per call
(batch 1). Written: argmax agreement, max/mean |logit difference|, per-class agreement, and (information only,
validation data) the accuracy of both against the labels. In a dry run (TINY_AERO_DRY_RUN=1) TIDL is never
tried: only the CPU half is written and the file says it is not a board result.

``verdict``: rule D, fixed in docs/adr/0026-wide-model-accelerator.md before any measurement:
  TIDL p50 < CPU p50 (batch 1, idle, scripts/tidl_perf.py variant loop) AND board TIDL vs CPU argmax agreement
  >= 0.98. Valid only when the perf file is an O1 TIDL measurement (``o1_tidl_olcumu``) and the agreement file
  has a TIDL half; otherwise the verdict is "not a rule-D result" (``gecti`` null).
Needs only numpy + onnxruntime (board image); never installs anything.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

BOARD_AGREEMENT_MIN = 0.98  # ADR-0026 rule D (same constant as training/wide_model.py)
DRY_NOTE = "KURU ÇALIŞTIRMA: TIDL denenmedi; bu dosya O1 sonucu ve ADR-0026 (D) sonucu DEĞİLDİR"


def _dry() -> bool:
    return os.environ.get("TINY_AERO_DRY_RUN") == "1"


def _board_model() -> Optional[str]:
    try:
        return Path("/proc/device-tree/model").read_bytes().replace(b"\0", b"").decode(errors="replace").strip()
    except OSError:
        return None


def agreement(ref: np.ndarray, out: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """CPU (ref) vs TIDL (out) logits [N, C]."""
    ref = np.asarray(ref, np.float64).reshape(len(ref), -1)
    out = np.asarray(out, np.float64).reshape(len(out), -1)
    d = np.abs(ref - out)
    span = float(ref.max() - ref.min()) or 1.0
    pr, po = ref.argmax(1), out.argmax(1)
    res: Dict[str, Any] = {"n": int(len(ref)), "argmax_agreement": float(np.mean(pr == po)),
                           "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                           "max_abs_diff_rel_to_logit_range": float(d.max() / span),
                           "argmax_class_counts_cpu": np.bincount(pr, minlength=ref.shape[1]).tolist(),
                           "argmax_class_counts_tidl": np.bincount(po, minlength=ref.shape[1]).tolist()}
    if labels is not None:
        y = np.asarray(labels).reshape(-1)
        res["sinif_basina_uyum"] = {int(k): float(np.mean(pr[y == k] == po[y == k])) for k in np.unique(y)}
        res["dogruluk_cpu"] = float(np.mean(pr == y))
        res["dogruluk_tidl"] = float(np.mean(po == y))
    return res


def cmd_agree(a) -> int:
    from tiny_aero.inference import BackendUnavailable, OnnxModel
    from tiny_aero.preprocessing import batch_to_input

    x_raw = np.load(a.windows).astype(np.float32)
    y = np.load(a.labels) if a.labels else None
    cpu = OnnxModel(Path(a.model_dir), backend="cpu")
    m = cpu.manifest
    x = batch_to_input(x_raw, np.asarray(m.norm_mean), np.asarray(m.norm_std), bool(m.accel_dc_removal))
    ref = np.concatenate([cpu.logits(x[i:i + 1]) for i in range(len(x))])
    out: Dict[str, Any] = {"model": m.model_version, "dizin": Path(a.model_dir).name, "pencere": int(len(x)),
                           "girdi": "doğrulama bölmesinden ham pencereler, modelin manifestiyle normalize; batch 1",
                           "ortam": {"kart_modeli": _board_model(), "mimari": platform.machine(),
                                     "kuru_calistirma": _dry()},
                           "cpu": {"durum": "olculdu", "saglayicilar": cpu.info.session_providers}}
    if y is not None:
        out["cpu"]["dogruluk"] = float(np.mean(ref.argmax(1) == y))
    if _dry():
        out["tidl"] = {"durum": "atlandı", "neden": "kuru çalıştırma (TINY_AERO_DRY_RUN=1): TIDL denenmez"}
        out["uyari"] = DRY_NOTE
    else:
        try:
            t = OnnxModel(Path(a.model_dir), backend="tidl", probe_timeout_s=a.probe_timeout)
            emu = np.concatenate([t.logits(x[i:i + 1]) for i in range(len(x))])
            out["tidl"] = {"durum": "olculdu", "saglayicilar": t.info.session_providers}
            out["uyum"] = agreement(ref, emu, y)
        except BackendUnavailable as exc:
            out["tidl"] = {"durum": "yok", "neden": str(exc)}
        except Exception as exc:  # a provider error is a result, never a silent CPU fallback
            out["tidl"] = {"durum": "hata", "neden": f"{type(exc).__name__}: {exc}"}
    out["o1_tidl_olcumu"] = bool(out["tidl"].get("durum") == "olculdu" and not _dry()
                                 and platform.machine() == "aarch64" and out["ortam"]["kart_modeli"])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    u = out.get("uyum") or {}
    print(f"[uyum] {out['model']}: CPU tamam; TIDL {out['tidl']['durum']}"
          + (f", argmax uyumu {u['argmax_agreement']:.4f}" if u else ""))
    return 0


def _variant(perf: Dict[str, Any], vid: str) -> Optional[Dict[str, Any]]:
    for v in perf.get("varyantlar") or []:
        if v.get("id") == vid:
            return v
    return None


def verdict(perf: Dict[str, Any], agree: Dict[str, Any], candidate: str, informational: bool = False) -> Dict[str, Any]:
    """``informational``: the candidate did not pass rules A-C off-board, so D is measured for information only
    and cannot change the decision (docs/adr/0026: no optional model folder)."""
    v = _variant(perf, candidate) or {}
    ab = v.get("arka_uclar") or {}
    t, c = (ab.get("tidl") or {}), (ab.get("cpu") or {})
    tp50 = ((t.get("bosta") or {}).get("p50_ms") if t.get("durum") == "olculdu" else None)
    cp50 = ((c.get("bosta") or {}).get("p50_ms") if c.get("durum") == "olculdu" else None)
    u = agree.get("uyum") or {}
    ag = u.get("argmax_agreement")
    valid_perf = bool(perf.get("o1_tidl_olcumu")) and tp50 is not None and cp50 is not None
    valid_agree = bool(agree.get("o1_tidl_olcumu")) and ag is not None
    checks = {
        "gecikme": {"tidl_p50_ms": tp50, "cpu_p50_ms": cp50, "kosul": "TIDL p50 < CPU p50 (batch 1, boşta)",
                    "gecerli": valid_perf, "gecti": (tp50 < cp50) if valid_perf else None},
        "uyum": {"argmax_uyumu": ag, "esik": BOARD_AGREEMENT_MIN, "n": u.get("n"), "gecerli": valid_agree,
                 "gecti": (ag >= BOARD_AGREEMENT_MIN) if valid_agree else None},
    }
    valid = valid_perf and valid_agree
    out = {"adr": "docs/adr/0026-wide-model-accelerator.md", "kural": "D", "aday": candidate, "kontroller": checks,
           "gecerli": valid, "gecti": (checks["gecikme"]["gecti"] and checks["uyum"]["gecti"]) if valid else None}
    if informational:
        out["bilgi_amacli"] = True
        out["not"] = ("aday kart dışı A–C kuralını geçmedi (ADR-0026 sonucu olumsuz); bu ölçüm yalnızca bilgi "
                      "amaçlıdır, karar ve jüri modeli değişmez")
    if not valid:
        out["uyari"] = ("geçerli bir O1 TIDL ölçümü yok (kuru çalıştırma, kart dışı ya da TIDL açılmadı): "
                        "bu dosya ADR-0026 (D) sonucu DEĞİLDİR")
    return out


def ozet(k: Dict[str, Any]) -> str:
    g, u = k["kontroller"]["gecikme"], k["kontroller"]["uyum"]

    def f(v, fmt="{:.4f}"):
        return "–" if v is None else fmt.format(v)

    head = ("**ADR-0026 (D): " + ("GEÇTİ" if k["gecti"] else "GEÇMEDİ") + "**" if k["gecerli"]
            else "**ADR-0026 (D): sonuç yok (geçerli O1 TIDL ölçümü değil)**")
    if k.get("bilgi_amacli"):
        head += " (bilgi amaçlı; aday A–C'yi geçmedi, karar değişmez)"
    lines = [f"# ADR-0026 kart denetimi: {k['aday']}", "", head, "",
             "| Kontrol | Değer | Koşul | Sonuç |", "|---|---|---|---|",
             f"| Gecikme (boşta, batch 1) | TIDL {f(g['tidl_p50_ms'])} ↔ CPU {f(g['cpu_p50_ms'])} ms | {g['kosul']} | "
             f"{f(g['gecti'], '{}')} |",
             f"| TIDL ↔ CPU argmax uyumu | {f(u['argmax_uyumu'])} (n={u['n']}) | ≥ {u['esik']} | {f(u['gecti'], '{}')} |",
             ""]
    if k.get("not"):
        lines += [k["not"], ""]
    if k.get("uyari"):
        lines += [k["uyari"], ""]
    return "\n".join(lines)


def cmd_verdict(a) -> int:
    perf = json.loads(Path(a.perf).read_text()) if Path(a.perf).is_file() else {}
    agree = json.loads(Path(a.agree).read_text()) if Path(a.agree).is_file() else {}
    k = verdict(perf, agree, a.candidate, a.informational)
    Path(a.out).write_text(json.dumps(k, ensure_ascii=False, indent=1) + "\n")
    if a.ozet:
        Path(a.ozet).write_text(ozet(k), encoding="utf-8")
    print(ozet(k).splitlines()[2])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("agree")
    g.add_argument("--model-dir", required=True)
    g.add_argument("--windows", required=True)
    g.add_argument("--labels", default=None)
    g.add_argument("--out", required=True)
    g.add_argument("--probe-timeout", type=float, default=180.0)
    v = sp.add_parser("verdict")
    v.add_argument("--perf", required=True)
    v.add_argument("--agree", required=True)
    v.add_argument("--candidate", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--ozet", default=None)
    v.add_argument("--informational", action="store_true", help="candidate failed A-C: D for information only")
    a = ap.parse_args(argv)
    return cmd_agree(a) if a.cmd == "agree" else cmd_verdict(a)


if __name__ == "__main__":
    sys.exit(main())
