"""ADR-0034 scorer: board acceptance of the hardware FIFO as the default IMU read mode (pre-registered rule).

    python3 scripts/fifo_default_score.py <folder> [--out karar.json] [--ozet OZET.md] [--allow-sim] [--rest-s S]

The folder is written by ``scripts/board_fifo_default_check.sh``:

    sensor_ariza/karar.json, sensor_ariza/ariza.jsonl[.gz]   A: ADR-0029 run (its own unchanged scorer wrote karar.json)
    dinlenme/izle.jsonl[.gz]                                 B: rest learn-and-monitor run (live --baseline)

A = the ADR-0029 verdict (K1-K4 applied unchanged by scripts/sensor_fault_gate.py), valid only if the run's
``identity`` record says ``imu_read_mode == "fifo"`` and ``sensor_chain == "dlpf"`` and the source is ``+inject``.
B = validity (real sensor, fifo, dlpf, baseline used, summary present), D1 ``summary.error`` null (else KALDI),
duration >= 0.98 x 1800 s (else EKSİK), D2 invalid windows <= 0.5 %, D3 zero anomaly events
(SUSPECTED_ANOMALY / ANOMALY transitions + DEVICE_ANOMALY records). FIFO resets and the other driver counters are
reported, never judged. Combined: KALDI if A or B KALDI, else EKSİK if A or B EKSİK, else GEÇTİ.

``--allow-sim`` (dry runs only) scores simulated-sensor logs (``dryrun-sim:`` source) so the script path can be
rehearsed; ``--rest-s`` (only with ``--allow-sim``) shortens the expected rest duration. Such a result is always
labelled "not a board measurement". Standard library only; nothing is measured here.

Exit code: 0 GEÇTİ, 1 KALDI, 3 EKSİK, 2 unreadable folder / bad arguments.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

PREREG_REST_S = 1800.0
MIN_DURATION_SHARE = 0.98
MAX_INVALID_SHARE = 0.005
ANOMALY_STATES = ("SUSPECTED_ANOMALY", "ANOMALY")
DRY_PREFIX = "dryrun-sim:"
RULE = ("ADR-0034 (pre-registered): A = ADR-0029 K1-K4 unchanged on a FIFO run (valid: identity imu_read_mode fifo, "
        "sensor_chain dlpf, +inject source); B = rest learn-and-monitor, valid: real sensor, fifo, dlpf, baseline used, "
        "summary present; D1 summary.error null (else KALDI); duration >= 0.98 x 1800 s (else EKSİK); D2 invalid "
        "windows / windows <= 0.005; D3 SUSPECTED_ANOMALY/ANOMALY transitions + DEVICE_ANOMALY records = 0. "
        "KALDI if A or B KALDI, else EKSİK if A or B EKSİK, else GEÇTİ. FIFO resets reported, not judged.")


def _read_jsonl(path: Path) -> List[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    out = []
    with opener(path, "rt", encoding="utf-8") as f:  # type: ignore[operator]
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"kind": "_unreadable"})
    return out


def _find_log(folder: Path, stem: str) -> Optional[Path]:
    for name in (f"{stem}.jsonl.gz", f"{stem}.jsonl"):
        if (folder / name).is_file():
            return folder / name
    return None


def _first(recs: List[dict], kind: str) -> Optional[dict]:
    return next((r for r in recs if r.get("kind") == kind), None)


def _real_source(src: str) -> bool:
    return not src.startswith(DRY_PREFIX) and "+inject" not in src and "+selftest" not in src


def score_a(folder: Path, allow_sim: bool) -> Dict[str, object]:
    """A: the ADR-0029 run, its verdict taken as is from its own scorer's karar.json."""
    d = folder / "sensor_ariza"
    res: Dict[str, object] = {"klasor": "sensor_ariza", "karar": "EKSİK", "gecersizlik": [], "kart_olcumu": False}
    why: List[str] = res["gecersizlik"]  # type: ignore[assignment]
    try:
        k = json.loads((d / "karar.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        why.append("sensor_ariza/karar.json yok ya da okunamıyor")
        return res
    log = _find_log(d, "ariza")
    ident = _first(_read_jsonl(log), "identity") if log else None
    if ident is None:
        why.append("ariza.jsonl içinde identity kaydı yok")
        return res
    src = str(ident.get("source") or "")
    res.update(adr0029_karar=k.get("karar"), kaynak=src, okuma_kipi=ident.get("imu_read_mode"),
               sensor_zinciri=ident.get("sensor_chain"),
               K3=(k.get("K3") or {}), K1_gecti={f: (v or {}).get("gecti") for f, v in (k.get("K1") or {}).items()})
    if ident.get("imu_read_mode") != "fifo":
        why.append(f"okuma kipi fifo değil: {ident.get('imu_read_mode')!r}")
    if ident.get("sensor_chain") != "dlpf":
        why.append(f"sensör zinciri dlpf değil: {ident.get('sensor_chain')!r}")
    if "+inject" not in src:
        why.append("kaynak +inject içermiyor")
    if src.startswith(DRY_PREFIX) and not allow_sim:
        why.append("simüle sensör (dryrun-sim:) kart koşusunda kabul edilmez")
    res["kart_olcumu"] = bool(ident.get("board_model")) and not src.startswith(DRY_PREFIX)
    if why:
        return res
    if k.get("karar") in ("GEÇTİ", "KALDI"):
        res["karar"] = k["karar"]
    else:
        why.append(f"ADR-0029 kararı okunamadı: {k.get('karar')!r}")
    return res


def score_b(folder: Path, allow_sim: bool, rest_s: float) -> Dict[str, object]:
    """B: rest learn-and-monitor run with FIFO (validity, D1-D3, report)."""
    d = folder / "dinlenme"
    res: Dict[str, object] = {"klasor": "dinlenme", "karar": "EKSİK", "gecersizlik": [], "kurallar": {},
                              "kart_olcumu": False, "beklenen_sure_s": rest_s}
    why: List[str] = res["gecersizlik"]  # type: ignore[assignment]
    log = _find_log(d, "izle")
    if log is None:
        why.append("dinlenme/izle.jsonl yok")
        return res
    recs = _read_jsonl(log)
    ident, summ = _first(recs, "identity"), _first(recs, "summary")
    if ident is None:
        why.append("identity kaydı yok")
        return res
    src = str(ident.get("source") or "")
    res.update(kaynak=src, okuma_kipi=ident.get("imu_read_mode"), sensor_zinciri=ident.get("sensor_chain"),
               arka_uc=ident.get("backend"), bozuk_satir=sum(1 for r in recs if r.get("kind") == "_unreadable"))
    if not _real_source(src.replace(DRY_PREFIX, "", 1) if allow_sim else src):
        why.append(f"kaynak gerçek sensör değil: {src!r}")
    if ident.get("imu_read_mode") != "fifo":
        why.append(f"okuma kipi fifo değil: {ident.get('imu_read_mode')!r}")
    if ident.get("sensor_chain") != "dlpf":
        why.append(f"sensör zinciri dlpf değil: {ident.get('sensor_chain')!r}")
    health = [r for r in recs if r.get("kind") == "health"]
    if not any(isinstance(h.get("device_baseline"), dict) for h in health):
        why.append("taban kullanılmadı (health kayıtlarında device_baseline yok)")
    res["kart_olcumu"] = bool(ident.get("board_model")) and not src.startswith(DRY_PREFIX)
    if summ is None:
        why.append("summary kaydı yok (koşu yarıda kesildi)")
        return res

    events = [r for r in recs if r.get("kind") == "event"]
    st_counts = Counter(str(e.get("state")) for e in events)
    n_anom = sum(st_counts.get(s, 0) for s in ANOMALY_STATES)
    n_dev = sum(1 for r in recs if r.get("kind") == "device" and r.get("state") == "DEVICE_ANOMALY")
    reasons: Counter = Counter()
    for r in recs:
        if r.get("kind") == "window" and r.get("valid") is False:
            reasons.update(r.get("issues") or ["(neden yok)"])
    windows = summ.get("windows")
    invalid = summ.get("invalid_windows")
    elapsed = summ.get("elapsed_s")
    sst = summ.get("sensor_stats") or {}
    samples = summ.get("samples")
    rate = (float(samples) / float(elapsed)) if isinstance(samples, (int, float)) and elapsed else None
    resets = sst.get("fifo_resets")
    res["rapor"] = {
        "sure_s": elapsed, "pencere": windows, "gecersiz_pencere": invalid,
        "gecersiz_nedenleri": dict(reasons), "sensor_invalid_olayi": st_counts.get("SENSOR_INVALID", 0),
        "olay_durumlari": dict(st_counts), "novel_pattern": sum(1 for r in recs if r.get("kind") == "novelty"
                                                                and r.get("state") == "NOVEL_PATTERN"),
        "window_resets": summ.get("window_resets"), "sensor_stats": sst,
        "fifo_sifirlama_100s": (100.0 * resets / float(elapsed)) if isinstance(resets, (int, float)) and elapsed
        else None,
        "etkin_hiz_hz": rate, "infer_p99_ms": summ.get("infer_p99_ms"), "e2e_p99_ms": summ.get("e2e_p99_ms"),
        "peak_rss_mb": summ.get("peak_rss_mb"), "summary_error": summ.get("error"),
    }
    if why:
        return res
    kur: Dict[str, Dict[str, object]] = res["kurallar"]  # type: ignore[assignment]
    kur["D1"] = {"gecti": summ.get("error") is None, "hata": summ.get("error")}
    if not kur["D1"]["gecti"]:
        res["karar"] = "KALDI"  # an observed failure (the run stopped on a sensor error), not a measurement gap
        return res
    if not isinstance(elapsed, (int, float)) or elapsed < MIN_DURATION_SHARE * rest_s:
        why.append(f"süre {elapsed!r} s < {MIN_DURATION_SHARE} x {rest_s:g} s (koşu dışarıdan kesildi)")
        return res
    if not isinstance(windows, (int, float)) or windows <= 0 or not isinstance(invalid, (int, float)):
        why.append("summary.windows / invalid_windows sayı değil")
        return res
    share = float(invalid) / float(windows)
    kur["D2"] = {"gecti": share <= MAX_INVALID_SHARE, "gecersiz_oran": share, "sinir": MAX_INVALID_SHARE}
    kur["D3"] = {"gecti": n_anom + n_dev == 0, "suspected_anomaly_anomaly": n_anom, "device_anomaly": n_dev}
    res["karar"] = "GEÇTİ" if all(v["gecti"] for v in kur.values()) else "KALDI"
    return res


def score(folder: Path, allow_sim: bool = False, rest_s: float = PREREG_REST_S) -> Dict[str, object]:
    if not folder.is_dir():
        raise OSError(f"klasör yok: {folder}")
    a = score_a(folder, allow_sim)
    b = score_b(folder, allow_sim, rest_s)
    parts = (a["karar"], b["karar"])
    karar = "KALDI" if "KALDI" in parts else ("EKSİK" if "EKSİK" in parts else "GEÇTİ")
    board = bool(a.get("kart_olcumu")) and bool(b.get("kart_olcumu"))
    return {"arac": "scripts/fifo_default_score.py", "adr": "docs/adr/0034-fifo-default-read-mode.md", "kural": RULE,
            "A_adr0029_fifo": a, "B_dinlenme_ogren_izle": b, "karar": karar, "kart_olcumu": board,
            "kaynak": "kart (gerçek sensör)" if board else "SİMÜLASYON / kart sonucu değil"}


def _fmt(v, nd=2) -> str:
    if isinstance(v, bool) or v is None:
        return "–" if v is None else str(v)
    if isinstance(v, float) and nd == 0:
        return str(int(round(v)))
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def ozet_md(k: Dict[str, object]) -> str:
    a: Dict = k["A_adr0029_fifo"]  # type: ignore[assignment]
    b: Dict = k["B_dinlenme_ogren_izle"]  # type: ignore[assignment]
    rp: Dict = b.get("rapor") or {}
    sst: Dict = rp.get("sensor_stats") or {}
    lines = ["# ADR-0034 FIFO varsayılan okuma kipi: kart kabul protokolü", ""]
    if not k["kart_olcumu"]:
        lines += ["**SİMÜLASYON / KURU ÇALIŞTIRMA: bu klasör O1 ölçümü DEĞİLDİR.**", ""]
    lines += [f"**Karar: {k['karar']}** (A: {a['karar']}, B: {b['karar']}). Kaynak: {k['kaynak']}.", "",
              "| Bölüm | Karar | Ayrıntı |", "|---|---|---|"]
    k3 = a.get("K3") or {}
    k3s = "; ".join(f"K3 {ph} {'geçti' if (k3.get(ph) or {}).get('gecti') else 'KALDI'} "
                    f"{(k3.get(ph) or {}).get('alarmlar')}" for ph in ("once", "sonra") if ph in k3)
    lines.append(f"| A. ADR-0029 FIFO ile yeni koşu (K1–K4 değişmeden) | {a['karar']} | okuma kipi "
                 f"{a.get('okuma_kipi')}; ADR-0029 kararı {a.get('adr0029_karar')}; K1 {a.get('K1_gecti')}; "
                 f"{k3s or '–'} |")
    kur = b.get("kurallar") or {}
    d = "; ".join(f"{n} {'geçti' if v.get('gecti') else 'KALDI'}" for n, v in kur.items())
    lines.append(f"| B. Dinlenme öğren-izle ({_fmt(b.get('beklenen_sure_s'), 0)} s, FIFO) | {b['karar']} | "
                 f"{d or '–'}; geçersiz {_fmt(rp.get('gecersiz_pencere'), 0)} / {_fmt(rp.get('pencere'), 0)}; anomali "
                 f"{(kur.get('D3') or {}).get('suspected_anomaly_anomaly')} + cihaz "
                 f"{(kur.get('D3') or {}).get('device_anomaly')} |")
    for part, name in ((a, "A"), (b, "B")):
        if part.get("gecersizlik"):
            lines.append(f"\n{name} geçerlilik sorunları: " + "; ".join(part["gecersizlik"]))
    lines += ["", "Rapor (karara girmez, B):", "",
              f"- Süre {_fmt(rp.get('sure_s'), 1)} s, etkin hız {_fmt(rp.get('etkin_hiz_hz'))} Hz, "
              f"`SENSOR_INVALID` olayı {rp.get('sensor_invalid_olayi')}, tampon sıfırlama {rp.get('window_resets')}, "
              f"geçersizlik nedenleri {json.dumps(rp.get('gecersiz_nedenleri') or {}, ensure_ascii=False)}.",
              f"- Sürücü: FIFO sıfırlama {sst.get('fifo_resets')} (100 s'de {_fmt(rp.get('fifo_sifirlama_100s'))}), "
              f"hız arızası {sst.get('rate_faults')}, okuma hatası {sst.get('read_errors')}, kayıp "
              f"{sst.get('dropped')}, geç {sst.get('late')}, yinelenen {sst.get('duplicates')}, zaman damgası "
              f"yeniden bağlama {sst.get('timestamp_reanchors')}.",
              f"- `NOVEL_PATTERN` {rp.get('novel_pattern')}; çıkarım p99 {_fmt(rp.get('infer_p99_ms'))} ms, uçtan uca "
              f"p99 {_fmt(rp.get('e2e_p99_ms'))} ms, en yüksek RSS {_fmt(rp.get('peak_rss_mb'), 1)} MB.", "",
              "Kural: docs/adr/0034-fifo-default-read-mode.md. Ayrıntı: karar.json; A'nın kendi kararı "
              "sensor_ariza/karar.json (ADR-0029).", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ADR-0034 scorer")
    ap.add_argument("folder")
    ap.add_argument("--out", default=None, help="karar.json (default: <folder>/karar.json)")
    ap.add_argument("--ozet", default=None, help="OZET.md (default: <folder>/OZET.md)")
    ap.add_argument("--allow-sim", action="store_true", help="dry runs only: score simulated-sensor logs")
    ap.add_argument("--rest-s", type=float, default=PREREG_REST_S, help="dry runs only (with --allow-sim)")
    a = ap.parse_args(argv)
    if a.rest_s != PREREG_REST_S and not a.allow_sim:
        print(f"[fifo_default_score] HATA: --rest-s yalnızca --allow-sim ile (ön kayıt {PREREG_REST_S:g} s)")
        return 2
    if not a.rest_s > 0:
        print("[fifo_default_score] HATA: --rest-s > 0 olmalı")
        return 2
    folder = Path(a.folder)
    try:
        k = score(folder, allow_sim=a.allow_sim, rest_s=a.rest_s)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[fifo_default_score] HATA: {exc}")
        return 2
    Path(a.out or folder / "karar.json").write_text(json.dumps(k, indent=1, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    Path(a.ozet or folder / "OZET.md").write_text(ozet_md(k), encoding="utf-8")
    ka: Dict = k["A_adr0029_fifo"]  # type: ignore[assignment]
    kb: Dict = k["B_dinlenme_ogren_izle"]  # type: ignore[assignment]
    print(f"[fifo_default_score] karar {k['karar']} (A {ka['karar']}, B {kb['karar']}; {k['kaynak']})")
    return {"GEÇTİ": 0, "KALDI": 1}.get(str(k["karar"]), 3)


if __name__ == "__main__":
    raise SystemExit(main())
