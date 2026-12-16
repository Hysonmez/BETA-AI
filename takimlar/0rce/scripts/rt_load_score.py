"""ADR-0031 scorer: applies the pre-registered rule (G1-G6 cell validity, R1-R4) to a board_rt_load_check.sh folder.

    python3 scripts/rt_load_score.py <folder> [--out karar.json] [--ozet OZET.md] [--allow-sim]

The folder holds ``matris.json`` (written by the board script: cores, inference core, load cores, seconds, RT
priority, dry-run flag), one live log per cell ``<bosta|yuk>_<tidl|cpu>_<varsayilan|rt>.jsonl[.gz]`` and, for the
load cells, the load generator summary ``<cell>_yuk.json``. Nothing is measured here; the rule is applied
mechanically and every number that decides it is written to karar.json.

``--allow-sim`` (dry runs only) lets simulated-sensor cells (``dryrun-sim:`` source) be scored so the script path
can be rehearsed; such a result is always labelled "not a board measurement" and "not a valid decision".

Exit code: 0 GEÇTİ, 1 KALDI, 3 EKSİK, 2 unreadable folder / bad arguments.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

PREREG_SECONDS = 120.0
PREREG_PRIORITY = 50
LOADS = ("bosta", "yuk")
BACKENDS = ("tidl", "cpu")
MODES = ("varsayilan", "rt")
ORDER = [f"{ld}_{b}_{m}" for b in BACKENDS for ld in LOADS for m in MODES]  # pre-registered run order
REQUIRED = [f"yuk_{b}_{m}" for b in BACKENDS for m in ("rt", "varsayilan")]
MIN_WINDOW_SHARE = 0.9
# G1: numbers R1-R3 read; a missing/non-numeric one makes the cell invalid (EKSİK), never a failed rule (KALDI)
REQUIRED_NUMBERS = ("fifo_resets", "read_errors", "dropped", "queue_overflow", "gecersiz_pencere", "win_p99_ms",
                    "deadline_misses", "hop_ms")
R3_SHARE = 0.5
R4_ABS_MS = 1.0
R4_REL = 0.10
RULE = ("ADR-0031 (pre-registered): per backend B in {tidl, cpu}, Y = yuk_B_rt, D = yuk_B_varsayilan. "
        "R1: Y sensor_stats fifo_resets = read_errors = dropped = 0 and queue_overflow = 0; "
        "R2: Y invalid_windows = 0; R3: Y win_p99_ms <= 0.5 x hop_ms and deadline_misses = 0; "
        "R4: win_p99(Y) <= win_p99(D) + max(1.0 ms, 0.10 x win_p99(D)). KALDI if any rule fails on a valid cell, "
        "else EKSİK if a required cell is missing/invalid (missing numbers included), else GEÇTİ. Cell validity G1-G6 "
        "(docs/adr/0031).")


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


def _find_log(folder: Path, cell: str) -> Optional[Path]:
    for name in (f"{cell}.jsonl", f"{cell}.jsonl.gz"):
        if (folder / name).is_file():
            return folder / name
    return None


def _mean(vals) -> Optional[float]:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 2) if vals else None


def measure(recs: List[dict]) -> Dict[str, object]:
    """The numbers of one cell's log (no judgement)."""
    ident = next((r for r in recs if r.get("kind") == "identity"), None)
    rts = next((r for r in recs if r.get("kind") == "rt_settings"), None)
    summ = [r for r in recs if r.get("kind") == "summary"]
    s = summ[-1] if summ else {}
    ss = s.get("sensor_stats") or {}
    reasons: Counter = Counter()
    for r in recs:
        if r.get("kind") == "window" and not r.get("valid", True):
            reasons.update(r.get("issues") or ["(neden yok)"])
    res = [r for r in recs if r.get("kind") == "resource"]
    return {
        "kaynak": (ident or {}).get("source"), "kart_modeli": (ident or {}).get("board_model"),
        "identity_var": ident is not None, "summary_sayisi": len(summ), "hata": s.get("error"),
        "okunamayan_satir": sum(r.get("kind") == "_unreadable" for r in recs),
        "arka_uc": s.get("backend"), "okuma_kipi": (rts or {}).get("imu_read_mode"),
        "rt": s.get("rt") if s.get("rt") is not None else rts,
        "pencere": s.get("windows"), "gecersiz_pencere": s.get("invalid_windows"),
        "gecersiz_nedenleri": dict(reasons), "timestamp_gap": reasons.get("timestamp_gap", 0),
        "fifo_resets": ss.get("fifo_resets"), "read_errors": ss.get("read_errors"), "dropped": ss.get("dropped"),
        "queue_overflow": s.get("queue_overflow"), "window_resets": s.get("window_resets"),
        # information only (no G/R rule uses them): FIFO frame-rate faults (driver fix after 2026-12-16) and
        # timeline corrections; None in logs written before the fix
        "rate_faults": ss.get("rate_faults"), "timestamp_reanchors": ss.get("timestamp_reanchors"),
        "hop_ms": s.get("hop_ms") or (rts or {}).get("hop_ms"), "deadline_misses": s.get("deadline_misses"),
        "win_p50_ms": s.get("win_p50_ms"), "win_p99_ms": s.get("win_p99_ms"), "win_max_ms": s.get("win_max_ms"),
        "e2e_p50_ms": s.get("e2e_p50_ms"), "e2e_p99_ms": s.get("e2e_p99_ms"), "e2e_max_ms": s.get("e2e_max_ms"),
        "infer_p99_ms": s.get("infer_p99_ms"), "queue_depth_max": s.get("queue_depth_max"),
        "surec_cpu_ort_yuzde": _mean(r.get("proc_cpu_pct") for r in res),
        "sistem_cpu_ort_yuzde": _mean(r.get("sys_cpu_pct") for r in res), "resource_kayit": len(res),
    }


def validity(cell: str, m: Dict[str, object], load: Optional[dict], mx: dict, allow_sim: bool) -> List[str]:
    """G1-G6: the reasons this cell cannot be scored (empty list = valid)."""
    ld, backend, mode = cell.split("_")
    why = []
    if not m["identity_var"] or m["summary_sayisi"] != 1 or m["hata"] is not None:
        why.append(f"G1: identity={m['identity_var']} summary={m['summary_sayisi']} error={m['hata']}")
    absent = [k for k in REQUIRED_NUMBERS if _num(m.get(k)) is None]
    if absent:  # a measurement gap is no observed failure: the cell cannot be scored (EKSİK, not KALDI)
        why.append(f"G1: sayı olmayan/eksik ölçü: {', '.join(absent)}")
    src = str(m["kaynak"] or "")
    sim = src.startswith("dryrun-sim:")
    if (sim and not allow_sim) or "+inject" in src or "+selftest" in src or not src:
        why.append(f"G2: kaynak {src or None} gerçek sensör değil")
    if m["okuma_kipi"] != "fifo":
        why.append(f"G2: okuma kipi {m['okuma_kipi']} (fifo gerekli)")
    if m["arka_uc"] != backend:
        why.append(f"G3: arka uç {m['arka_uc']} != {backend}")
    hop = m["hop_ms"]
    need = math.ceil(MIN_WINDOW_SHARE * float(mx["sure_s"]) * 1000.0 / float(hop)) if hop else None
    if need is None or not isinstance(m["pencere"], (int, float)) or m["pencere"] < need:
        why.append(f"G4: pencere {m['pencere']} < {need}")
    rt = m["rt"] if isinstance(m["rt"], dict) else {}
    aff, pri = rt.get("cpu_affinity"), rt.get("rt_priority")
    if mode == "rt":
        c = int(mx["cikarim_cekirdegi"])
        for name, blk in (("sabitleme", aff), ("SCHED_FIFO", pri)):
            if isinstance(blk, dict) and blk.get("applied") and not _all_threads(blk):
                why.append(f"G5: {name} çalışan tüm iş parçacıklarına uygulanmadı (diğer={blk.get('other_threads')} "
                           f"uygulanan={blk.get('other_threads_applied')} {blk.get('other_thread_errors')})")
        if not (isinstance(aff, dict) and aff.get("applied") and aff.get("effective") == [c]):
            why.append(f"G5: sabitleme [{c}] uygulanmadı ({(aff or {}).get('error') if isinstance(aff, dict) else aff})")
        if not (isinstance(pri, dict) and pri.get("applied") and pri.get("effective_policy") == "SCHED_FIFO"
                and pri.get("effective_priority") == int(mx.get("rt_oncelik", PREREG_PRIORITY))):
            why.append(f"G5: SCHED_FIFO {mx.get('rt_oncelik', PREREG_PRIORITY)} uygulanmadı "
                       f"({(pri or {}).get('error') if isinstance(pri, dict) else pri})")
    elif aff is not None or pri is not None:
        why.append("G5: varsayılan hücrede sabitleme/RT istenmiş")
    if ld == "yuk":
        n = int(mx["cekirdek_sayisi"])
        c = int(mx["cikarim_cekirdegi"])
        if load is None:
            why.append("G6: yük özeti yok")
        else:
            cpus = load.get("cpus_requested") or []
            if load.get("procs") != n - 1 or not load.get("pinned") or c in cpus \
                    or float(load.get("elapsed_s") or 0) < float(mx["sure_s"]):
                why.append(f"G6: yük procs={load.get('procs')} (beklenen {n - 1}) pinned={load.get('pinned')} "
                           f"cpus={cpus} elapsed={load.get('elapsed_s')}")
    elif load is not None:
        why.append("G6: boşta hücrede yük özeti var")
    return why


def _num(v) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _all_threads(blk: dict) -> bool:
    """G5: the setting reached every thread that was already running (counts written by tiny_aero.rt)."""
    n, ok = blk.get("other_threads"), blk.get("other_threads_applied")
    return isinstance(n, int) and isinstance(ok, int) and ok == n


def rules_r1_r3(m: Dict[str, object]) -> Dict[str, dict]:
    hop = _num(m["hop_ms"])
    p99 = _num(m["win_p99_ms"])
    r1 = all(_num(m[k]) == 0 for k in ("fifo_resets", "read_errors", "dropped", "queue_overflow"))
    r3_lim = R3_SHARE * hop if hop is not None else None
    return {
        "R1": {"gecti": r1, "fifo_resets": m["fifo_resets"], "read_errors": m["read_errors"],
               "dropped": m["dropped"], "queue_overflow": m["queue_overflow"]},
        "R2": {"gecti": _num(m["gecersiz_pencere"]) == 0, "gecersiz_pencere": m["gecersiz_pencere"],
               "timestamp_gap": m["timestamp_gap"]},
        "R3": {"gecti": p99 is not None and r3_lim is not None and p99 <= r3_lim and _num(m["deadline_misses"]) == 0,
               "win_p99_ms": p99, "sinir_ms": r3_lim, "deadline_misses": m["deadline_misses"]},
    }


def score(folder: Path, allow_sim: bool = False) -> dict:
    mx_path = folder / "matris.json"
    if not mx_path.is_file():
        raise FileNotFoundError(f"{mx_path} yok")
    mx = json.loads(mx_path.read_text(encoding="utf-8"))
    cells: Dict[str, dict] = {}
    for cell in ORDER:
        log = _find_log(folder, cell)
        lp = folder / f"{cell}_yuk.json"
        load = json.loads(lp.read_text(encoding="utf-8")) if lp.is_file() else None
        if log is None:
            cells[cell] = {"var": False, "gecerli": False, "gecersizlik": ["kayıt yok"]}
            continue
        m = measure(_read_jsonl(log))
        why = validity(cell, m, load, mx, allow_sim)
        cells[cell] = {"var": True, "gecerli": not why, "gecersizlik": why, "olculer": m,
                       "yuk": None if load is None else {k: load.get(k) for k in ("procs", "cpus_requested",
                                                                                   "pinned", "elapsed_s")}}
    rules: Dict[str, dict] = {}
    failed, missing = [], []
    for b in BACKENDS:
        y, d = cells[f"yuk_{b}_rt"], cells[f"yuk_{b}_varsayilan"]
        rb: Dict[str, object] = {}
        if y["gecerli"]:
            rb.update(rules_r1_r3(y["olculer"]))
        else:
            missing.append(f"yuk_{b}_rt")
        if not d["gecerli"]:
            missing.append(f"yuk_{b}_varsayilan")
        if y["gecerli"] and d["gecerli"]:
            py, pd = _num(y["olculer"]["win_p99_ms"]), _num(d["olculer"]["win_p99_ms"])
            lim = pd + max(R4_ABS_MS, R4_REL * pd) if pd is not None else None
            rb["R4"] = {"gecti": py is not None and lim is not None and py <= lim, "win_p99_rt_ms": py,
                        "win_p99_varsayilan_ms": pd, "sinir_ms": lim}
        for k, v in rb.items():
            if isinstance(v, dict) and not v["gecti"]:
                failed.append(f"{b}:{k}")
        rules[b] = rb
    karar = "KALDI" if failed else ("EKSİK" if missing else "GEÇTİ")
    valid = [c for c in cells.values() if c["gecerli"]]
    sim = bool(mx.get("kuru_calistirma")) or any(str(c["olculer"]["kaynak"]).startswith("dryrun-sim:")
                                                  for c in cells.values() if c["var"])
    kart = bool(valid) and not sim and all(c["olculer"]["kart_modeli"] for c in valid)
    info = {}
    for b in BACKENDS:  # default under load against R1-R3 (information only)
        d = cells[f"yuk_{b}_varsayilan"]
        if d["gecerli"]:
            info[f"yuk_{b}_varsayilan_R1_R3"] = {k: v["gecti"] for k, v in rules_r1_r3(d["olculer"]).items()}
    on_kayit = float(mx.get("sure_s", 0)) == PREREG_SECONDS and int(mx.get("rt_oncelik", 0)) == PREREG_PRIORITY
    return {"arac": "scripts/rt_load_score.py", "adr": "0031", "kural": RULE, "matris": mx, "sira": ORDER,
            "hucreler": cells, "kurallar": rules, "kalan_kurallar": failed, "eksik_hucreler": sorted(set(missing)),
            "karar": karar, "kart_olcumu": kart, "kaynak": "simülasyon" if sim else ("kart" if kart else "bilinmiyor"),
            "on_kayitli_ayarlar": on_kayit, "gecerli_karar": kart and on_kayit, "bilgi": info}


def _fmt(v, nd=2) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def ozet_md(k: dict) -> str:
    mx = k["matris"]
    lines = ["# ADR-0031 yük altında gerçek zamanlılık", ""]
    if k["kaynak"] == "simülasyon":
        lines.append("**SİMÜLASYON / KURU ÇALIŞTIRMA: simüle IMU; bu klasör O1 ölçümü DEĞİLDİR, karar geçersizdir.**")
    elif not k["kart_olcumu"]:
        lines.append("**Kart ölçümü olarak doğrulanamadı (kart modeli/kaynak eksik); karar geçersizdir.**")
    else:
        lines.append("T3 Gemstone O1 üzerinde `scripts/board_rt_load_check.sh` ile üretildi (gerçek sensör, FIFO kipi).")
    if not k["on_kayitli_ayarlar"]:
        lines.append(f"**Süre/öncelik ön kayıttan farklı (süre {mx.get('sure_s')} s, öncelik {mx.get('rt_oncelik')}): "
                     "karar ADR-0031 için geçersizdir.**")
    lines += ["", f"**Karar: {k['karar']}** (geçerli karar: {'evet' if k['gecerli_karar'] else 'hayır'}). "
              f"Kalan kurallar: {', '.join(k['kalan_kurallar']) or 'yok'}; eksik/geçersiz hücreler: "
              f"{', '.join(k['eksik_hucreler']) or 'yok'}.", "",
              f"Çekirdek {mx.get('cekirdek_sayisi')}, çıkarım çekirdeği {mx.get('cikarim_cekirdegi')}, yük çekirdekleri "
              f"{mx.get('yuk_cekirdekleri')}, hücre başına {mx.get('sure_s')} s, RT önceliği {mx.get('rt_oncelik')}.", "",
              "| Hücre | Geçerli | Pencere | Geçersiz (gap) | FIFO sıf. / okuma hata / kayıp / kuyruk taşma | "
              "win p50 / p99 / max ms | kaçırılan son tarih | e2e p99 / max ms | çıkarım p99 ms | süreç / sistem CPU % |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for cell in k["sira"]:
        c = k["hucreler"][cell]
        if not c["var"]:
            lines.append(f"| {cell} | yok | | | | | | | | |")
            continue
        m = c["olculer"]
        lines.append(
            f"| {cell} | {'evet' if c['gecerli'] else 'HAYIR'} | {_fmt(m['pencere'], 0)} | "
            f"{_fmt(m['gecersiz_pencere'], 0)} ({m['timestamp_gap']}) | {_fmt(m['fifo_resets'])} / "
            f"{_fmt(m['read_errors'])} / {_fmt(m['dropped'])} / {_fmt(m['queue_overflow'])} | "
            f"{_fmt(m['win_p50_ms'])} / {_fmt(m['win_p99_ms'])} / {_fmt(m['win_max_ms'])} | "
            f"{_fmt(m['deadline_misses'], 0)} | {_fmt(m['e2e_p99_ms'])} / {_fmt(m['e2e_max_ms'])} | "
            f"{_fmt(m['infer_p99_ms'])} | {_fmt(m['surec_cpu_ort_yuzde'], 1)} / {_fmt(m['sistem_cpu_ort_yuzde'], 1)} |")
    lines += ["", "| Arka uç | R1 sensör | R2 geçerlilik | R3 son tarih | R4 RT kötü değil |", "|---|---|---|---|---|"]
    for b in BACKENDS:
        r = k["kurallar"].get(b, {})

        def st(name):
            return "–" if name not in r else ("geçti" if r[name]["gecti"] else "KALDI")
        lines.append(f"| {b} | {st('R1')} | {st('R2')} | {st('R3')} | {st('R4')} |")
    bad = [(cell, c["gecersizlik"]) for cell, c in k["hucreler"].items() if c["gecersizlik"]]
    if bad:
        lines += ["", "Geçersiz hücreler:"]
        lines += [f"- {cell}: {'; '.join(why)}" for cell, why in bad]
    lines += ["", "Bilgi (karara girmez): boşta hücreleri; yük altında varsayılan hücrelerin R1–R3 durumu "
              f"{json.dumps(k['bilgi'], ensure_ascii=False)}.", "",
              "Kural: docs/adr/0031-realtime-under-load.md. Ayrıntı: karar.json. Varsayılan canlı davranış değişmez.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ADR-0031 scorer")
    ap.add_argument("folder")
    ap.add_argument("--out", default=None, help="karar.json (default: <folder>/karar.json)")
    ap.add_argument("--ozet", default=None, help="OZET.md (default: <folder>/OZET.md)")
    ap.add_argument("--allow-sim", action="store_true", help="dry runs only: score simulated-sensor cells")
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    try:
        k = score(folder, allow_sim=a.allow_sim)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[rt_load_score] HATA: {exc}")
        return 2
    Path(a.out or folder / "karar.json").write_text(json.dumps(k, indent=1, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    Path(a.ozet or folder / "OZET.md").write_text(ozet_md(k), encoding="utf-8")
    print(f"[rt_load_score] karar {k['karar']} (kaynak {k['kaynak']}, geçerli karar {k['gecerli_karar']}); "
          f"kalan {k['kalan_kurallar'] or '-'}; eksik {k['eksik_hucreler'] or '-'}")
    return {"GEÇTİ": 0, "KALDI": 1}.get(k["karar"], 3)


if __name__ == "__main__":
    raise SystemExit(main())
