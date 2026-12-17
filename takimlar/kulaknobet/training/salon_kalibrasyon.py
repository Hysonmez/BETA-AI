#!/usr/bin/env python3
"""Hall threshold recalibration (no retraining): stage-1 model on today's hall recordings.

Why: full_02's t_on (0.659) was fixed on only 4 DJI val background recordings and did not generalise
(DJI test background: 31/200 windows over threshold, target 2 %). Here the threshold is recalibrated on drone-off
hall audio recorded BEFORE the flights and checked once on drone-off audio recorded AFTER them (time split), and
drone recall is measured on the flights in between.

Step 1 (board, real TIDL INT8; or WSL host emulation with ~/t3/tidl_env.sh sourced; --cpu = FP32 ONNX):
  python3 training/salon_kalibrasyon.py skorla --kayit ~/kulaknobet_kayit --mekan hall-a --cikti skorlar_hall_a.csv
  Scores every window (hop 0.25 s = the live stream) of every recording of that venue and times
  feature extraction + model call per window (= per-window latency on the device it runs on).
Step 2 (anywhere, NumPy only):
  python3 training/salon_kalibrasyon.py analiz --skorlar skorlar_hall_a.csv --esik src/esik.json \
      --rapor salon_rapor.json [--yeni-esik esik_salon.json]

Labels from kayit_oturumu.sh: sessions.csv + <x>.olaylar.csv (ENTER toggles). A window is drone only if it lies
fully inside a drone interval trimmed by --kenar-s; background only if it is >= --guvenlik-s away from every drone
interval; everything else is excluded. Recordings without drone events (type hall-bg) are background.

Split (pre-registered, PERSEMBE §7e): calibration = type hall-bg recordings that start before the first flight
recording, held-out = type hall-bg recordings that start after the last one ("oturum", default; aborts if a side is
missing). "zaman" (explicit only) cuts all hall-bg time chronologically at --oran with a --bosluk-s guard gap.
Roles come from the session type, never from ENTER presses: hall-bg with events or a flight without events aborts.
Drone-off parts of flight recordings are reported separately and used for neither. skorla refuses placeholder or
mismatched model config and (unless --cpu) a session without TIDL; analiz refuses scores from another model.
FPR / recall are counted on NON-overlapping windows (starts >= 0.96 s apart): neighbouring 0.25 s-hop windows are
near-duplicates and would inflate n. Wilson 95 % intervals. Alarm-level numbers (k-of-n + hysteresis) use the
full 0.25 s stream.
New threshold = max(current val t_on, smallest t with calibration FPR <= --hedef); --hedef (1 %) < budget (2 %)
leaves margin for calibration -> held-out drift. t_off = 0.6 * t_on (same heuristic as egit.py).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI.parent / "src"))
import ozellik  # noqa: E402
from metrikler import roc_auc, softmax  # noqa: E402
from yumusatma import alarm_bolumleri, esik_yukle, olay_degerlendir  # noqa: E402

sys.path.insert(0, str(BURASI))
from kendi_veri_hazirla import drone_araliklari, sessions_oku  # noqa: E402

HOP_S = 0.25
PENCERE_S = ozellik.PENCERE / ozellik.SR
T_OFF_ORAN = 0.6
BG_TUR = "hall-bg"        # kayit_oturumu.sh --tur of drone-off hall recordings (PERSEMBE §7c)
ALANLAR = ["kayit", "tur", "mesafe", "baslangic", "t_s", "abs_s", "etiket", "p_drone", "logit_arka_plan",
           "logit_drone", "ozellik_ms", "model_ms"]


# ---------------------------------------------------------------- step 1: scoring
def pencere_etiketi(bas: float, araliklar, kenar: float, guvenlik: float) -> int:
    bit = bas + PENCERE_S
    for a, b in araliklar:
        if a + kenar <= bas and bit <= b - kenar:
            return 1
    if all(bit <= a - guvenlik or bas >= b + guvenlik for a, b in araliklar):
        return 0
    return -1


def skorla(a) -> int:
    kayit = Path(a.kayit).expanduser()
    satirlar = [r for r in sessions_oku(kayit / "sessions.csv")
                if r.get("venue", "").lower().startswith(a.mekan)]
    if not satirlar:
        raise SystemExit(f"no recordings with venue {a.mekan}* in {kayit / 'sessions.csv'}")
    takim = BURASI.parent
    norm = ozellik.normalizasyon_yukle(takim / "src" / "normalizasyon.json")
    from cikarim import Cikarici, ortam_bilgisi
    print(f"[ortam] {json.dumps(ortam_bilgisi())}", flush=True)
    art = takim / "model" / "tidl_artifacts"
    cik = Cikarici(takim / "model" / "model.onnx", art if art.is_dir() else None, tidl=not a.cpu, cekirdek=1)
    print(f"[model] provider in use: {cik.saglayici}  model_kimligi={cik.meta.get('model_kimligi', '?')}", flush=True)
    kimlikler = {"onnx": cik.meta.get("model_kimligi", "")}
    for ad in ("normalizasyon", "esik"):
        d = json.loads((takim / "src" / f"{ad}.json").read_text(encoding="utf-8"))
        if str(d.get("durum", "")).startswith("GECICI"):
            cik.kapat()
            raise SystemExit(f"src/{ad}.json is a PLACEHOLDER (GECICI): copy the team folder from the WSL clone "
                             "(~/t3/challenge-01/takimlar/kulaknobet, written by model_kur.py), never from staging")
        kimlikler[ad] = d.get("model_kimligi", "")
    if len(set(kimlikler.values())) != 1 or not kimlikler["onnx"]:
        cik.kapat()
        raise SystemExit(f"CONFIGURATION MISMATCH {kimlikler}: model.onnx / normalizasyon.json / esik.json differ")
    if not a.cpu and cik.saglayici != "TIDLExecutionProvider":
        cik.kapat()
        raise SystemExit("TIDL not active (see [cikarim] lines; root + source /opt/t3-edgeai-env?). --cpu only for tests")
    hop = int(round(HOP_S * ozellik.SR))
    n_top, ilk = 0, True
    try:
        with open(a.cikti, "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=ALANLAR)
            wr.writeheader()
            for r in sorted(satirlar, key=lambda r: r.get("start_time", "")):
                yol = kayit / r["file"]
                x, sr = ozellik.wav_oku(yol)
                if sr != ozellik.SR:
                    x = ozellik.yeniden_ornekle(x, sr, ozellik.SR)
                sure = len(x) / ozellik.SR
                araliklar = drone_araliklari(r, kayit, sure) or []
                bas_iso = r.get("start_time", "")
                try:
                    t0_abs = dt.datetime.fromisoformat(bas_iso).timestamp()
                except ValueError:
                    t0_abs = float("nan")
                for i, w in enumerate(ozellik.pencereler(x, hop)):
                    t0 = time.perf_counter()
                    g = ozellik.ozellik(w, norm)
                    t1 = time.perf_counter()
                    L = cik(g)
                    t2 = time.perf_counter()
                    t_s = i * HOP_S
                    wr.writerow({"kayit": r["id"], "tur": r.get("type", ""), "mesafe": r.get("distance", ""),
                                 "baslangic": bas_iso, "t_s": f"{t_s:.2f}", "abs_s": f"{t0_abs + t_s:.2f}",
                                 "etiket": pencere_etiketi(t_s, araliklar, a.kenar_s, a.guvenlik_s),
                                 "p_drone": f"{float(softmax(L)[1]):.6f}", "logit_arka_plan": f"{L[0]:.5f}",
                                 "logit_drone": f"{L[1]:.5f}",
                                 # first call of the session = warm-up, marked -1 and excluded from latency
                                 "ozellik_ms": -1 if ilk else f"{(t1 - t0) * 1e3:.3f}",
                                 "model_ms": -1 if ilk else f"{(t2 - t1) * 1e3:.3f}"})
                    ilk = False
                    n_top += 1
                print(f"[skorla] {r['id']:28s} {r.get('type', ''):10s} {sure:7.1f} s, drone intervals "
                      f"{len(araliklar)}", flush=True)
    finally:
        cik.kapat()
    Path(str(a.cikti) + ".json").write_text(json.dumps(
        {"model_kimligi": kimlikler["onnx"], "saglayici": cik.saglayici, "pencere": n_top, "kayit": str(kayit),
         "platform": platform.machine(), "dugum": platform.node(),
         "kaydedici": sorted({(r.get("notes") or "").split(";")[0] or "board" for r in satirlar}),
         "mekan": a.mekan, "kenar_s": a.kenar_s, "guvenlik_s": a.guvenlik_s,
         "zaman": dt.datetime.now().isoformat(timespec="seconds")}, indent=1) + "\n", encoding="utf-8")
    print(f"[skorla] {n_top} windows -> {a.cikti}  (provider {cik.saglayici}, {kimlikler['onnx']})")
    return 0


# ---------------------------------------------------------------- step 2: analysis
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    return (max(0.0, c - m), min(1.0, c + m))


def ortusmesiz(t: np.ndarray) -> np.ndarray:
    """Greedy mask of windows whose starts are >= one window length apart (t sorted within one recording)."""
    m = np.zeros(len(t), dtype=bool)
    son = -1e9
    for i, v in enumerate(t):
        if v >= son + PENCERE_S - 1e-6:
            m[i], son = True, v
    return m


def oran(p: np.ndarray, esik: float) -> dict:
    k, n = int((p >= esik).sum()), int(len(p))
    lo, hi = wilson(k, n)
    return {"n": n, "pozitif": k, "oran": k / n if n else 0.0, "ci95": [lo, hi]}


def kalibre_esik(p_neg: np.ndarray, hedef: float) -> float:
    """Smallest threshold with FPR(p >= t) <= hedef on these negatives (allowed false positives = floor)."""
    s = np.sort(p_neg)[::-1]
    izin = int(math.floor(hedef * len(s)))
    if izin >= len(s):
        return 0.0
    return float(np.nextafter(s[izin], 1.0))   # strictly above the (izin+1)-th highest score


def analiz(a) -> int:
    rows = list(csv.DictReader(open(a.skorlar, encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit("empty score file")
    ayar = esik_yukle(a.esik)
    t_eski = float(ayar["t_on"])
    if not ayar.get("model_kimligi") or str(ayar.get("durum", "")).startswith("GECICI"):
        raise SystemExit(f"{a.esik} has no model_kimligi / is a placeholder: use the installed src/esik.json")
    yan = Path(str(a.skorlar) + ".json")
    meta = json.loads(yan.read_text(encoding="utf-8")) if yan.is_file() else {}
    if meta.get("model_kimligi") != ayar["model_kimligi"]:
        raise SystemExit(f"scores are from model {meta.get('model_kimligi')!r} ({yan}), esik.json is "
                         f"{ayar['model_kimligi']!r}")
    if meta.get("saglayici") != "TIDLExecutionProvider":
        print("!" * 70 + f"\n[uyari] scores were NOT made with TIDL INT8 ({meta.get('saglayici')}): test only, "
              "not for the decision\n" + "!" * 70)
    # FINAL only when scored on the O1 itself (aarch64 + TIDL) from board recordings; anything else is provisional
    gecici_neden = []
    if meta.get("platform") != "aarch64" or meta.get("saglayici") != "TIDLExecutionProvider":
        gecici_neden.append(f"scored on {meta.get('platform', '?')} / {meta.get('saglayici', '?')}"
                            + (" (PC host emulation of the INT8 model)" if meta.get("saglayici") ==
                               "TIDLExecutionProvider" else " (FP32, not even INT8)") + ", not on the board")
    if any(k.startswith("recorder=pc") for k in meta.get("kaydedici", [])):
        gecici_neden.append("recorded on a laptop (Windows audio path), not through the board's ALSA input")
    if gecici_neden:
        print("#" * 70 + "\n# PROVISIONAL RESULT - redo on the board: " + "; ".join(gecici_neden) + "\n" + "#" * 70)
    kayitlar: dict[str, dict] = {}
    for r in rows:
        k = kayitlar.setdefault(r["kayit"], {"tur": r["tur"], "mesafe": r["mesafe"], "baslangic": r["baslangic"],
                                             "t": [], "abs": [], "y": [], "p": [], "oz": [], "mod": []})
        k["t"].append(float(r["t_s"]))
        k["abs"].append(float(r["abs_s"]))
        k["y"].append(int(r["etiket"]))
        k["p"].append(float(r["p_drone"]))
        k["oz"].append(float(r["ozellik_ms"]))
        k["mod"].append(float(r["model_ms"]))
    for k in kayitlar.values():
        for f in ("t", "abs", "y", "p", "oz", "mod"):
            k[f] = np.array(k[f])
        k["ucus"] = bool((k["y"] == 1).any())
        k["no"] = ortusmesiz(k["t"])

    # roles come from the session TYPE (kayit_oturumu.sh --tur), never from whether ENTER was pressed:
    # a forgotten toggle must not turn a flight into calibration background (or a stray one a00 into a flight)
    bglar = [n for n, k in kayitlar.items() if k["tur"] == BG_TUR]
    ucuslar = [n for n, k in kayitlar.items() if k["tur"] != BG_TUR]
    hatalar = [f"{n}: type {BG_TUR} but has drone events" for n in bglar if (kayitlar[n]["y"] != 0).any()]
    hatalar += [f"{n}: flight type {kayitlar[n]['tur']!r} without drone events (ENTER not pressed?)"
                for n in ucuslar if not kayitlar[n]["ucus"]]
    if hatalar:
        raise SystemExit("inconsistent sessions (fix sessions.csv / .olaylar.csv or drop the file, then rerun):\n  "
                         + "\n  ".join(hatalar))
    if not ucuslar:
        print("[uyari] no flight recordings: recall cannot be measured")
    bas = {n: kayitlar[n]["abs"][0] for n in kayitlar}
    ilk_ucus = min((bas[n] for n in ucuslar), default=float("inf"))
    son_ucus = max((kayitlar[n]["abs"][-1] for n in ucuslar), default=float("-inf"))
    once = [n for n in bglar if bas[n] < ilk_ucus]
    sonra = [n for n in bglar if bas[n] > son_ucus]

    # calibration / held-out masks per recording
    maske = {n: {"kal": np.zeros(len(k["p"]), bool), "tut": np.zeros(len(k["p"]), bool)} for n, k in kayitlar.items()}
    if a.bolme == "oturum" and once and sonra:
        bolme = "oturum"
        for n in once:
            maske[n]["kal"][:] = kayitlar[n]["y"] == 0
        for n in sonra:
            maske[n]["tut"][:] = kayitlar[n]["y"] == 0
    else:
        if a.bolme == "oturum":
            raise SystemExit(f"--bolme oturum needs drone-off recordings before AND after the flights "
                             f"(before {once}, after {sonra})")
        bolme = "zaman"
        tum = np.sort(np.concatenate([kayitlar[n]["abs"][kayitlar[n]["y"] == 0] for n in bglar]))
        if not len(tum) or not np.isfinite(tum).all():
            raise SystemExit("no drone-off recordings with valid start_time for a time split")
        kesim = tum[int(a.oran * (len(tum) - 1))]
        for n in bglar:
            k = kayitlar[n]
            maske[n]["kal"][:] = (k["y"] == 0) & (k["abs"] + PENCERE_S <= kesim)
            maske[n]["tut"][:] = (k["y"] == 0) & (k["abs"] >= kesim + a.bosluk_s)

    def topla(adlar, ad_maske=None, etiket=None, ortusmesiz_mi=True):
        parca = []
        for n in adlar:
            k = kayitlar[n]
            m = maske[n][ad_maske] if ad_maske else (k["y"] == etiket)
            if ortusmesiz_mi:
                m = m & k["no"]
            parca.append(k["p"][m])
        return np.concatenate(parca) if parca else np.zeros(0)

    p_kal, p_tut = topla(bglar, "kal"), topla(bglar, "tut")
    p_ucus_bg, p_dr = topla(ucuslar, etiket=0), topla(ucuslar, etiket=1)
    if not len(p_kal) or not len(p_tut):
        raise SystemExit(f"empty split: calibration {len(p_kal)} / held-out {len(p_tut)} windows")
    if len(p_kal) * a.hedef < 3:
        print(f"[uyari] only {len(p_kal)} calibration windows: at target {a.hedef} that allows "
              f"{int(len(p_kal) * a.hedef)} false positives -> the calibrated threshold is just the max score, not a "
              f"quantile. Need >= {math.ceil(3 / a.hedef)} non-overlapping windows (~{math.ceil(3 / a.hedef * PENCERE_S / 60)} min drone-off).")
    if len(p_tut) < 1 / a.butce * 5:
        print(f"[uyari] only {len(p_tut)} held-out windows: the {100 * a.butce:.0f} % budget cannot be checked tightly "
              f"(Wilson CI printed below).")
    t_kal = kalibre_esik(p_kal, a.hedef)
    t_yeni = max(t_eski, t_kal)
    esikler = {"eski_val": t_eski, "salon_kalibre": t_kal, "yeni": t_yeni}

    def alarm_ozeti(adlar, t_on):
        ay = dict(ayar, t_on=t_on, t_off=T_OFF_ORAN * t_on)
        fa, sure, olay, tespit, gec = 0, 0.0, 0, 0, []
        for n in adlar:
            k = kayitlar[n]
            bol = alarm_bolumleri(k["p"], HOP_S, PENCERE_S, ay)
            if k["ucus"]:
                y_t = k["t"][k["y"] == 1]
                # merge labelled drone windows back into intervals (gap > 1 window = new event)
                araliklar, s0 = [], None
                for i, t in enumerate(y_t):
                    if s0 is None:
                        s0 = t
                    if i == len(y_t) - 1 or y_t[i + 1] - t > PENCERE_S:
                        araliklar.append((s0, t + PENCERE_S))
                        s0 = None
                s = olay_degerlendir(bol, araliklar, k["t"][-1] + PENCERE_S)
                olay, tespit, gec = olay + s["olay"], tespit + s["tespit"], gec + s["gecikmeler"]
                fa, sure = fa + s["yanlis_alarm"], sure + s["arka_plan_s"]
            else:
                fa += len(bol)
                sure += k["t"][-1] + PENCERE_S
        return {"yanlis_alarm": fa, "arka_plan_s": round(sure, 1),
                "yanlis_alarm_saat_basi": fa / (sure / 3600) if sure else 0.0,
                "olay": olay, "tespit": tespit, "gecikme_ort_s": float(np.mean(gec)) if gec else None}

    tut_adlar = sonra if bolme == "oturum" else bglar
    rapor = {"gecici": bool(gecici_neden), "gecici_neden": gecici_neden, "skor_meta": meta,
             "skorlar": str(a.skorlar), "esik_dosyasi": str(a.esik), "model_kimligi": ayar.get("model_kimligi", ""),
             "bolme": bolme, "kalibrasyon_kayitlari": once if bolme == "oturum" else bglar,
             "tutulan_kayitlar": tut_adlar, "ucus_kayitlari": ucuslar, "butce": a.butce, "hedef": a.hedef,
             "esikler": esikler, "pencere_sayilari": {"kalibrasyon": len(p_kal), "tutulan": len(p_tut),
                                                       "ucus_drone_off": len(p_ucus_bg), "ucus_drone": len(p_dr)},
             "auc_drone_vs_tutulan": roc_auc(np.r_[np.ones(len(p_dr)), np.zeros(len(p_tut))], np.r_[p_dr, p_tut])
             if len(p_dr) else None,
             "esik_basina": {}}
    for ad, t in esikler.items():
        e = {"t_on": t, "kalibrasyon_fpr": oran(p_kal, t), "tutulan_fpr": oran(p_tut, t),
             "ucus_ici_drone_off_fpr": oran(p_ucus_bg, t), "drone_recall": oran(p_dr, t), "ucus_basina": {}}
        for n in ucuslar:
            k = kayitlar[n]
            e["ucus_basina"][n] = {"tur": k["tur"], "mesafe": k["mesafe"],
                                   **oran(k["p"][(k["y"] == 1) & k["no"]], t)}
        if bolme == "oturum":
            e["alarm_tutulan"] = alarm_ozeti(tut_adlar, t)
        e["alarm_ucuslar"] = alarm_ozeti(ucuslar, t) if ucuslar else None
        rapor["esik_basina"][ad] = e
    yeni = rapor["esik_basina"]["yeni"]
    rapor["karar"] = {"tutulan_fpr": yeni["tutulan_fpr"]["oran"], "tutulan_fpr_ci95_ust": yeni["tutulan_fpr"]["ci95"][1],
                      "butce_tamam": yeni["tutulan_fpr"]["oran"] <= a.butce,
                      "drone_recall": yeni["drone_recall"]["oran"] if len(p_dr) else None}

    oz = np.concatenate([k["oz"] for k in kayitlar.values()])
    mo = np.concatenate([k["mod"] for k in kayitlar.values()])
    gecerli = (oz >= 0) & (mo >= 0)
    if gecerli.any():
        uu = oz[gecerli] + mo[gecerli]
        q = lambda v: {"ort": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
                       "p99": float(np.percentile(v, 99)), "max": float(v.max())}
        rapor["gecikme_ms"] = {"n": int(gecerli.sum()), "ozellik": q(oz[gecerli]), "model": q(mo[gecerli]),
                               "uc_uca": q(uu), "akis_hop_ms": HOP_S * 1e3,
                               "gercek_zaman_payi_p99": HOP_S * 1e3 / float(np.percentile(uu, 99)),
                               "cihaz": "O1 board" if meta.get("platform") == "aarch64" else
                               f"NOT the board ({meta.get('platform', '?')}, {meta.get('saglayici', '?')})"}

    Path(a.rapor).parent.mkdir(parents=True, exist_ok=True)
    Path(a.rapor).write_text(json.dumps(rapor, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---- human summary
    print(f"[analiz] {rapor['model_kimligi']}  split={bolme}  calibration {rapor['kalibrasyon_kayitlari']}  "
          f"held-out {tut_adlar}")
    print(f"  non-overlapping windows: calibration {len(p_kal)}, held-out {len(p_tut)}, "
          f"flight drone-off {len(p_ucus_bg)}, drone {len(p_dr)};  AUC drone vs held-out {rapor['auc_drone_vs_tutulan']}")
    for ad, e in rapor["esik_basina"].items():
        f = lambda o: f"{o['pozitif']}/{o['n']} = {100 * o['oran']:.1f} % [{100 * o['ci95'][0]:.1f}-{100 * o['ci95'][1]:.1f}]"
        print(f"  {ad:14s} t_on {e['t_on']:.4f} | cal FPR {f(e['kalibrasyon_fpr'])} | HELD-OUT FPR "
              f"{f(e['tutulan_fpr'])} | in-flight-file off FPR {f(e['ucus_ici_drone_off_fpr'])} | "
              f"drone recall {f(e['drone_recall'])}")
        for n, u in e["ucus_basina"].items():
            print(f"      {n:28s} {u['tur']:9s} {u['mesafe']:5s} recall {u['pozitif']}/{u['n']} = {100 * u['oran']:.1f} %")
        if e.get("alarm_tutulan"):
            al = e["alarm_tutulan"]
            print(f"      alarms on held-out: {al['yanlis_alarm']} in {al['arka_plan_s']:.0f} s "
                  f"({al['yanlis_alarm_saat_basi']:.1f}/h)")
        if e.get("alarm_ucuslar"):
            al = e["alarm_ucuslar"]
            print(f"      flights: events {al['tespit']}/{al['olay']}, latency {al['gecikme_ort_s']}, "
                  f"false alarms {al['yanlis_alarm']}")
    print(f"  {'PROVISIONAL ' if gecici_neden else ''}DECISION: held-out FPR {100 * rapor['karar']['tutulan_fpr']:.2f} % (upper 95 % "
          f"{100 * rapor['karar']['tutulan_fpr_ci95_ust']:.2f} %) vs budget {100 * a.butce:.0f} % -> "
          f"{'WITHIN BUDGET' if rapor['karar']['butce_tamam'] else 'OVER BUDGET'}")
    if "gecikme_ms" in rapor:
        g = rapor["gecikme_ms"]
        print(f"  latency per window on {g['cihaz']} (n={g['n']}): feature {g['ozellik']['ort']:.2f} ms, model {g['model']['ort']:.2f} ms,"
              f" end-to-end mean {g['uc_uca']['ort']:.2f} / p95 {g['uc_uca']['p95']:.2f} / p99 {g['uc_uca']['p99']:.2f}"
              f" / max {g['uc_uca']['max']:.2f} ms (stream hop {HOP_S * 1e3:.0f} ms)")

    if a.yeni_esik:
        d = json.loads(Path(a.esik).read_text(encoding="utf-8"))
        d.update({"esik": t_yeni, "t_on": t_yeni, "t_off": round(T_OFF_ORAN * t_yeni, 5),
                  "esik_modu": "kaynak+salon",
                  "gecici": bool(gecici_neden), "gecici_neden": gecici_neden,
                  "salon_kalibrasyon": {"tarih": dt.date.today().isoformat(), "skorlar": Path(a.skorlar).name,
                                        "bolme": bolme, "hedef": a.hedef, "t_val": t_eski, "t_salon": t_kal,
                                        "tutulan_fpr": rapor["karar"]["tutulan_fpr"],
                                        "drone_recall": rapor["karar"]["drone_recall"]},
                  "aciklama": (d.get("aciklama", "") + f" | {dt.date.today().isoformat()}: t_on = max(val t_on "
                               f"{t_eski:.4f}, hall drone-off calibration t {t_kal:.4f} at FPR <= {a.hedef}); "
                               f"held-out (after flights) FPR {rapor['karar']['tutulan_fpr']:.4f}. "
                               "Never tuned on test-seti/.")})
        Path(a.yeni_esik).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  proposed esik.json -> {a.yeni_esik}  (install by copying over src/esik.json, then rerun degerlendir)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    alt = ap.add_subparsers(dest="komut", required=True)
    s = alt.add_parser("skorla", help="score hall recordings (board / WSL emulation / --cpu)")
    s.add_argument("--kayit", required=True, help="folder with sessions.csv (kayit_oturumu.sh output)")
    s.add_argument("--mekan", default="hall-a", help="venue prefix to select (default hall-a)")
    s.add_argument("--cikti", type=Path, required=True)
    s.add_argument("--cpu", action="store_true", help="FP32 ONNX on CPU instead of TIDL")
    s.add_argument("--kenar-s", type=float, default=0.5, help="trim of each drone interval (ENTER timing)")
    s.add_argument("--guvenlik-s", type=float, default=2.0, help="background must be this far from drone intervals")
    n = alt.add_parser("analiz", help="calibrate on before-flight drone-off audio, test on after-flight audio")
    n.add_argument("--skorlar", type=Path, required=True)
    n.add_argument("--esik", type=Path, required=True, help="current esik.json (val threshold, smoothing)")
    n.add_argument("--rapor", type=Path, required=True)
    n.add_argument("--yeni-esik", type=Path, help="write the proposed esik.json here (never overwrites src/ itself)")
    n.add_argument("--butce", type=float, default=0.02, help="false-alarm budget per window (pass/fail)")
    n.add_argument("--hedef", type=float, default=0.01, help="calibration target FPR (< budget = margin)")
    n.add_argument("--bolme", choices=("oturum", "zaman"), default="oturum",
                   help="oturum (pre-registered): before-flight hall-bg = calibration, after = held-out; zaman = "
                        "chronological cut of all hall-bg time (only if the session plan changed; say so in the report)")
    n.add_argument("--oran", type=float, default=0.5, help="'zaman' split: calibration share of drone-off time")
    n.add_argument("--bosluk-s", type=float, default=5.0, help="'zaman' split: guard gap at the cut")
    a = ap.parse_args()
    return skorla(a) if a.komut == "skorla" else analiz(a)


if __name__ == "__main__":
    sys.exit(main())
