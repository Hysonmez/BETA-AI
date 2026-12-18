#!/usr/bin/env python3
"""Demo videosu için kısa "kanıt" paneli (yalnızca standart kütüphane; kartta `python3` ile çalışır).

    python3 scripts/demo_kanit.py [--calistir-log <calistirma.log>] [--no-hash]

Ekrana, videoda okunabilecek ~20 satır yazar:
  - kart modeli (/proc/device-tree/model), çekirdek/mimari, Edge AI paket sürümü;
  - model dosyasının SHA256'sı ve TIDL derleme dosyaları, model/manifest.json ile karşılaştırmalı;
  - TIDL bölümleme satırı ("Offloaded Nodes - 14, Total Nodes - 14") ve resmî calistir.py özeti, en yeni
    calistir.py koşusunun kendi günlüğünden (kartta bu oturumda koşulmuşsa o; yoksa depoya işlenmiş arşiv);
  - eğitim/doğrulama/test ayrımı (uçuş düzeyinde): test seti dosya sayısı ve SHA256 doğrulaması, test uçuşlarının
    eğitim ve doğrulama uçuşlarıyla kesişimi (training/configs/dataset_375hz.json ve test-seti/kaynak_bilgisi.json);
    model seçimi satırı yalnızca manifest bunu kaydediyorsa yazılır; "beyan" satırı bir denetim değil, README beyanıdır.

Ana makine adı, IP adresi ve kullanıcı adı hiçbir zaman yazılmaz; ev dizini altındaki yollar "~" ile kısaltılır.
Ham eğitim verisi depoda yoktur (UAV-FD, CC BY 4.0; training/prepare_data.py ile yeniden üretilir): panel bunu
açıkça söyler ve depodaki manifestlerle yetinir.
Kart satırındaki device-tree modelinden ana makine adı ve IPv4 adresleri silinir. sudo altında (HOME=/root)
SUDO_USER'ın ev dizinindeki ~/recert_* koşuları da aranır.
Çıkış kodu: 0 her denetim tuttu, 1 bir denetim tutmadı (panel yine de tam yazılır), 2 kullanım hatası ya da
panel oluşturulamadı (tek satır HATA; iz/yol basılmaz).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import pwd
import re
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # takım klasörü
PKG = "t3-gem-o1-edgeai"
SPLIT_CONFIG = "training/configs/dataset_375hz.json"
OFFLOAD_RE = re.compile(r"Offloaded Nodes - \d+, *Total Nodes - \d+")
SUBGRAPH_RE = re.compile(r"subgraphs created are *: *(\d+)")
W = 14  # etiket sütunu genişliği


def line(label: str, value: str) -> str:
    return f"{label:<{W}}: {value}"


def user_homes() -> list[str]:
    """Home folders to search and shorten: the current one and, under sudo, the operator's (SUDO_USER).

    The panel runs under sudo on camera (HOME=/root); a clean recertification run is written to the
    operator's own $HOME/recert_* before sudo (DEMO_GUIDE §0.0), so both homes are searched."""
    homes = [os.path.expanduser("~")]
    su = os.environ.get("SUDO_USER", "")
    if su and su != "root":
        try:
            homes.append(pwd.getpwnam(su).pw_dir)
        except (KeyError, OSError):
            pass
    out = []
    for h in homes:
        if h and h != "/" and h.rstrip("/") not in out:
            out.append(h.rstrip("/"))
    return out


def short_path(p: Path, team: Path) -> str:
    """Takım klasörüne göre ya da ~ ile; /home/<kullanıcı> hiçbir zaman yazılmaz."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(team.resolve()))
    except ValueError:
        pass
    s = str(p)
    for home in user_homes():
        if s.startswith(home + "/"):
            return "~/" + s[len(home) + 1:]
    s = re.sub(r"^/home/[^/]+/", "~/", s)
    return re.sub(r"^/Users/[^/]+/", "~/", s)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(p: Path) -> str | None:
    try:
        return Path(p).read_bytes().replace(b"\0", b"").decode("utf-8", "replace").strip()
    except OSError:
        return None


IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def board_model(raw: str | None) -> str:
    """The device-tree model string, with the host name and any IPv4 address removed (never on camera)."""
    if not raw:
        return "bilinmiyor"
    s = IPV4_RE.sub("", raw)
    host = socket.gethostname()
    for h in sorted({host, host.split(".")[0]}, key=len, reverse=True):
        if h:
            s = re.sub(re.escape(h), "", s, flags=re.I)
    s = re.sub(r"\s+", " ", "".join(c for c in s if c.isprintable())).strip()
    return s or "bilinmiyor"


def edgeai_version(dpkg_query: str = "dpkg-query") -> str:
    try:
        out = subprocess.run([dpkg_query, "-W", "-f=${db:Status-Status} ${Version}", PKG], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "YOK (dpkg-query yok)"
    return out[len("installed "):] if out.startswith("installed ") else "YOK"


# ----------------------------------------------------------------------------------------------- calistir
def _run_time(log: Path) -> str:
    """The run's own start time (ozet.json -> ortam.baslangic); file mtime only as a fallback."""
    oz = log.parent.parent / "ozet.json"
    try:
        o = json.loads(oz.read_text())
        ortam = o.get("ortam") if isinstance(o, dict) else None
        t = ortam.get("baslangic") if isinstance(ortam, dict) else None
        if t:
            return str(t)
    except Exception:  # noqa: BLE001 - any unreadable/odd ozet.json (another tool's, half written) -> mtime
        pass
    import datetime as dt
    try:
        return dt.datetime.fromtimestamp(log.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    except OSError:
        return ""


def calistir_logs(team: Path, extra_globs: list[str] | None = None) -> list[Path]:
    pats = [str(team / "benchmarks" / "o1_*" / "resmi_calistir*" / "*" / "calistirma.log"),
            os.path.join(os.environ.get("TMPDIR", "/tmp"), "tiny-aero-calistir.*", "*", "calistirma.log"),
            "/tmp/tiny-aero-calistir.*/*/calistirma.log"]
    pats += [os.path.join(h, "recert_*", "sonuc", "*", "calistirma.log") for h in user_homes()]
    pats += extra_globs or []
    seen, out = set(), []
    for pat in pats:
        for f in glob.glob(pat):
            r = os.path.realpath(f)
            if r not in seen and os.path.isfile(f):
                seen.add(r)
                out.append(Path(f))
    return out


def latest_calistir(team: Path, explicit: Path | None) -> Path | None:
    if explicit:
        return explicit if explicit.is_file() else None
    logs = calistir_logs(team)
    return max(logs, key=_run_time) if logs else None


def calistir_summary(log: Path) -> dict:
    txt = read_text(log) or ""
    m = OFFLOAD_RE.search(txt)
    n = SUBGRAPH_RE.search(txt)
    out = {"offload": m.group(0) if m else None, "subgraphs": n.group(1) if n else None, "when": _run_time(log)}
    oz = log.parent.parent / "ozet.json"
    try:
        o = json.loads(oz.read_text())
        ts = o.get("takimlar") if isinstance(o, dict) else None
        ts = [x for x in ts if isinstance(x, dict)] if isinstance(ts, list) else []
        t = next((x for x in ts if x.get("takim") == log.parent.name), None) or (ts[0] if ts else None)
        if t:
            s = t.get("sonuc") or {}
            out.update(durum=t.get("durum"), metrik=s.get("metrik_adi"), deger=s.get("metrik_degeri"),
                       n=s.get("ornek_sayisi"), tidl=(s.get("ek_metrikler") or {}).get("tidl_aktif"),
                       commit=(t.get("commit") or "")[:7] or None, temiz=t.get("commit_disi_degisiklik") is False)
    except Exception:  # noqa: BLE001 - an odd ozet.json leaves only the log lines (no 'resmî koşu' claim)
        out = {k: out[k] for k in ("offload", "subgraphs", "when")}
    return out


# ------------------------------------------------------------------------------------------------ dataset
def split_proof(team: Path, do_hash: bool) -> tuple[list[str], bool]:
    lines, ok = [], True
    ts = team / "test-seti"
    rows = []
    try:
        with open(ts / "etiketler.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        lines.append(line("test seti", "etiketler.csv okunamadı"))
        return lines, False
    files = sorted(p.name for p in (ts / "ornekler").glob("*.csv"))
    listed = [r["dosya_adi"] for r in rows]
    same_set = sorted(listed) == files
    csv_sha = sha256_file(ts / "etiketler.csv")[:12]
    if do_hash:
        good = sum(1 for r in rows if (ts / "ornekler" / r["dosya_adi"]).is_file()
                   and sha256_file(ts / "ornekler" / r["dosya_adi"]) == r.get("sha256"))
        hv = f"{good}/{len(rows)} SHA256 eşleşti"
        ok &= good == len(rows)
    else:
        hv = "SHA256 denetimi atlandı (--no-hash)"
    ok &= same_set
    lines.append(line("test seti", f"{len(files)} dosya{'' if same_set else ' (LİSTE UYUŞMUYOR)'}, {hv}; "
                                   f"etiketler.csv sha256 {csv_sha}"))
    try:
        src = json.loads((ts / "kaynak_bilgisi.json").read_text())
        test_fl = sorted({r["flight"] for r in src})
        cfg = json.loads((team / SPLIT_CONFIG).read_text())["split"]
    except (OSError, ValueError, KeyError) as e:
        lines.append(line("veri ayrımı", f"manifest okunamadı ({type(e).__name__})"))
        return lines, False
    train, val, test_cfg = set(cfg["train"]), set(cfg["val"]), set(cfg["test"])
    lines.append(line("test uçuşu", f"{', '.join(test_fl)} (test-seti/kaynak_bilgisi.json)"))
    lines.append(line("eğitim/doğr.", f"{len(train)} eğitim + {len(val)} doğrulama uçuşu ({SPLIT_CONFIG})"))
    xt, xv = set(test_fl) & train, set(test_fl) & val
    disjoint = not xt and not xv and set(test_fl) <= test_cfg
    ok &= disjoint
    if disjoint:
        lines.append(line("kesişim", "test ∩ eğitim = ∅, test ∩ doğrulama = ∅  -> AYRIK (uçuş düzeyinde)"))
    else:
        lines.append(line("kesişim", f"ÇAKIŞMA: eğitim {sorted(xt)} doğrulama {sorted(xv)}"))
    return lines, ok


def model_lines(team: Path, do_hash: bool) -> tuple[list[str], bool, dict]:
    md = team / "model"
    try:
        m = json.loads((md / "manifest.json").read_text())
    except (OSError, ValueError):
        return [line("model", "model/manifest.json okunamadı")], False, {}
    e = m.get("extra") or {}
    ok = True
    want = m.get("onnx_sha256", "")
    onnx = md / m.get("onnx_file", "tinymotionnet.onnx")
    if do_hash and onnx.is_file():
        got = sha256_file(onnx)
        same = got == want
        ok &= same
        v = f"{m.get('model_version', '?')}  sha256 {got[:12]} {'= manifest (EŞLEŞTİ)' if same else '!= manifest ' + want[:12]}"
    else:
        v = f"{m.get('model_version', '?')}  sha256 (manifest) {want[:12]}"
    out = [line("model", v)]
    files = (e.get("tidl") or {}).get("files") or {}
    if files:
        tdir = md / m.get("tidl_artifacts_dir", "tidl")
        if do_hash:
            good = sum(1 for f, h in files.items() if (tdir / f).is_file() and sha256_file(tdir / f) == h)
            ok &= good == len(files)
            out.append(line("tidl dosyası", f"{good}/{len(files)} SHA256 manifest ile eşleşti (model/tidl)"))
        else:
            out.append(line("tidl dosyası", f"{len(files)} dosya (manifestte SHA256'lı)"))
    return out, ok, m


def selection_lines(m: dict) -> list[str]:
    e = m.get("extra") or {}
    ds = e.get("dataset_sha256") or {}
    cal = (m.get("calibration") or {}).get("fitted_on")
    sev = (e.get("severity") or {}).get("chosen_by")
    vf1 = e.get("val_macro_f1")
    sev_val = isinstance(sev, str) and "val" in sev
    out = []
    # only what the manifest records: a validation score for the chosen model, calibration/severity fitted on val
    if isinstance(vf1, (int, float)):
        v = f"doğrulama verisiyle (makro F1 {vf1:.3f})"
        on_val = [n for n, x in (("kalibrasyon", cal == "val"), ("şiddet başı", sev_val)) if x]
        if on_val:
            v += "; " + " ve ".join(on_val) + " da"
        out.append(line("model seçimi", v + " (manifest)"))
    elif cal == "val" or sev_val:
        out.append(line("doğrulamada", " ve ".join(n for n, x in (("kalibrasyon", cal == "val"),
                                                                    ("şiddet başı", sev_val)) if x) + " (manifest)"))
    if ds:
        out.append(line("eğitim verisi", f"özet train {str(ds.get('train', '?'))[:8]}…, val {str(ds.get('val', '?'))[:8]}… "
                                         "(ham veri depoda yok; UAV-FD)"))
    out.append(line("beyan", "test seti eğitimde ve model seçiminde kullanılmadı (test-seti/README.md)"))
    return out


def build(team: Path, model_path: Path, calistir_log: Path | None, do_hash: bool,
          dpkg_query: str = "dpkg-query") -> tuple[str, bool]:
    ok = True
    out = ["== KANIT PANELİ  Tiny-Aero (takım 0rce) " + "=" * 34]
    out.append(line("kart", f"{board_model(read_text(model_path))}  (device-tree)"))
    out.append(line("çekirdek", f"{platform.system()} {platform.release()} {platform.machine()}"))
    out.append(line("edge ai", f"{PKG} {edgeai_version(dpkg_query)}"))
    ml, mok, m = model_lines(team, do_hash)
    ok &= mok
    out += ml
    log = latest_calistir(team, calistir_log)
    if log is None:
        out.append(line("tidl kartta", "calistir.py günlüğü bulunamadı"))
        ok = False
    else:
        s = calistir_summary(log)
        src = f"{short_path(log, team)}, {str(s['when'])[:16].replace('T', ' ')}"
        if s["offload"]:
            out.append(line("tidl kartta", f"{(s['subgraphs'] + ' alt-graf; ') if s['subgraphs'] else ''}{s['offload']}"))
        else:
            out.append(line("tidl kartta", "günlükte TIDL bölümleme satırı yok"))
            ok = False
        if s.get("durum"):
            d = s["deger"]
            dv = f"{d:.4f}" if isinstance(d, (int, float)) else "?"
            tv = s.get("tidl")
            tidl = f"tidl_aktif={int(tv) if isinstance(tv, (int, float)) and float(tv).is_integer() else tv}"
            out.append(line("resmî koşu", f"calistir.py {s['durum']}  {s.get('metrik') or 'metrik'}={dv} "
                                          f"n={s.get('n')}  {tidl}  commit {s.get('commit') or '?'}"))
            ok &= s["durum"] == "basarili"
        out.append(line("  kaynak", src))
    out.append("-- veri ayrımı: eğitim / doğrulama / test (uçuş düzeyinde) " + "-" * 15)
    sl, sok = split_proof(team, do_hash)
    ok &= sok
    out += sl
    if m:
        out += selection_lines(m)
    out.append(line("uyarım", "ICM-20948 öz-testi = SİMÜLE uyarım (kart uzakta; kimse dokunmuyor)"))
    out.append(line("denetim", "TAMAM" if ok else "DİKKAT: en az bir denetim tutmadı (yukarıda)"))
    return "\n".join(out), ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--team", type=Path, default=HERE, help=argparse.SUPPRESS)
    ap.add_argument("--model-path", type=Path, default=Path(os.environ.get("TINY_AERO_DT_MODEL", "/proc/device-tree/model")),
                    help=argparse.SUPPRESS)
    ap.add_argument("--calistir-log", type=Path, default=None, help="belirli bir calistirma.log (varsayılan: en yenisi)")
    ap.add_argument("--no-hash", action="store_true", help="SHA256 denetimlerini atla (yalnızca hız için)")
    ap.add_argument("--dpkg-query", default="dpkg-query", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        text, ok = build(a.team, a.model_path, a.calistir_log, not a.no_hash, a.dpkg_query)
    except Exception as e:  # noqa: BLE001 - one line on camera, never a traceback (it would show absolute paths)
        print(f"HATA: kanıt paneli oluşturulamadı ({type(e).__name__})", flush=True)
        return 2
    print(text, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
