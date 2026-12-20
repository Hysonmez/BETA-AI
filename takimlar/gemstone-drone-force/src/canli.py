"""Kart üzerinde çalışan izleme uygulaması: her 1 s IMU penceresi için sağlam / arızalı kararı.

İki kip:
  tekrar: bitmiş bir kaydı (.phr + .cmd.csv) gerçek zaman hızında oynatır; gaz komut kaydından okunur.
      sudo python3 src/canli.py --phr kayit.phr --cmd kayit.cmd.csv
  canlı: kart üstü IMU'dan art arda 1 s kayıt alır (src/kayit/imu_record) ve her birini hemen sınıflandırır;
      gaz --gaz ile verilir ya da motor_run'ın yazmakta olduğu .cmd.csv'nin son satırından okunur.
      sudo python3 src/canli.py --canli --gaz 40
      sudo python3 src/canli.py --canli --cmd oturum.cmd.csv

Karar yalnız sabit gazda verilir; rampa ve rölantide "karar yok" yazar. Yol (TIDL ya da CPU) degerlendir.py ile aynı
kuralla seçilir.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_ortak as po  # noqa: E402
from degerlendir import oturum  # noqa: E402

REC = np.dtype([("t_ns", "<i8"), ("raw", "<i2", (7,))])


def phr_oku(yol: Path):
    with open(yol, "rb") as f:
        h = json.loads(f.readline().decode())
        v = np.frombuffer(f.read(), dtype=REC)
    return v["t_ns"].astype(np.int64), v["raw"][:, 0:3].astype(np.float64) * h["acc_scale_m_s2_per_lsb"]


def cmd_oku(yol: Path):
    t, e = [], []
    for s in Path(yol).read_text(encoding="utf-8").splitlines():
        if s and s[0].isdigit():
            a, _, c = s.split(",")
            t.append(int(a))
            e.append(c.strip())
    return np.array(t, dtype=np.int64), e


def gaz_evre(ct, evre, t_ns):
    """t_ns anındaki evre; 'holdNN' ise NN, değilse None"""
    i = int(np.searchsorted(ct, t_ns, side="right")) - 1
    if i < 0:
        return None
    return float(evre[i][4:]) if evre[i].startswith("hold") else None


def yaz(t_s, gaz, logit, gecikme_ms, yol_adi):
    if gaz is None:
        print(f"{t_s:7.1f} s  gaz   -   karar yok (rampa/rölanti)", flush=True)
        return
    karar = "ARIZALI" if logit > 0 else "saglam "
    if yol_adi == "[TIDL]":
        # Kartın v2026.3 imajında TIDL çıktısının işareti doğru (kararlar CPU ile aynı) ama büyüklüğü
        # ölçeklenmemiş geliyor (yaklaşık ±0,002), bu yüzden olasılık gösterilmez; yalnız karar yazılır.
        print(f"{t_s:7.1f} s  gaz %{gaz:3.0f}  {karar}  {gecikme_ms:.2f} ms {yol_adi}", flush=True)
        return
    p = 1 / (1 + np.exp(-logit))
    cubuk = "#" * int(round(20 * p))
    print(f"{t_s:7.1f} s  gaz %{gaz:3.0f}  {karar}  p(arızalı)={p:.2f} |{cubuk:<20}|  {gecikme_ms:.2f} ms {yol_adi}",
          flush=True)


def tekrar(s, yol_adi, phr: Path, cmd: Path, hiz: float):
    t_ns, acc = phr_oku(phr)
    ct, evre = cmd_oku(cmd)
    bas = int(t_ns[0])
    duvar0 = time.monotonic()
    b = bas
    while b + 1_000_000_000 <= int(t_ns[-1]):
        m = (t_ns >= b) & (t_ns < b + 1_000_000_000)
        g0, g1 = gaz_evre(ct, evre, b), gaz_evre(ct, evre, b + 999_000_000)
        gaz = g0 if (g0 is not None and g0 == g1) else None
        bekle = (b + 1_000_000_000 - bas) * 1e-9 / hiz - (time.monotonic() - duvar0)
        if bekle > 0:
            time.sleep(bekle)
        if gaz is None:
            yaz((b - bas) * 1e-9, None, 0, 0, yol_adi)
        else:
            t0 = time.perf_counter()
            z = float(np.ravel(s.run(None, {"imu": po.hazirla(acc[m], gaz)})[0])[0])
            yaz((b - bas) * 1e-9, gaz, z, (time.perf_counter() - t0) * 1e3, yol_adi)
        b += 1_000_000_000


def canli(s, yol_adi, imu_record: Path, gaz_sabit, cmd, sure: float):
    gecici = Path("/dev/shm/prop_pencere.phr") if Path("/dev/shm").is_dir() else Path("/tmp/prop_pencere.phr")
    bas = time.monotonic()
    while time.monotonic() - bas < sure:
        r = subprocess.run([str(imu_record), "-o", str(gecici), "-s", "1.05", "-l", "canli"], capture_output=True)
        if r.returncode != 0:
            print("imu_record hata verdi:", r.stderr.decode(errors="replace").strip(), file=sys.stderr)
            return
        t_ns, acc = phr_oku(gecici)
        gaz = gaz_sabit
        if cmd is not None:
            ct, evre = cmd_oku(cmd)
            gaz = gaz_evre(ct, evre, int(t_ns[0])) if len(ct) else None
        m = t_ns >= t_ns[-1] - 1_000_000_000
        if gaz is None:
            yaz(time.monotonic() - bas, None, 0, 0, yol_adi)
            continue
        t0 = time.perf_counter()
        z = float(np.ravel(s.run(None, {"imu": po.hazirla(acc[m], gaz)})[0])[0])
        yaz(time.monotonic() - bas, gaz, z, (time.perf_counter() - t0) * 1e3, yol_adi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phr", type=Path)
    ap.add_argument("--cmd", type=Path)
    ap.add_argument("--canli", action="store_true")
    ap.add_argument("--gaz", type=float, help="canlı kipte sabit gaz yüzdesi (cmd yoksa)")
    ap.add_argument("--imu-record", type=Path, default=Path(__file__).resolve().parent / "kayit" / "imu_record")
    ap.add_argument("--sure", type=float, default=600.0, help="canlı kipte en uzun süre (s)")
    ap.add_argument("--hiz", type=float, default=1.0, help="tekrar kipinde oynatma hızı (1 = gerçek zaman)")
    ap.add_argument("--model-dizini", type=Path, default=Path(__file__).resolve().parent.parent / "model")
    ap.add_argument("--yol", choices=["otomatik", "tidl", "cpu", "cpu-int8"], default="otomatik")
    a = ap.parse_args()
    s, hizlandirici = oturum(a.model_dizini, a.yol)
    yol_adi = "[TIDL]" if hizlandirici else "[CPU]"
    print(f"model: {po.model_bilgisi(a.model_dizini)['aciklama']}  yol: {yol_adi}", flush=True)
    if a.canli:
        if a.gaz is None and a.cmd is None:
            sys.exit("--gaz ya da --cmd gerekli")
        canli(s, yol_adi, a.imu_record, a.gaz, a.cmd, a.sure)
    elif a.phr and a.cmd:
        tekrar(s, yol_adi, a.phr, a.cmd, a.hiz)
    else:
        sys.exit("--phr ve --cmd ya da --canli verin")


if __name__ == "__main__":
    main()
