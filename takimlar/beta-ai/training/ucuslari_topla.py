#!/usr/bin/env python3
"""Senaryoları oxipilot simülatöründe uçurur ve her uçuşu 10 Hz ham sensör tablosuna çevirir.

    python ucuslari_topla.py --oxipilot ../../oxipilot --senaryolar senaryolar --cikti ucuslar

Her uçuş için `ucuslar/<ad>.npy` yazılır: (N, len(SUTUNLAR)) dizisi, sütunlar
`src/ozellik.py`'deki SUTUNLAR sırasıyla. Adımlar:
  1. `sim-runner --scenario <toml> --log <oxl>`  (oxipilot, giriş-tam uçuş logu)
  2. `logdec <oxl> --out <dizin>`                  (log → kayıt türü başına CSV)
  3. GNSS örnek anlarına (10 Hz) IMU'nun 100 ms ortalaması, kestiricinin tutumu ve
     barometre irtifası eşlenir. Yalnızca araç havadayken / silahlıyken olan kısım alınır.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ozellik import SUTUNLAR  # noqa: E402

R_DUNYA = 6378137.0


def csv_oku(yol: Path, sutunlar: list[str]) -> dict[str, np.ndarray]:
    baslik = yol.open(encoding="utf-8").readline().strip().split(",")
    idx = [baslik.index(s) for s in sutunlar]
    veri = np.genfromtxt(yol, delimiter=",", skip_header=1, usecols=idx, dtype=np.float64)
    return {s: veri[:, i] for i, s in enumerate(sutunlar)}


def euler_dordey(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.column_stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def tabloya_cevir(csv_dizini: Path) -> np.ndarray:
    g = csv_oku(csv_dizini / "gnss.csv", ["t_s", "lat_1e7", "lon_1e7", "alt_mm", "vel_n_mps", "vel_e_mps",
                                         "vel_d_mps", "h_acc_m", "v_acc_m", "satellites"])
    imu = csv_oku(csv_dizini / "imu.csv", ["t_s", "gyro_x_rps", "gyro_y_rps", "gyro_z_rps",
                                          "accel_x_mps2", "accel_y_mps2", "accel_z_mps2"])
    baro = csv_oku(csv_dizini / "baro.csv", ["t_s", "pressure_pa"])
    cik = csv_oku(csv_dizini / "outputs.csv", ["t_s", "armed", "roll_rad", "pitch_rad", "yaw_rad", "height_m"])

    t = g["t_s"]
    lat0, lon0, alt0 = g["lat_1e7"][0] * 1e-7, g["lon_1e7"][0] * 1e-7, g["alt_mm"][0] * 1e-3
    n = np.radians(g["lat_1e7"] * 1e-7 - lat0) * R_DUNYA
    e = np.radians(g["lon_1e7"] * 1e-7 - lon0) * R_DUNYA * np.cos(np.radians(lat0))
    d = -(g["alt_mm"] * 1e-3 - alt0)

    # IMU: her GNSS anından önceki 100 ms'nin ortalaması (kümülatif toplamla).
    ti = imu["t_s"]
    def ort(x):
        c = np.concatenate([[0.0], np.cumsum(x)])
        bas = np.searchsorted(ti, t - 0.1)
        son = np.searchsorted(ti, t)
        say = np.maximum(son - bas, 1)
        return (c[son] - c[bas]) / say
    ax, ay, az = (ort(imu[k]) for k in ("accel_x_mps2", "accel_y_mps2", "accel_z_mps2"))
    gx, gy, gz = (ort(imu[k]) for k in ("gyro_x_rps", "gyro_y_rps", "gyro_z_rps"))

    # Tutum: kestiricinin roll/pitch/yaw'ı (GNSS'ten bağımsız jiroskop+ivmeölçer tutumu).
    j = np.clip(np.searchsorted(cik["t_s"], t), 0, len(cik["t_s"]) - 1)
    q = euler_dordey(cik["roll_rad"][j], cik["pitch_rad"][j], cik["yaw_rad"][j])

    # Barometre: standart atmosfer ile basınç → irtifa.
    p = np.interp(t, baro["t_s"], baro["pressure_pa"])
    baro_irtifa = 44330.0 * (1.0 - (p / 101325.0) ** 0.190295)

    tablo = np.column_stack([
        t, n, e, d, g["vel_n_mps"], g["vel_e_mps"], g["vel_d_mps"],
        g["h_acc_m"], np.full_like(t, 0.3), g["satellites"],
        ax, ay, az, gx, gy, gz, q, baro_irtifa,
    ])
    assert tablo.shape[1] == len(SUTUNLAR)
    # Yalnızca silahlı kısım (yerde bekleme verisi temiz sınıfı ezmesin).
    silahli = cik["armed"][j] > 0.5
    return tablo[silahli]


def bir_ucus(sim: Path, logdec: Path, toml: Path, cikti: Path) -> str:
    hedef = cikti / f"{toml.stem}.npy"
    if hedef.exists():
        return f"{toml.stem}: var"
    with tempfile.TemporaryDirectory() as gecici:
        g = Path(gecici)
        subprocess.run([str(sim), "--scenario", str(toml), "--log", str(g / "u.oxl")],
                       capture_output=True, text=True)
        if not (g / "u.oxl").exists():
            return f"{toml.stem}: log yok"
        subprocess.run([str(logdec), str(g / "u.oxl"), "--out", str(g / "csv")], capture_output=True, check=True)
        tablo = tabloya_cevir(g / "csv")
    np.save(hedef, tablo.astype(np.float32))
    return f"{toml.stem}: {len(tablo)} satır"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--oxipilot", type=Path, required=True, help="oxipilot reposu (target/release derlenmiş)")
    p.add_argument("--senaryolar", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--is-sayisi", type=int, default=6)
    a = p.parse_args()
    uz = ".exe" if sys.platform == "win32" else ""
    sim = a.oxipilot / "target" / "release" / f"sim-runner{uz}"
    logdec = a.oxipilot / "target" / "release" / f"logdec{uz}"
    a.cikti.mkdir(parents=True, exist_ok=True)
    tomller = sorted(a.senaryolar.glob("*.toml"))
    with ThreadPoolExecutor(a.is_sayisi) as havuz:
        for satir in havuz.map(lambda t: bir_ucus(sim, logdec, t, a.cikti), tomller):
            print(satir, flush=True)


if __name__ == "__main__":
    main()
