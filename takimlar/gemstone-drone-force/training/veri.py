"""Kayıtları (.phr + .cmd.csv) okur, sabit gazdaki 1 s pencereleri keser ve dosya adından etiketler.

Kayıtlar o1/imu_record.c (IMU, .phr) ve o1/motor_run.c (gaz komutu, .cmd.csv) ile alınır; ikisi de CLOCK_MONOTONIC
zaman damgası yazar, bu yüzden her IMU örneğinin hangi gaz adımında alındığı bilinir.

Dosya adı: <ayGün>_<durum>_m<motor>_g<adımlar>_r<tekrar>, ör. 1214_kesik5_m3_g30-40-50_r1
  sağlam (0):  saglam, siyah
  arızalı (1): bant, yipranmis, gevsek, kesik5, kesik10
  pervanesiz:  modele girmez (pervane yokken uçuş olmaz; yalnız gaz/IMU hizalama denetimi için okunur)

Pencereler yalnız "hold<NN>" evrelerinden kesilir: rampalar, rölanti ve duruş atılır; her sabit adımın ilk
KENAR_BAS saniyesi (motor hızının oturması) ve son KENAR_SON saniyesi de atılır.

    python training/veri.py <klasör> [<klasör> ...]     # kayıt başına özet: adımlar, pencere sayısı, baskın frekans
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AD = re.compile(r"^(?P<gun>\d{4})_(?P<durum>[a-z0-9]+)_m(?P<motor>\d)_g(?P<adim>[\d-]+)_r(?P<tekrar>\d+)$")
SAGLAM = {"saglam", "siyah"}
ARIZALI = {"bant", "yipranmis", "kesik5", "kesik10"}
# gevsek: 16 Aralik 2026 karari. Dort kaydin dordu ayni gun alindi ve toplam titresimde
# saglamdan ayrilmiyor; model arizayi degil gunu ogrenirdi. Kayitlar veri setinde duruyor.
DISARIDA = {"pervanesiz", "gevsek"}
KENAR_BAS, KENAR_SON = 1.0, 0.2       # s
PENCERE = 1.0                         # s
REC = np.dtype([("t_ns", "<i8"), ("raw", "<i2", (7,))])


def etiket(durum: str):
    if durum in SAGLAM:
        return 0
    if durum in ARIZALI:
        return 1
    if durum in DISARIDA:
        return None
    raise ValueError(f"bilinmeyen durum: {durum}")


def phr_oku(yol: Path):
    """.phr -> (başlık, t_ns (N,) int64, acc (N, 3) m/s^2, gyr (N, 3) rad/s)"""
    with open(yol, "rb") as f:
        baslik = json.loads(f.readline().decode())
        if baslik.get("format") != "PHR1":
            raise ValueError(f"{yol}: PHR1 değil")
        v = np.frombuffer(f.read(), dtype=REC)
    raw = v["raw"].astype(np.float64)
    return (baslik, v["t_ns"].astype(np.int64), raw[:, 0:3] * baslik["acc_scale_m_s2_per_lsb"],
            raw[:, 3:6] * baslik["gyro_scale_rad_s_per_lsb"])


def cmd_oku(yol: Path):
    """.cmd.csv -> (t_ns (M,), pulse_us (M,), evre listesi)"""
    t, p, e = [], [], []
    for satir in Path(yol).read_text(encoding="utf-8").splitlines():
        if not satir or satir.startswith("#") or satir.startswith("t_ns"):
            continue
        a, b, c = satir.split(",")
        t.append(int(a))
        p.append(float(b))
        e.append(c.strip())
    return np.array(t, dtype=np.int64), np.array(p), e


def sabit_adimlar(t_ns, evre):
    """Ardışık "holdNN" satırlarından (gaz_yuzde, başlangıç_ns, bitiş_ns) listesi."""
    out, i = [], 0
    while i < len(evre):
        if evre[i].startswith("hold"):
            j = i
            while j + 1 < len(evre) and evre[j + 1] == evre[i]:
                j += 1
            out.append((float(evre[i][4:]), int(t_ns[i]), int(t_ns[j])))
            i = j + 1
        else:
            i += 1
    return out


@dataclass
class Kayit:
    ad: str
    gun: str
    durum: str
    motor: int
    y: object                      # 0, 1 ya da None (pervanesiz)
    fs: float
    pencereler: list = field(default_factory=list)    # (t (n,), acc (n, 3), gaz_yuzde, adım içi sıra)


def kayit_oku(phr: Path, kaydirma: float = 0.5) -> Kayit:
    m = AD.match(phr.stem)
    if not m:
        raise ValueError(f"dosya adı kurala uymuyor: {phr.name}")
    cmd = phr.with_name(phr.stem + ".cmd.csv")
    baslik, t_ns, acc, _ = phr_oku(phr)
    ct, _, evre = cmd_oku(cmd)
    fs = 1e9 / float(np.median(np.diff(t_ns)))
    k = Kayit(phr.stem, m["gun"], m["durum"], int(m["motor"]), etiket(m["durum"]), fs)
    for gaz, bas, son in sabit_adimlar(ct, evre):
        b = bas + int(KENAR_BAS * 1e9)
        s = son - int(KENAR_SON * 1e9)
        sira = 0
        while b + int(PENCERE * 1e9) <= s:
            sec = (t_ns >= b) & (t_ns < b + int(PENCERE * 1e9))
            if sec.sum() >= 0.9 * PENCERE * fs:          # boşluklu pencereyi alma
                k.pencereler.append(((t_ns[sec] - t_ns[sec][0]) * 1e-9, acc[sec], gaz, sira))
            sira += 1
            b += int(kaydirma * 1e9)
    return k


def klasor_oku(klasorler, kaydirma: float = 0.5, pervanesiz: bool = False):
    kayitlar = []
    for kl in klasorler:
        for phr in sorted(Path(kl).glob("*.phr")):
            if not phr.with_name(phr.stem + ".cmd.csv").exists():
                print(f"uyarı: {phr.name} için .cmd.csv yok, atlandı", file=sys.stderr)
                continue
            k = kayit_oku(phr, kaydirma)
            if k.y is None and not pervanesiz:
                continue
            kayitlar.append(k)
    return kayitlar


def main() -> None:
    for k in klasor_oku(sys.argv[1:], kaydirma=1.0, pervanesiz=True):
        adimlar = {}
        for t, a, g, _ in k.pencereler:
            x = a - a.mean(0)
            f = np.fft.rfftfreq(len(x), 1 / k.fs)
            p = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).sum(1)
            band = f > 20
            adimlar.setdefault(g, []).append((f[band][np.argmax(p[band])], float(np.sqrt((x ** 2).mean()))))
        ozet = ", ".join(f"%{g:.0f}: {len(v)} pencere, tepe {np.median([q[0] for q in v]):.1f} Hz, "
                         f"rms {np.median([q[1] for q in v]):.2f} m/s^2" for g, v in sorted(adimlar.items()))
        print(f"{k.ad}  etiket={k.y}  {k.fs:.1f} Hz  {ozet}")


if __name__ == "__main__":
    main()
