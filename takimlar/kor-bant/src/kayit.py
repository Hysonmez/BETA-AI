"""İzinli O1 oturumunda pilot ve bölünmeden önce sabitlenen kayıtlar."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import statistics
import subprocess
import sys
from bant import N, KOK

ROLLER = dict(e1="egitim", e2="egitim", e3="egitim", d1="dogrulama", t1="test", t2="test")
SPI = Path("/dev/spidev0.3")
ID = "#O1 Device ID:0xEA"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def yaz(p, obj):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def json_oku(p):
    return json.loads(p.read_text(encoding="utf-8"))


def kod_ozeti():
    dosyalar = [KOK/"training/egit.py", *(KOK/"src"/ad for ad in ("bant.py","olcum.py","kayit.py"))]
    return {p.name:sha(p.read_bytes().replace(b"\r\n",b"\n")) for p in dosyalar}


def kilitli_model():
    meta = json_oku(KOK/"docs/donmus.json")
    data = (KOK/"model/bant.json").read_bytes()
    m = json.loads(data)
    if (m.get("yapay") is not False or meta.get("yapay") is not False or
        meta["model"]!=sha(data) or meta["kod"]!=kod_ozeti() or m["esik"]!=meta["esikler"]):
        raise ValueError("Prova modeli veya değişmiş deney. Çalıştırma durduruldu.")
    return m


def yuzde95(x):
    return sorted(x)[math.ceil(.95*len(x))-1]


def satirlar(fp, yapay=False):
    kimlik = False
    for s in fp:
        if not s.startswith("#"):
            break
        kimlik |= s.strip() == (("#PROVA" if yapay else ID))
    else:
        raise ValueError("Akış yok.")
    if not kimlik or s.strip() != "s,z_mg":
        raise ValueError("Kaynak türü, sürücü kimliği veya CSV başlığı uygun değil.")
    son = None
    for t, z in csv.reader(fp):
        t, z = float(t), float(z)
        if not math.isfinite(t) or t < 0 or not abs(z) < 1999:
            raise ValueError("Geçersiz zaman, taşma veya sonlu olmayan değer.")
        if son is not None and t <= son:
            raise ValueError("Zaman artmıyor.")
        son = t
        yield t, z


def pencereler(veri):
    once = None
    blok = []
    for t, z in veri:
        blok.append((t, z))
        if len(blok) == N:
            t0, t1 = blok[0][0], blok[-1][0]
            dt = [b[0]-a[0] for a, b in zip(blok, blok[1:])]
            if once is not None:
                dt.append(t0-once)
            x = tuple(a for _, a in blok)
            neden = ""
            if max(dt) > .025 or abs(t1-t0-1.99) > .020:
                neden = "zaman"
            elif len(set(x)) < 5:
                neden = "sabit"
            yield x, neden
            once, blok = t1, []
    if blok:
        raise ValueError("Eksik pencere.")


def kalite(data, sn, yapay=False):
    veri = list(satirlar(io.StringIO(data.decode("utf-8-sig")), yapay))
    if len(veri) != sn*100:
        raise ValueError(f"{len(veri)} / {sn*100} örnek, kayıt tam değil.")
    t, z = zip(*veri)
    dt = [1000*(b-a) for a, b in zip(t, t[1:])]
    hz = (len(t)-1)/(t[-1]-t[0])
    p = list(pencereler(veri))
    kabul = [(i, x) for i, (x, neden) in enumerate(p) if not neden]
    ret = {str(i):neden for i, (_, neden) in enumerate(p) if neden}
    bilgi = dict(n=len(t), sure_s=t[-1]-t[0], hz=hz, dt_p95_ms=yuzde95(dt),
                 dt_maks_ms=max(dt), z_std_mg=statistics.pstdev(z),
                 gecerli=len(kabul), red=ret)
    if not 98 <= hz <= 102 or len(kabul) < (5 if sn == 10 else 45):
        raise ValueError(f"Kalite kontrolü geçilemedi. {bilgi}")
    return kabul, bilgi


def planla(d, yapay=False):
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan = dict(yapay=yapay, roller=ROLLER, kaynak={k:secrets.token_hex(16) for k in ROLLER})
    yaz(d/"plan.json", plan)
    return plan


def plan_oku(d, yapay):
    plan = json_oku(d/"plan.json")
    if (plan["roller"] != ROLLER or plan["yapay"] is not yapay or
            set(plan["kaynak"]) != set(ROLLER) or len(set(plan["kaynak"].values())) != 6):
        raise ValueError("Plan, kaynak tekilliği veya veri türü yanlış.")
    return plan


def damgala(d, ad, yapay):
    plan = plan_oku(d, yapay)
    veri = (d/f"{ad}.csv").read_bytes()
    yaz(d/f"{ad}.json", dict(sha256=sha(veri), kaynak=plan["kaynak"][ad],
        rol=ROLLER[ad], plan=sha((d/"plan.json").read_bytes())))


def denetle(d, yapay=False):
    plan = plan_oku(d, yapay)
    ozet = {}
    for ad, rol in ROLLER.items():
        kayit = json_oku(d/f"{ad}.json")
        yol = d/f"{ad}.csv"
        if yol.is_symlink() or kayit != dict(sha256=sha(yol.read_bytes()), kaynak=plan["kaynak"][ad],
                rol=rol, plan=sha((d/"plan.json").read_bytes())):
            raise ValueError(f"{ad} kaynağı ya da rolü değişmiş.")
        ozet[ad] = kayit
    if len({s["sha256"] for s in ozet.values()}) != 6:
        raise ValueError("Aynı kayıt birden fazla oturumda.")
    return ozet


def kilitle(d, yapay=False):
    # Tüm kaynaklar ve ham dosya özetleri pencerelemeden ÖNCE kilitlenir.
    yaz(d/"kilit.json", denetle(d, yapay))


def gruplar(d, adlar, yapay):
    kilit = json_oku(d/"kilit.json")
    if kilit != denetle(d, yapay):
        raise ValueError("Kilit uyuşmuyor.")
    for ad in adlar:
        data = (d/f"{ad}.csv").read_bytes()
        if sha(data) != kilit[ad]["sha256"]:
            raise ValueError("Okuma sırasında veri değişti.")
        p, bilgi = kalite(data, 120, yapay)
        yield ad, p, bilgi


def donanim():
    if not SPI.is_char_device() or not os.access(SPI, os.R_OK | os.W_OK):
        raise PermissionError("İzinli SPI aygıtı yok. Durun, sistem ayarlarını değiştirmeyin.")
    return str(KOK/"oku")


def topla(d, ad):
    exe = donanim()
    if ad != "pilot":
        plan_oku(d, False)
        if json_oku(d/"pilot.json")["sha256"] != sha((d/"pilot.csv").read_bytes()):
            raise ValueError("Pilot değişti.")
    else:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    sn = 10 if ad == "pilot" else 120
    p = d/f"{ad}.csv"
    with p.open("xb") as fp:
        subprocess.run([exe, str(sn)], stdout=fp, check=True, timeout=sn+15)
    data = p.read_bytes()
    if ad == "pilot":
        _, bilgi = kalite(data, sn)
        yaz(d/"pilot.json", dict(sha256=sha(data), **bilgi))
        print("Pilot geçti.", bilgi)
        planla(d)
    else:
        # Henüz pencereleme veya performans incelemesi yok.
        if sum(1 for _ in satirlar(io.StringIO(data.decode()))) != 12000:
            raise ValueError("Eksik kayıt.")
        damgala(d, ad, False)
        print(ad, ROLLER[ad], "kaydedildi.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ad", choices=["pilot", *ROLLER, "kilitle"])
    ap.add_argument("dizin", type=Path)
    opt = ap.parse_args()
    d = opt.dizin.resolve()
    os.umask(0o077)
    try:
        if d.is_relative_to(KOK) or any((p/".git").exists() for p in (d, *d.parents)):
            raise ValueError("Veriyi depo dışında özel dizinde tutun.")
        if opt.ad == "kilitle":
            kilitle(d)
            print("Altı kayıt sabitlendi.")
        else:
            topla(d, opt.ad)
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
