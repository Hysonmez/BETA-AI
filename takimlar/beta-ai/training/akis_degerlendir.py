#!/usr/bin/env python3
"""Akış değerlendirmesi: model + karar katmanı, kartta çalıştığı gibi 10 Hz kayan pencereyle.

Pencere başına makro-F1'in söylemediği iki şeyi ölçer:
  * yanlış alarm: saldırı yokken açılan alarm sayısı (saatte)
  * tespit: saldırıların yüzde kaçı yakalandı ve saldırı başladıktan kaç saniye sonra

Her akışa saldırılar zaman çizelgesiyle enjekte edilir (gnss_sim.Spoofer ile aynı model):
uçuşlarda sürükleme, sıçrama (2B ve 3B) ve meaconing; kart kayıtlarında (araç sabit) sürükleme
ve sıçrama. Saldırılar arasında en az 40 s temiz akış vardır.

    python akis_degerlendir.py --model ../model/oxiguard.onnx --ucuslar ucus_test --kart kart_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnss_sim import GnssAlici, Spoofer  # noqa: E402
from karar import KararKatmani  # noqa: E402
from ozellik import PENCERE, S, model_girdisi  # noqa: E402

POS = [S["gnss_n_m"], S["gnss_e_m"], S["gnss_d_m"]]
VEL = [S["gnss_vn"], S["gnss_ve"], S["gnss_vd"]]
SURE_SALDIRI = 15.0
ARA = 40.0


def plan_yap(n_satir: int, rng, meaconing: bool):
    """[(başlangıç satırı, bitiş satırı, tür, parametreler)]"""
    plan, t = [], int(rng.uniform(15, 30) * 10)
    turler = ["suruklenme", "sicrama"] + (["gecikme"] if meaconing else [])
    while t + SURE_SALDIRI * 10 < n_satir - 20:
        tur = turler[rng.integers(len(turler))]
        dikey = float(rng.choice([-1, 1]) * rng.uniform(0.4, 0.8)) if rng.random() < 0.3 else 0.0
        prm = {"ivme": float(np.exp(rng.uniform(np.log(0.2), np.log(1.5)))),
               "ofset": float(np.exp(rng.uniform(np.log(8), np.log(150)))),
               "gecikme": int(rng.integers(8, 26)), "dikey": dikey, "aci": float(rng.uniform(0, 360))}
        plan.append((t, int(t + SURE_SALDIRI * 10), tur, prm))
        t = int(t + (SURE_SALDIRI + ARA + rng.uniform(0, 20)) * 10)
    return plan


def akis_uret(satirlar: np.ndarray, rng, kart: bool):
    p = satirlar.astype(np.float64).copy()
    if kart:  # kartta GNSS alıcısı yok: kart_servisi.py ile aynı alıcı benzetimi
        alici = GnssAlici(rng)
        for i in range(len(p)):
            pos, vel, h, s_, u = alici.adim()
            p[i, POS], p[i, VEL] = pos, vel
            p[i, S["gnss_hacc"]], p[i, S["gnss_sacc"]], p[i, S["gnss_uydu"]] = h, s_, u
    temiz = p.copy()
    plan = plan_yap(len(p), rng, meaconing=not kart)
    etiket = np.zeros(len(p), dtype=bool)
    for bas, son, tur, prm in plan:
        etiket[bas:son] = True
        if tur == "gecikme":
            d = prm["gecikme"]
            for c in POS + VEL:
                p[bas:son, c] = temiz[bas - d:son - d, c]
            continue
        sp = Spoofer()
        sp.baslat(tur, ivme=prm["ivme"], ofset=prm["ofset"], aci_derece=prm["aci"], dikey=prm["dikey"])
        for i in range(bas, son):
            pos, vel, u = sp.uygula(p[i, POS], p[i, VEL], p[i, S["gnss_uydu"]])
            p[i, POS], p[i, VEL], p[i, S["gnss_uydu"]] = pos, vel, u
        # Spoofer kapanınca alıcı gerçek konuma geri döner (bu da bir sıçramadır): bu yüzden
        # saldırı bitişinden sonraki 10 s yanlış alarm sayılmaz.
    return p.astype(np.float32), plan, etiket


def calistir(ot, giris, p: np.ndarray):
    pencereler = [p[i - PENCERE + 1:i + 1] for i in range(PENCERE - 1, len(p))]
    x = model_girdisi(pencereler)
    lg = np.concatenate([ot.run(None, {giris: x[i:i + 1]})[0] for i in range(len(x))])  # model girişi 1×18×64×1 (TIDL için sabit)
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)  # satır PENCERE-1'den başlar


def degerlendir(ot, giris, akislar, karar_ayar):
    yanlis, temiz_s, tespit, gecikmeler, toplam = 0, 0.0, 0, [], 0
    tur_say = {}
    for p, plan, etiket in akislar:
        olas = calistir(ot, giris, p)
        k = KararKatmani(**karar_ayar)
        alarm = np.zeros(len(p), dtype=bool)
        for j, o in enumerate(olas):
            alarm[PENCERE - 1 + j] = k.guncelle(o)["alarm"]
        # saldırı bölgesi + bitiş sonrası 10 s ve ilk pencere dolana kadar: yanlış alarm sayılmaz
        muaf = etiket.copy()
        for bas, son, _, _ in plan:
            muaf[son:son + 100] = True
        muaf[:PENCERE] = True
        acilis = np.flatnonzero(alarm[1:] & ~alarm[:-1]) + 1
        yanlis += int(np.sum(~muaf[acilis]))
        temiz_s += float(np.sum(~muaf)) / 10.0
        for bas, son, tur, _ in plan:
            toplam += 1
            ts = tur_say.setdefault(tur, [0, 0])
            ts[1] += 1
            pencere = alarm[bas:son + 30]
            if pencere.any():
                tespit += 1
                ts[0] += 1
                gecikmeler.append(int(np.argmax(pencere)) / 10.0)
    return {
        "yanlis_alarm_saatte": round(yanlis / max(temiz_s, 1) * 3600, 2),
        "temiz_sure_saat": round(temiz_s / 3600, 2),
        "tespit_orani": round(tespit / max(toplam, 1), 3),
        "saldiri_sayisi": toplam,
        "tespit_gecikmesi_medyan_s": round(float(np.median(gecikmeler)), 2) if gecikmeler else None,
        "tespit_gecikmesi_p90_s": round(float(np.percentile(gecikmeler, 90)), 2) if gecikmeler else None,
        "tur_bazinda_tespit": {t: round(a / b, 3) for t, (a, b) in tur_say.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--ucuslar", type=Path)
    p.add_argument("--kart", type=Path)
    p.add_argument("--tohum", type=int, default=7)
    p.add_argument("--cikti", type=Path)
    a = p.parse_args()
    ot = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    giris = ot.get_inputs()[0].name
    rng = np.random.default_rng(a.tohum)
    sonuc = {}
    ayar = {}
    if a.ucuslar:
        akislar = [akis_uret(np.load(f), rng, False) for f in sorted(a.ucuslar.glob("*.npy"))]
        akislar = [x for x in akislar if len(x[0]) > 400]
        sonuc["ucus_sim"] = degerlendir(ot, giris, akislar, ayar)
    if a.kart:
        akislar = []
        for f in sorted(a.kart.glob("*.npy")):
            k = np.load(f)
            for _ in range(4):  # aynı kayda 4 farklı GNSS gürültüsü ve saldırı planı
                akislar.append(akis_uret(k, rng, True))
        sonuc["kart_gercek_sensor"] = degerlendir(ot, giris, akislar, ayar)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    if a.cikti:
        a.cikti.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
