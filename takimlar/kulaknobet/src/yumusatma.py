"""Alarm smoothing (k-of-n + hysteresis) shared by evaluation and the live app (docs/06).

ON  when >= k of the last n drone probabilities are >= t_on.
OFF only after `kapatma` consecutive probabilities < t_off (t_off < t_on).
Decision i is made at time  i * hop_s + pencere_s  (the end of window i).
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

VARSAYILAN = {"esik": 0.5, "t_on": 0.5, "t_off": 0.3, "k": 3, "n": 4, "kapatma": 4}


def esik_yukle(yol: str | Path) -> dict:
    d = dict(VARSAYILAN)
    d.update(json.loads(Path(yol).read_text(encoding="utf-8")))
    if not d["t_off"] < d["t_on"]:
        raise ValueError("esik.json: t_off must be < t_on")
    return d


class Alarm:
    def __init__(self, t_on: float, t_off: float, k: int = 3, n: int = 4, kapatma: int = 4):
        if not t_off < t_on:
            raise ValueError("t_off must be < t_on")
        self.t_on, self.t_off, self.k, self.n, self.kapatma = t_on, t_off, k, n, kapatma
        self.sifirla()

    @classmethod
    def ayarlardan(cls, ayar: dict) -> "Alarm":
        return cls(ayar["t_on"], ayar["t_off"], int(ayar["k"]), int(ayar["n"]), int(ayar["kapatma"]))

    def sifirla(self) -> None:
        self.son = deque(maxlen=self.n)
        self.dusuk_seri = 0
        self.aktif = False

    def guncelle(self, p: float) -> bool:
        """Feed one drone probability; returns the alarm state after this decision."""
        self.son.append(p >= self.t_on)
        self.dusuk_seri = self.dusuk_seri + 1 if p < self.t_off else 0
        if not self.aktif and sum(self.son) >= self.k:
            self.aktif = True
            self.dusuk_seri = 0
        elif self.aktif and self.dusuk_seri >= self.kapatma:
            self.aktif = False
            self.son.clear()
        return self.aktif


def alarm_bolumleri(olasiliklar, hop_s: float, pencere_s: float, ayar: dict) -> list[tuple[float, float]]:
    """Run the alarm over a probability sequence -> list of (start_s, end_s) alarm segments."""
    alarm = Alarm.ayarlardan(ayar)
    bolumler, bas = [], None
    son_t = pencere_s
    for i, p in enumerate(olasiliklar):
        t = i * hop_s + pencere_s
        son_t = t
        aktif = alarm.guncelle(float(p))
        if aktif and bas is None:
            bas = t
        elif not aktif and bas is not None:
            bolumler.append((bas, t))
            bas = None
    if bas is not None:
        bolumler.append((bas, son_t + hop_s))
    return bolumler


def olay_degerlendir(bolumler, olaylar, toplam_s: float, tolerans_s: float = 1.0) -> dict:
    """Event-level scoring for one continuous clip.

    olaylar: list of (start_s, end_s) drone intervals. An event counts as detected if an alarm segment
    overlaps [start, end + tolerans]. An alarm segment that overlaps no [start - tol, end + tol] is a false alarm.
    """
    tespit, gecikmeler = 0, []
    for bas, bit in olaylar:
        ortusen = [(a, b) for a, b in bolumler if a < bit + tolerans_s and b > bas]
        if ortusen:
            tespit += 1
            gecikmeler.append(max(0.0, min(a for a, _ in ortusen) - bas))
    yanlis = sum(1 for a, b in bolumler
                 if not any(a < bit + tolerans_s and b > bas - tolerans_s for bas, bit in olaylar))
    olay_suresi = sum(min(toplam_s, bit + tolerans_s) - max(0.0, bas - tolerans_s) for bas, bit in olaylar)
    return {"olay": len(olaylar), "tespit": tespit, "gecikmeler": gecikmeler,
            "yanlis_alarm": yanlis, "arka_plan_s": max(0.0, toplam_s - olay_suresi)}
