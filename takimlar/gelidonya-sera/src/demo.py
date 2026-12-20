"""Sunum modu: GERÇEK bir don gecesini (Kumluca, 19-20 Ocak 2026, en düşük -1,8 °C) hızlandırılmış oynatır.

Sahte veri değildir: veri/kumluca.csv'deki gerçek saatlik ölçümler kullanılır. Modelin bu geceyi ezberlememesi
için demo, varsayılan modelle çalışır; bu model 13.11.2025 sonrasını (test dönemini) hiç görmemiştir. Her 'adim_sn' saniyede
1 saat ilerler; jüri, sıcaklık düşmeden saatler önce uyarının çıktığını görür. Isıtıcı ise her zaman gerçek
sensöre göre çalışır (demo onu etkilemez).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pandas as pd

import karar

KOK = Path(__file__).resolve().parent
GECE_MIN = pd.Timestamp("2026-01-20 07:00")      # o gecenin en soğuk saati civarı


class Demo:
    def __init__(self, don_esik_c: float, temkin: float, takip_payi: float, adim_sn: float = 5.0):
        d = pd.read_csv(KOK.parent / "veri" / "kumluca.csv", parse_dates=["zaman"]).set_index("zaman")["gozlem"]
        self.seri = d.asfreq("h").interpolate(limit=3)
        self.bas = GECE_MIN - pd.Timedelta(hours=14)
        self.son = GECE_MIN + pd.Timedelta(hours=4)
        self.tahminci = karar.Tahminci()
        self.esik, self.temkin, self.takip = don_esik_c, temkin, takip_payi
        self.adim_sn = adim_sn
        self.durum: dict = {}
        self.kilit = threading.Lock()
        threading.Thread(target=self._dongu, daemon=True).start()

    def _dongu(self):
        while True:
            an = self.bas
            while an <= self.son:
                gecmis = self.seri[an - pd.Timedelta(hours=30):an]
                t = self.tahminci.tahmin(gecmis.index, gecmis.to_numpy(), self.esik, self.temkin, self.takip)
                gelecek = self.seri[an + pd.Timedelta(hours=1):an + pd.Timedelta(hours=6)]
                with self.kilit:
                    self.durum = {
                        "an": an.strftime("%d.%m.%Y %H:%M"),
                        "sicaklik_c": round(float(self.seri[an]), 1),
                        "tahmin": karar.asdict(t),
                        "gercek_min6": round(float(gelecek.min()), 1),
                        "gecmis": [[z.strftime("%d.%m %H:%M"), round(float(v), 1)]
                                   for z, v in self.seri[self.bas - pd.Timedelta(hours=10):an].items()],
                    }
                an += pd.Timedelta(hours=1)
                time.sleep(self.adim_sn)
            time.sleep(self.adim_sn * 3)

    def oku(self) -> dict:
        with self.kilit:
            return dict(self.durum)
