#!/usr/bin/env python3
"""OxiGuard yer istasyonu arayüzü (PC): oxipilot simülasyon uçuşunu gerçek zamanlı olarak
T3-GEM-O1'e akıtır, GNSS akışına canlı spoofing saldırısı enjekte eder ve kartın kararlarını gösterir.

    python demo/arayuz.py --ucus ucus.npy --kart 192.168.137.26 --senaryo
    tarayıcı: http://127.0.0.1:8080

--senaryo verilirse saldırılar zaman çizelgesine göre otomatik başlar (video için); verilmezse
arayüzdeki düğmelerle başlatılır.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ozellik import S  # noqa: E402

POS = [S["gnss_n_m"], S["gnss_e_m"], S["gnss_d_m"]]
VEL = [S["gnss_vn"], S["gnss_ve"], S["gnss_vd"]]
SENARYO = [  # (başlangıç s, saldırı, parametre, süre s)
    (14.0, "suruklenme", 0.6, 16.0),
    (40.0, "sicrama", 60.0, 10.0),
    (60.0, "gecikme", 15, 12.0),
]


class Durum:
    def __init__(self):
        self.kilit = threading.Lock()
        self.olaylar: list[dict] = []
        self.saldiri = None  # (tur, param, baslangic_t)
        self.kart = {}

    def ekle(self, olay):
        with self.kilit:
            self.olaylar.append(olay)
            del self.olaylar[:-4000]


D = Durum()


def akis(ucus: np.ndarray, kart: tuple, senaryo: bool):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(0.08)
    rng = np.random.default_rng(3)
    gecmis = []
    t0 = time.perf_counter()
    for i, satir in enumerate(ucus):
        t = i * 0.1
        if senaryo:
            for bas, tur, prm, sure in SENARYO:
                if abs(t - bas) < 0.05:
                    D.saldiri = (tur, prm, t)
                if abs(t - (bas + sure)) < 0.05:
                    D.saldiri = None
        gercek = satir.astype(np.float64).copy()
        gecmis.append(gercek.copy())
        r = gercek.copy()
        etiket = "temiz"
        if D.saldiri:
            tur, prm, tb = D.saldiri
            tau = t - tb
            etiket = tur
            if tur == "suruklenme":
                yon = np.array([0.8, 0.6, 0.0])
                r[VEL] += prm * tau * yon
                r[POS] += 0.5 * prm * tau * tau * yon
            elif tur == "sicrama":
                r[POS] += prm * np.array([0.6, -0.8, 0.0])
            elif tur == "gecikme":
                kaynak = gecmis[max(0, len(gecmis) - 1 - int(prm))]
                r[POS], r[VEL] = kaynak[POS], kaynak[VEL]
            r[S["gnss_uydu"]] = max(r[S["gnss_uydu"]], 18)
        r[VEL] += rng.normal(0, 0.05, 3)
        r[S["t_s"]] = t
        s.sendto(json.dumps({"satir": [float(v) for v in r], "t": t}).encode(), kart)
        cevap = {}
        try:
            cevap = json.loads(s.recv(65536))
        except (socket.timeout, OSError):
            pass
        if cevap:
            D.kart = {k: cevap.get(k) for k in ("kart", "saglayici")}
        D.ekle({
            "t": round(t, 1), "gn": float(gercek[POS[0]]), "ge": float(gercek[POS[1]]),
            "sn": float(r[POS[0]]), "se": float(r[POS[1]]), "irtifa": float(-gercek[POS[2]]),
            "hiz": float(np.hypot(*gercek[VEL[:2]])), "etiket": etiket,
            "olasilik": cevap.get("olasilik"), "karar": cevap.get("karar"),
            "gecikme_ms": cevap.get("gecikme_ms"),
        })
        bekle = t0 + (i + 1) * 0.1 - time.perf_counter()
        if bekle > 0:
            time.sleep(bekle)


SAYFA = (Path(__file__).resolve().parent / "arayuz.html").read_text(encoding="utf-8")


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _yaz(self, kod, govde, tur):
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):
        if self.path.startswith("/veri"):
            n = int(self.path.split("=")[-1]) if "=" in self.path else 0
            with D.kilit:
                yeni = D.olaylar[n:]
                toplam = len(D.olaylar)
            self._yaz(200, json.dumps({"olaylar": yeni, "n": toplam, "kart": D.kart,
                                       "saldiri": D.saldiri[0] if D.saldiri else None}).encode(),
                      "application/json")
        else:
            self._yaz(200, SAYFA.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        tur = self.path.strip("/")
        prm = {"suruklenme": 0.6, "sicrama": 60.0, "gecikme": 15}.get(tur)
        t = D.olaylar[-1]["t"] if D.olaylar else 0.0
        D.saldiri = (tur, prm, t) if prm is not None else None
        self._yaz(200, b"{}", "application/json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ucus", type=Path, required=True)
    p.add_argument("--kart", default="192.168.137.26")
    p.add_argument("--port", type=int, default=15000)
    p.add_argument("--http", type=int, default=8080)
    p.add_argument("--senaryo", action="store_true")
    p.add_argument("--bekle", type=float, default=0.0, help="akış başlamadan önce bekleme, s")
    a = p.parse_args()
    ucus = np.load(a.ucus)
    sunucu = ThreadingHTTPServer(("127.0.0.1", a.http), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"arayüz: http://127.0.0.1:{a.http}", flush=True)
    time.sleep(a.bekle)
    akis(ucus, (a.kart, a.port), a.senaryo)
    time.sleep(3600)


if __name__ == "__main__":
    main()
