"""V20 CPU pul oturumu süresi. Kart ölçümü değildir."""

import json
import math
import os
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "src"))

from vision.donanim import kimlik
from vision.pul_oturum import SENARYOLAR, kos

def _ram_bayt():
    """Süreç bellek kullanımı. Kart ölçümü değildir."""
    durum = Path("/proc/self/status")
    if durum.is_file():
        for satir in durum.read_text(encoding="utf-8").splitlines():
            if satir.startswith("VmRSS:"):
                return int(satir.split()[1]) * 1024
    try:
        import ctypes
        from ctypes import wintypes

        class Sayac(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        sayac = Sayac()
        sayac.cb = ctypes.sizeof(Sayac)
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Sayac), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(sayac), sayac.cb):
            return None
        return int(sayac.WorkingSetSize) or None
    except (AttributeError, OSError, ValueError):
        return None


def oturum_olcum(kareler, duvar, cpu0):
    """Bir pul oturumunun FPS, P95, RAM ve CPU özeti. Kart başarısı yazmaz."""
    cekirdek = os.cpu_count() or 1
    ham = None if duvar <= 0 else (time.process_time() - cpu0) / duvar * 100.0
    cpu = None if ham is None else round(ham / cekirdek, 1)
    sureler = sorted(k["sure_ms"] for k in kareler)
    p95 = sureler[min(len(sureler) - 1, math.ceil(0.95 * len(sureler)) - 1)] if sureler else None
    ortalama = sum(sureler) / len(sureler) if sureler else None
    return {
        "fps": None if not ortalama else round(1000.0 / ortalama, 2),
        "p95_ms": p95,
        "ram_bayt": _ram_bayt(),
        "cpu_yuzde": cpu,
        "cpu_cekirdek": cekirdek,
        "sure_ms": round(duvar * 1000, 1),
        "sentetik": True,
        "fiziksel_kamera_testi": False,
        "o1_basari": False,
    }


def olc(ad):
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    sonuc = kos(ad, yenile=True)
    duvar = time.perf_counter() - t0
    olcum = oturum_olcum(sonuc["kareler"], duvar, cpu0)
    donanim = kimlik()
    return {
        "ad": ad,
        "sentetik": True,
        "fiziksel_kamera_testi": False,
        "o1_basari": False,
        "kart_olcumu": bool(donanim["o1_ortam_izi"]),
        "prova": donanim["prova"],
        "donanim": donanim,
        "sure_ms": olcum["sure_ms"],
        "kare_ms": [k["sure_ms"] for k in sonuc["kareler"]],
        "fps": olcum["fps"],
        "p95_ms": olcum["p95_ms"],
        "ram_bayt": olcum["ram_bayt"],
        "cpu_yuzde": olcum["cpu_yuzde"],
        "cpu_cekirdek": olcum["cpu_cekirdek"],
        "verify": sonuc["verify"],
        "not": "Sentetik senaryo. Fiziksel kamera testi değildir. Kart izi yoksa bu prova ölçümüdür.",
    }


if __name__ == "__main__":
    secim = sys.argv[1] if len(sys.argv) > 1 else "basarili"
    if secim == "uc":
        kayit = {"senaryo": [olc(ad) for ad in ("basarili", "basarisiz", "belirsiz") if ad in SENARYOLAR]}
    else:
        kayit = olc(secim)
    hedef = KOK / "cikti"
    hedef.mkdir(exist_ok=True)
    (hedef / "pul-performans.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(kayit, ensure_ascii=False))
