"""Yerel FPS, gecikme ve bellek. Kart sonucu değildir.

CPU ve TIDL ayrı durur. TIDL sağlayıcısı yoksa ölçüm yazılmaz.
"""

import sys


def bellek_bayt():
    """Süreç tepe çalışma kümesi. Okunamazsa None döner."""
    if sys.platform == "win32":
        return _windows_tepe()
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss)
    return int(rss) * 1024


def tidl_durumu():
    """TIDL yolu ayrıdır. Sağlayıcı yokken çıkarım başlatılmaz."""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"durum": "NOT_TESTED", "neden": "onnxruntime_yok", "olcum": None}
    saglayicilar = list(ort.get_available_providers())
    if "TIDLExecutionProvider" not in saglayicilar and "TIDLCompilationProvider" not in saglayicilar:
        return {
            "durum": "NOT_TESTED",
            "neden": "tidl_saglayici_yok",
            "saglayicilar": saglayicilar,
            "olcum": None,
        }
    return {
        "durum": "SAGLAYICI_VAR",
        "neden": "kart_olcumu_yok",
        "saglayicilar": saglayicilar,
        "olcum": None,
    }


def yerel_satir(kare, ortalama_ms, p95_ms, saniye):
    return {
        "o1_olcumu": False,
        "olcum_yeri": "yerel",
        "yol": "cpu",
        "kare": kare,
        "gecikme_ort_ms": ortalama_ms,
        "gecikme_p95_ms": p95_ms,
        "fps": (1000.0 / ortalama_ms) if ortalama_ms else 0.0,
        "sure_s": saniye,
        "ram_bayt": bellek_bayt(),
        "tidl": tidl_durumu(),
    }


def _windows_tepe():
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
    cekirdek = ctypes.WinDLL("kernel32")
    fonksiyon = cekirdek.K32GetProcessMemoryInfo
    fonksiyon.argtypes = [wintypes.HANDLE, ctypes.POINTER(Sayac), wintypes.DWORD]
    fonksiyon.restype = wintypes.BOOL
    if not fonksiyon(cekirdek.GetCurrentProcess(), ctypes.byref(sayac), sayac.cb):
        return None
    return int(sayac.PeakWorkingSetSize)
