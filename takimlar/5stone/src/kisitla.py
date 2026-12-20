"""Kart yokken bilgisayarı karta yaklaştırmak için süreci kısıtlar (yalnızca geliştirme amaçlı).

O1'de 4 işlemci çekirdeği ve 4 GB bellek var; bu yüzden süreç 4 çekirdeğe ve 4 GB belleğe
sınırlanır, ekran kartı kullanılmaz. Bu bir KART BENZETİMİ DEĞİLDİR: çekirdek hızları ve
hızlandırıcı (C7x/MMA) farklıdır, buradaki FPS karttaki FPS'i göstermez.
"""
import os
import sys


def _windows(cekirdek, bellek_bayt):
    import ctypes
    from ctypes import wintypes as w

    class Temel(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Genis(ctypes.Structure):
        _fields_ = [("temel", Temel), ("io", ctypes.c_ulonglong * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("x", ctypes.c_size_t), ("y", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = k.CreateJobObjectW.restype = w.HANDLE
    k.SetProcessAffinityMask.argtypes = [w.HANDLE, ctypes.c_size_t]
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    surec = k.GetCurrentProcess()
    if not k.SetProcessAffinityMask(surec, sum(1 << c for c in cekirdek)):
        raise ctypes.WinError(ctypes.get_last_error())
    k.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
    k.SetPriorityClass(surec, 0x8000)  # normalin üstü: aynı çekirdekleri kullanan programlar ölçümü bozmasın
    b = Genis()
    b.temel.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    b.ProcessMemoryLimit = bellek_bayt
    is_nesnesi = k.CreateJobObjectW(None, None)
    if not (is_nesnesi and k.SetInformationJobObject(is_nesnesi, 9, ctypes.byref(b), ctypes.sizeof(b))
            and k.AssignProcessToJobObject(is_nesnesi, surec)):
        raise ctypes.WinError(ctypes.get_last_error())


def kisitla(cekirdek_sayisi=4, bellek_gb=4):
    """Süreci kısıtlar, kullanılan çekirdek numaralarını döndürür. Uygulanamazsa hata verir."""
    toplam = os.cpu_count()
    # Son çekirdekler: hibrit Intel işlemcilerde bunlar yavaş (verimli) çekirdeklerdir
    cekirdek = list(range(max(0, toplam - cekirdek_sayisi), toplam))
    bayt = int(bellek_gb * 1024 ** 3)
    if sys.platform == "win32":
        _windows(cekirdek, bayt)
    else:
        import resource
        os.sched_setaffinity(0, cekirdek)
        resource.setrlimit(resource.RLIMIT_AS, (bayt, bayt))
    return cekirdek
