"""SkyGuard-RL arayüzü: donanım keşfi ve sensör okuma.

Yalnızca kartın gerçekten sunduğu arayüzler okunur (sysfs, /proc, V4L2, TI perf_stats).
Bir sensör yoksa sonuç boş/None döner ve arayüz "algılanmadı" gösterir; hiçbir zaman
uydurma değer üretilmez. Testler için `kok` ile sahte bir sysfs ağacı verilebilir.

Yalnızca Python standart kütüphanesi kullanılır.
"""

from __future__ import annotations

import ctypes
import fcntl
import glob
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path


def _oku(yol: Path | str, varsayilan=None):
    try:
        return Path(yol).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return varsayilan


def _sayi(yol: Path | str):
    m = _oku(yol)
    try:
        return float(m) if m is not None else None
    except ValueError:
        return None


# ---------------------------------------------------------------- sıcaklık ve fan
def termal_bolgeler(kok: str = "/") -> list[dict]:
    """/sys/class/thermal/thermal_zone*: [{ad, sicaklik_c}]"""
    sonuc = []
    for z in sorted(Path(kok, "sys/class/thermal").glob("thermal_zone*")):
        t = _sayi(z / "temp")
        if t is None:
            continue
        sonuc.append({"ad": _oku(z / "type", z.name), "sicaklik_c": round(t / 1000.0, 2)})
    return sonuc


def fanlar(kok: str = "/") -> list[dict]:
    """hwmon altındaki fanlar: [{ad, devir_rpm, pwm_yuzde}]"""
    sonuc = []
    for h in sorted(Path(kok, "sys/class/hwmon").glob("hwmon*")):
        ad = _oku(h / "name", h.name)
        devir = _sayi(h / "fan1_input")
        pwm = _sayi(h / "pwm1")
        if devir is None and pwm is None:
            continue
        sonuc.append({"ad": ad, "devir_rpm": devir,
                      "pwm_yuzde": round(pwm / 255 * 100, 1) if pwm is not None else None})
    return sonuc


# ---------------------------------------------------------------- IIO (IMU, nem, sıcaklık)
IMU_TURLERI = {"accel": ("ivmeolcer", "m/s²"), "anglvel": ("jiroskop", "rad/s"),
               "magn": ("manyetometre", "G")}


def _iio_kanal(d: Path, onek: str):
    """(raw + offset) * scale; yoksa input. Kanal yoksa None."""
    giris = _sayi(d / f"{onek}_input")
    if giris is not None:
        return giris
    ham = _sayi(d / f"{onek}_raw")
    if ham is None:
        return None
    tur = onek.rsplit("_", 1)[0] if onek.endswith(("_x", "_y", "_z")) else onek
    olcek = _sayi(d / f"{onek}_scale")
    if olcek is None:
        olcek = _sayi(d / f"{tur}_scale")
    ofset = _sayi(d / f"{onek}_offset")
    if ofset is None:
        ofset = _sayi(d / f"{tur}_offset")
    return (ham + (ofset or 0.0)) * (olcek if olcek is not None else 1.0)


def iio_aygitlar(kok: str = "/") -> list[dict]:
    """IIO aygıtlarını ve hangi büyüklükleri ölçtüklerini listeler."""
    sonuc = []
    for d in sorted(Path(kok, "sys/bus/iio/devices").glob("iio:device*")):
        dosyalar = {p.name for p in d.iterdir()} if d.is_dir() else set()
        eksenler = {}
        for tur in IMU_TURLERI:
            ek = [e for e in "xyz" if f"in_{tur}_{e}_raw" in dosyalar or f"in_{tur}_{e}_input" in dosyalar]
            if ek:
                eksenler[tur] = ek
        sonuc.append({
            "yol": str(d), "ad": _oku(d / "name", d.name), "imu": eksenler,
            "sicaklik": "in_temp_raw" in dosyalar or "in_temp_input" in dosyalar,
            "nem": "in_humidityrelative_raw" in dosyalar or "in_humidityrelative_input" in dosyalar,
            "ornekleme_hz": _sayi(d / "sampling_frequency") or _sayi(d / "in_accel_sampling_frequency"),
        })
    return sonuc


def iio_cevre_oku(aygit: dict) -> dict:
    """Sıcaklık (°C) ve bağıl nem (%) — IIO birimleri mili-°C ve mili-%'dir."""
    d = Path(aygit["yol"])
    s = {}
    if aygit["sicaklik"]:
        v = _iio_kanal(d, "in_temp")
        s["sicaklik_c"] = round(v / 1000.0, 2) if v is not None else None
    if aygit["nem"]:
        v = _iio_kanal(d, "in_humidityrelative")
        s["nem_yuzde"] = round(v / 1000.0, 2) if v is not None else None
    return s


def iio_imu_oku(aygit: dict) -> dict:
    d = Path(aygit["yol"])
    return {tur: [_iio_kanal(d, f"in_{tur}_{e}") for e in eks] for tur, eks in aygit["imu"].items()}


# ---------------------------------------------------------------- işlemci ve bellek
class CpuYuku:
    """/proc/stat farkından çekirdek başına ve toplam kullanım yüzdesi."""

    def __init__(self, kok: str = "/"):
        self.yol = Path(kok, "proc/stat")
        self.onceki = self._oku()

    def _oku(self) -> dict:
        s = {}
        for satir in (_oku(self.yol, "") or "").splitlines():
            if not satir.startswith("cpu"):
                continue
            p = satir.split()
            v = list(map(int, p[1:]))
            bos = v[3] + (v[4] if len(v) > 4 else 0)
            s[p[0]] = (sum(v[:8]), bos)
        return s

    def oku(self) -> dict:
        simdi = self._oku()
        sonuc = {}
        for k, (top, bos) in simdi.items():
            if k in self.onceki:
                dt, db = top - self.onceki[k][0], bos - self.onceki[k][1]
                if dt > 0:
                    sonuc[k] = round(100.0 * (1 - db / dt), 1)
        self.onceki = simdi
        return sonuc


def bellek(kok: str = "/") -> dict:
    m = {}
    for satir in (_oku(Path(kok, "proc/meminfo"), "") or "").splitlines():
        a, _, v = satir.partition(":")
        if v.strip():
            m[a] = int(v.split()[0])
    if "MemTotal" not in m:
        return {}
    top, kul = m["MemTotal"], m.get("MemAvailable", m.get("MemFree", 0))
    return {"toplam_mib": round(top / 1024), "kullanilan_mib": round((top - kul) / 1024),
            "yuzde": round(100.0 * (top - kul) / top, 1),
            "cma_toplam_mib": round(m["CmaTotal"] / 1024) if "CmaTotal" in m else None,
            "cma_bos_mib": round(m["CmaFree"] / 1024) if "CmaFree" in m else None}


def yuk_ortalamasi(kok: str = "/"):
    p = (_oku(Path(kok, "proc/loadavg"), "") or "").split()
    return [float(x) for x in p[:3]] if len(p) >= 3 else None


# ---------------------------------------------------------------- C7x / hızlandırıcı yükü
class _CpuYukYapisi(ctypes.Structure):
    _fields_ = [("cpu_load", ctypes.c_uint32), ("hwi_load", ctypes.c_uint32),
                ("swi_load", ctypes.c_uint32)]


class TiYuk:
    """TI perf_stats (libtivision_apps) üzerinden uzak çekirdek (C7x, R5F) yükü.

    Bu API /dev/mem ister: yalnızca root olarak ve TIDL oturumu açıkken (appInit'i TIDL
    çalışma zamanı yapar) kullanılabilir. Aksi halde `neden` alanı açıklama taşır.
    """

    KUTUPHANE = "/usr/lib/libtivision_apps.so"

    def __init__(self, tidl_acik: bool):
        self.lib = None
        self.cekirdekler: list[tuple[int, str]] = []
        self.neden = None
        if not tidl_acik:
            self.neden = "TIDL oturumu açık değil"
            return
        if os.geteuid() != 0:
            self.neden = "root gerekli"
            return
        if not os.path.exists(self.KUTUPHANE):
            self.neden = "libtivision_apps.so yok"
            return
        try:
            lib = ctypes.CDLL(self.KUTUPHANE)
            lib.appIpcIsCpuEnabled.argtypes = [ctypes.c_uint32]
            lib.appIpcIsCpuEnabled.restype = ctypes.c_uint32
            lib.appPerfStatsCpuLoadGet.argtypes = [ctypes.c_uint32, ctypes.POINTER(_CpuYukYapisi)]
            lib.appPerfStatsCpuLoadGet.restype = ctypes.c_int32
            # J722S için karttaki app_ipc.h tanımları (APP_IPC_CPU_C7x_1 ve _2).
            for i, ad in ((3, "C7x 1"), (4, "C7x 2")):
                if lib.appIpcIsCpuEnabled(i):
                    self.cekirdekler.append((i, ad))
            self.lib = lib
            if not self.cekirdekler:
                self.neden = "uzak çekirdek listelenemedi"
        except (OSError, AttributeError) as e:
            self.neden = f"perf_stats yüklenemedi: {e}"

    def oku(self) -> list[dict]:
        if self.lib is None:
            return []
        sonuc = []
        for i, ad in self.cekirdekler:
            y = _CpuYukYapisi()
            if self.lib.appPerfStatsCpuLoadGet(ctypes.c_uint32(i), ctypes.byref(y)) == 0:
                if y.cpu_load <= 10000:
                    sonuc.append({"ad": ad, "yuzde": y.cpu_load / 100.0})
        return sonuc


def remoteproc(kok: str = "/") -> list[dict]:
    return [{"ad": _oku(r / "name", r.name), "durum": _oku(r / "state"), "yazilim": _oku(r / "firmware")}
            for r in sorted(Path(kok, "sys/class/remoteproc").glob("remoteproc*"))]


# ---------------------------------------------------------------- kameralar
_VIDIOC_QUERYCAP = 0x80685600
_CAP_VIDEO_CAPTURE, _CAP_VIDEO_CAPTURE_MPLANE = 0x1, 0x1000
_CAP_M2M, _CAP_M2M_MPLANE, _CAP_DEVICE_CAPS = 0x8000, 0x4000, 0x80000000


def _querycap(aygit: str):
    try:
        fd = os.open(aygit, os.O_RDWR | os.O_NONBLOCK)
    except OSError as e:
        return None, str(e)
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
        surucu = bytes(buf[0:16]).split(b"\0")[0].decode(errors="replace")
        kart = bytes(buf[16:48]).split(b"\0")[0].decode(errors="replace")
        yetenek, aygit_yet = struct.unpack_from("<II", buf, 84)
        if yetenek & _CAP_DEVICE_CAPS:
            yetenek = aygit_yet
        return {"surucu": surucu, "kart": kart, "yetenek": yetenek}, None
    except OSError as e:
        return None, str(e)
    finally:
        os.close(fd)


def kameralar(kok: str = "/") -> list[dict]:
    """Görüntü yakalayabilen V4L2 aygıtları ve TI'nin kamera bağlantı adları.

    Kodek (Wave5 VPU gibi bellekten belleğe) aygıtları `yakalama=False` ile döner.
    """
    dev = Path(kok, "dev")
    sonuc, gorulen = [], set()
    for bag in sorted(glob.glob(str(dev / "video-*-cam*"))):
        if not os.path.exists(bag):
            continue
        gercek = os.path.realpath(bag)
        tur = "imx219" if "imx219" in bag else ("usb" if "usb" in bag else "csi")
        sonuc.append({"aygit": bag, "gercek": gercek, "tur": tur, "ad": Path(bag).name,
                      "yakalama": True, "kaynak": "imx219" if tur == "imx219" else bag})
        gorulen.add(gercek)
    for v in sorted(glob.glob(str(dev / "video[0-9]*")), key=lambda p: int(p.rsplit("video", 1)[1])):
        if os.path.realpath(v) in gorulen:
            continue
        ad = _oku(Path(kok, "sys/class/video4linux", Path(v).name, "name"), Path(v).name)
        bilgi, hata = _querycap(v) if kok == "/" else (None, "sınama")
        if bilgi:
            y = bilgi["yetenek"]
            yakalama = bool(y & (_CAP_VIDEO_CAPTURE | _CAP_VIDEO_CAPTURE_MPLANE)) and not y & (_CAP_M2M | _CAP_M2M_MPLANE)
            surucu = bilgi["surucu"]
        else:
            low = ad.lower()
            yakalama = not any(k in low for k in ("codec", "decoder", "encoder", "wave5", "m2m"))
            surucu = None
        tur = "usb" if surucu == "uvcvideo" else ("kodek" if not yakalama else "v4l2")
        sonuc.append({"aygit": v, "gercek": v, "tur": tur, "ad": ad, "surucu": surucu,
                      "yakalama": yakalama, "kaynak": v, "hata": hata})
    return sonuc


# ---------------------------------------------------------------- arka plan okuyucu
class Sensorler:
    """Sensörleri kendi gerçek okuma hızlarında okuyan arka plan iş parçacığı.

    Her grup için ölçülen okuma hızı (Hz) da tutulur; arayüz bunu gösterir.
    """

    ARALIK = {"termal": 0.5, "cevre": 1.0, "sistem": 1.0, "hizlandirici": 1.0}

    def __init__(self, kok: str = "/", imu_hz_ust: float = 50.0):
        self.kok = kok
        self.iio = iio_aygitlar(kok)
        self.hareket = [a for a in self.iio if a["imu"]]
        self.imu = None
        if self.hareket:
            hizlar = [a["ornekleme_hz"] for a in self.hareket if a["ornekleme_hz"]]
            self.imu = {
                "ad": ", ".join(a["ad"] for a in self.hareket),
                "imu": {k: v for a in self.hareket for k, v in a["imu"].items()},
                "ornekleme_hz": min(hizlar, default=None),
            }
        self.cevre = [a for a in self.iio if a["sicaklik"] or a["nem"]]
        self.imu_aralik = 1.0 / min(self.imu["ornekleme_hz"] or imu_hz_ust, imu_hz_ust) if self.imu else None
        self.cpu = CpuYuku(kok)
        self.ti: TiYuk | None = None
        self.ti_neden = "TIDL oturumu açık değil"
        self.kilit = threading.Lock()
        self.son: dict = {}
        self.surum = 0
        self.imu_kuyruk: deque = deque(maxlen=2000)
        self.hizlar: dict[str, float] = {}
        self._sayac: dict[str, deque] = {}
        self.calisiyor = False

    def hizlandirici_ayarla(self, tidl_acik: bool):
        self.ti = TiYuk(tidl_acik)
        self.ti_neden = self.ti.neden

    def baslat(self):
        if self.calisiyor:
            return
        self.calisiyor = True
        threading.Thread(target=self._dongu, name="sensorler", daemon=True).start()
        if self.imu:
            threading.Thread(target=self._imu_dongu, name="imu", daemon=True).start()

    def durdur(self):
        self.calisiyor = False

    def _isaretle(self, grup: str, t: float):
        q = self._sayac.setdefault(grup, deque(maxlen=20))
        q.append(t)
        if len(q) > 1 and q[-1] > q[0]:
            self.hizlar[grup] = round((len(q) - 1) / (q[-1] - q[0]), 2)

    def tek_okuma(self) -> dict:
        """Tüm grupları bir kez okur (arka plan iş parçacığı olmadan da kullanılabilir)."""
        return {
            "termal": termal_bolgeler(self.kok), "fan": fanlar(self.kok),
            "cevre": [dict(ad=a["ad"], **iio_cevre_oku(a)) for a in self.cevre],
            "cpu": self.cpu.oku(), "bellek": bellek(self.kok), "yuk": yuk_ortalamasi(self.kok),
            "hizlandirici": self.ti.oku() if self.ti else [],
        }

    def _dongu(self):
        sonraki = {g: 0.0 for g in self.ARALIK}
        while self.calisiyor:
            simdi = time.monotonic()
            guncel = {}
            try:
                if simdi >= sonraki["termal"]:
                    guncel["termal"] = termal_bolgeler(self.kok)
                    guncel["fan"] = fanlar(self.kok)
                    self._isaretle("termal", simdi); sonraki["termal"] = simdi + self.ARALIK["termal"]
                if simdi >= sonraki["cevre"]:
                    guncel["cevre_t"] = time.time()
                    guncel["cevre"] = [dict(ad=a["ad"], **iio_cevre_oku(a)) for a in self.cevre]
                    if self.cevre:
                        self._isaretle("cevre", simdi)
                    sonraki["cevre"] = simdi + self.ARALIK["cevre"]
                if simdi >= sonraki["sistem"]:
                    guncel["cpu"] = self.cpu.oku()
                    guncel["bellek"] = bellek(self.kok)
                    guncel["yuk"] = yuk_ortalamasi(self.kok)
                    self._isaretle("sistem", simdi); sonraki["sistem"] = simdi + self.ARALIK["sistem"]
                if simdi >= sonraki["hizlandirici"]:
                    guncel["hizlandirici"] = self.ti.oku() if self.ti else []
                    if guncel["hizlandirici"]:
                        self._isaretle("hizlandirici", simdi)
                    sonraki["hizlandirici"] = simdi + self.ARALIK["hizlandirici"]
            except Exception as e:  # bir sensör hatası okuyucuyu durdurmasın
                guncel["hata"] = str(e)
            if guncel:
                with self.kilit:
                    self.son.update(guncel)
                    self.son["t"] = time.time()
                    self.son["hizlar_hz"] = dict(self.hizlar)
                    self.surum += 1
            time.sleep(max(0.05, min(sonraki.values()) - time.monotonic()))

    def _imu_dongu(self):
        while self.calisiyor:
            t0 = time.monotonic()
            try:
                v = {}
                for aygit in self.hareket:
                    v.update(iio_imu_oku(aygit))
                with self.kilit:
                    self.imu_kuyruk.append((time.time(), v))
                self._isaretle("imu", t0)
            except Exception:
                pass
            time.sleep(max(0.0, self.imu_aralik - (time.monotonic() - t0)))

    def anlik(self) -> tuple[int, dict]:
        with self.kilit:
            return self.surum, dict(self.son)

    def imu_al(self, son: float) -> list:
        # Her SSE istemcisi kendi imlecini tutar.
        with self.kilit:
            return [ornek for ornek in self.imu_kuyruk if ornek[0] > son]

    def ozet(self) -> dict:
        """Arayüzün statik donanım paneli için."""
        return {
            "imu": ({"ad": self.imu["ad"], "eksenler": self.imu["imu"], "ornekleme_hz": self.imu["ornekleme_hz"]}
                    if self.imu else None),
            "iio": [{"ad": a["ad"], "sicaklik": a["sicaklik"], "nem": a["nem"], "imu": bool(a["imu"])}
                    for a in self.iio],
            "hizlandirici_neden": self.ti_neden,
            "hizlandirici_cekirdek": [ad for _, ad in self.ti.cekirdekler] if self.ti else [],
            "remoteproc": remoteproc(self.kok),
        }
