#!/usr/bin/env python3
"""OxiGuard kart servisi: T3-GEM-O1'in A53 çekirdeklerinde çalışır, her şey kart üzerindedir.

Veri yolu:

    ICM-20948 IMU + LPS22DF baro ──SPI──> MAIN R5F: oxipilot (embassy-k3)
        ──RPMsg──> k3-bridge (A53, udp 127.0.0.1:14550)
        ──MAVLink ATTITUDE 25 Hz, LOCAL_POSITION_NED 5 Hz──> bu servis
            + GNSS alıcı/spoofer benzetimi (kartta GNSS alıcısı yok)
            → 10 Hz öznitelik satırı → 64 satırlık pencere → OxiGuard-CNN (ONNX Runtime, kartta)
            → karar katmanı (histerezis)
        ──MAVLink──> OxiDeck (yer istasyonu, PC): R5F'in tüm mesajları + GNSS konumu
                     (GLOBAL_POSITION_INT, GPS_RAW_INT) + OxiGuard uyarıları (STATUSTEXT)
        ──HTTP :8090──> OxiGuard paneli (tarayıcı) ve saldırı düğmeleri

PC yalnızca gösterir ve düğme komutu gönderir; çıkarım yalnızca bu kartta yapılır.

    python3 src/kart_servisi.py --oxideck 192.168.137.1:14550
    python3 src/kart_servisi.py --kayit veri/kart_kaydi.npy --sure 900   # eğitim için gerçek sensör kaydı

Kartın R5F'i ham ivmeölçer örneğini MAVLink'te yayınlamaz; IMU'dan gelen bilgi oxipilot'un
gerçek ICM-20948 ölçümlerinden hesapladığı tutum (dördey), açısal hız (jiroskop) ve dikey hızdır.
Özgül kuvvet bunlardan f = Rᵀ(a_NED − g) ile kurulur (a_NED: dikey hızın türevi, yatay ivme 0).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
import mavlink_mini as mav  # noqa: E402
from gnss_sim import EV_ALT_M, GnssAlici, Spoofer, ned_to_latlon  # noqa: E402
from karar import SINIFLAR, KararKatmani  # noqa: E402
from ozellik import PENCERE, SUTUNLAR, G, model_girdisi  # noqa: E402

KOPRU = ("127.0.0.1", 14550)
ADLAR = {"sicrama": "sıçrama", "suruklenme": "sürükleme", "gecikme": "meaconing"}
ALARM_METNI = "OxiGuard: GNSS SPOOFING tespit edildi"
POLITIKALAR = {
    "uyar": "yalnız uyar",
    "karantina": "GNSS karantinası",
    "althold": "karantina + AltHold (GNSS'siz irtifa tutma)",
    "inis": "karantina + iniş",
}


def euler_dordey(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def dordey_matris(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


class R5fAkisi:
    """k3-bridge'den gelen MAVLink'i okur; OxiDeck ile arasında köprü kurar."""

    # Sim uçuşu modunda aracın konumunu/tutumunu kayıttaki uçuş verir; masadaki R5F'in bu
    # mesajları OxiDeck'e iletilmez (parametre, STATUSTEXT, COMMAND_ACK yine iletilir).
    SIM_GIZLE = {0, 1, 24, 30, 31, 32, 33, 74}

    def __init__(self, oxideck, sim=False):
        self.sim = sim
        self.autopilot = None
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("0.0.0.0", 14555))
        self.oxideck = oxideck
        self.kilit = threading.Lock()
        self.tutum = None            # (roll, pitch, yaw)
        self.jiro: list = []         # bu 100 ms içindeki açısal hızlar
        self.vz = 0.0
        self.z = 0.0
        self.a_d = 0.0
        self._vz_onceki = None
        self.zaman_ms = 0
        self.sayac = collections.Counter()
        self.son_gcs = 0.0
        self.mod = "?"
        self.silahli = False
        self.acklar: collections.deque = collections.deque(maxlen=20)
        self.kod = mav.Kodlayici(mav.GCS_SISTEM, 190)
        threading.Thread(target=self._dinle, daemon=True).start()
        threading.Thread(target=self._kalp, daemon=True).start()

    def _kalp(self):
        while True:  # OxiDeck bağlı değilken köprünün eşi olarak kalmak için GCS heartbeat'i
            if time.time() - self.son_gcs > 2.0:
                self.s.sendto(self.kod.heartbeat_gcs(), KOPRU)
            time.sleep(1.0)

    def _dinle(self):
        while True:
            veri, adres = self.s.recvfrom(65536)
            if adres == KOPRU:
                if self.oxideck:
                    if not self.sim:
                        self.s.sendto(veri, self.oxideck)
                    else:
                        for msgid, _, ham in mav.cerceveler(veri):
                            if msgid not in self.SIM_GIZLE:
                                self.s.sendto(ham, self.oxideck)
                self._isle(veri)
            else:  # yer istasyonundan araca
                self.son_gcs = time.time()
                self.s.sendto(veri, KOPRU)

    def _isle(self, veri):
        for msgid, yuk, _ in mav.cerceveler(veri):
            self.sayac[msgid] += 1
            m = mav.coz(msgid, yuk) if msgid in (0, 30, 32, 77) else None
            if not m:
                continue
            if msgid == 0:
                if m["type"] != 6:  # GCS değil, aracın kendisi
                    c = m["custom_mode"]
                    self.mod = mav.MOD_ADLARI[c] if c < len(mav.MOD_ADLARI) else str(c)
                    self.silahli = bool(m["base_mode"] & 128)
                    self.autopilot = m["autopilot"]
                continue
            if msgid == 77:
                self.acklar.append((time.time(), m["command"], m["result"]))
                continue
            with self.kilit:
                self.zaman_ms = m["time_boot_ms"]
                if msgid == 30:
                    self.tutum = (m["roll"], m["pitch"], m["yaw"])
                    self.jiro.append((m["rollspeed"], m["pitchspeed"], m["yawspeed"]))
                else:
                    t = m["time_boot_ms"] / 1000.0
                    vz = m["vz"] if math.isfinite(m["vz"]) else 0.0
                    if self._vz_onceki and t > self._vz_onceki[0]:
                        a = (vz - self._vz_onceki[1]) / (t - self._vz_onceki[0])
                        self.a_d = 0.5 * self.a_d + 0.5 * max(-20.0, min(20.0, a))
                    self._vz_onceki = (t, vz)
                    self.vz = vz
                    self.z = m["z"] if math.isfinite(m["z"]) else self.z

    def komut_gonder(self, komut: int, p1=0.0, p2=0.0) -> None:
        """oxipilot'a (R5F, sistem 1 bileşen 1) COMMAND_LONG; yanıt COMMAND_ACK ile gelir."""
        self.s.sendto(self.kod.mesaj(76, p1, p2, 0, 0, 0, 0, 0, komut, 1, 1, 0), KOPRU)

    def gonder(self, cerceve: bytes):
        if self.oxideck:
            self.s.sendto(cerceve, self.oxideck)

    def imu_satiri(self):
        """(özgül kuvvet gövde 3, jiro 3, dördey 4, irtifa) ya da tutum henüz yoksa None."""
        with self.kilit:
            if self.tutum is None:
                return None
            q = euler_dordey(*self.tutum)
            jiro = np.mean(self.jiro, axis=0) if self.jiro else np.zeros(3)
            self.jiro = []
            a_ned = np.array([0.0, 0.0, self.a_d])
            irtifa = -self.z
        f = dordey_matris(q).T @ (a_ned - np.array([0.0, 0.0, G]))
        return f, jiro, q, irtifa


class Servis:
    def __init__(self, a):
        self.a = a
        self.r5f = R5fAkisi(a.oxideck, sim=bool(a.ucus))
        self.ucus = np.load(a.ucus).astype(np.float64) if a.ucus else None
        self.arac = mav.Kodlayici(mav.SISTEM_ID, 1)   # sim uçuşunda aracın kendisi adına
        self.rng = np.random.default_rng()
        self.alici = GnssAlici(self.rng)
        self.spoofer = Spoofer()
        self.karar = KararKatmani()
        self.kod = mav.Kodlayici(mav.SISTEM_ID, mav.OXIGUARD_BILESEN)
        self.tampon = collections.deque(maxlen=PENCERE)
        self.kilit = threading.Lock()
        self.gecmis = collections.deque(maxlen=900)
        self.son = {}
        self.kayit = []
        self.kart = socket.gethostname()
        self.ot = None
        self.saglayici = "—"
        if not a.kayit:
            from cikarim import oturum_ac
            self.ot, self.saglayici = oturum_ac(a.model)
            self.giris = self.ot.get_inputs()[0].name
        self.gecikmeler = collections.deque(maxlen=100)
        self.politika = a.politika
        self.karantina = False
        self.guvenilir = np.zeros(3)          # karantinada yayınlanan son güvenilir konum
        self.konumlar = collections.deque(maxlen=120)  # (ema, konum) son 12 s
        self.eylemler: collections.deque = collections.deque(maxlen=12)
        self.bekleyen_ack = None
        self.son_kritik = 0.0
        self.inis_z = None
        self.kestirim = None    # sim aracının OxiDeck'e gösterilen konum kestirimi
        self.sim_mod = None     # sim uçuşunda OxiGuard'ın verdirdiği mod (None: görev sürüyor)

    def eylem(self, metin: str):
        print("EYLEM:", metin, flush=True)
        with self.kilit:
            self.eylemler.append({"zaman": time.strftime("%H:%M:%S"), "metin": metin})

    # --- saldırı altında ne yapılır ---
    def alarm_acildi(self, tur: str):
        self.eylem(f"ALARM: GNSS spoofing ({ADLAR.get(tur, tur)}) tespit edildi")
        # OxiDeck'te tek ve sabit metinli bir uyarı: her alarm aynı kayda düşer,
        # ayrıntılar (tür, karantina, komut) bilgi seviyesinde gider.
        # Kritik uyarı yer istasyonunda alarm yorgunluğu yaratmasın: 60 s içinde
        # tekrar eden alarm "uyarı" seviyesinde (4) gider, kayıtta yine görünür.
        simdi = time.time()
        self._statustext(2 if simdi - self.son_kritik > 60 else 4, ALARM_METNI)
        self.son_kritik = simdi
        self._statustext(5, f"OxiGuard: saldiri turu {tur}")
        if self.politika == "uyar":
            return
        # GNSS karantinası: saldırı başlamadan önceki (EMA düşükken) son konuma dön
        temiz = [k for e, k in self.konumlar if e < 0.2]
        self.guvenilir = temiz[-50] if len(temiz) > 50 else (temiz[0] if temiz else np.zeros(3))
        self.karantina = True
        self.eylem("GNSS karantinaya alındı: sahte konum otopilota/yer istasyonuna geçirilmiyor")
        self._statustext(5, "OxiGuard: GNSS karantinada, son guvenilir konum kullaniliyor")
        if self.ucus is not None and self.politika in ("althold", "inis"):
            # Sim uçuşu modu: komut uçan sim araca uygulanır (masadaki R5F silahsızdır)
            self.sim_mod = 3 if self.politika == "althold" else 7
            ad = mav.MOD_ADLARI[self.sim_mod]
            self.eylem(f"sim araca komut: DO_SET_MODE → {ad}")
            self.eylem(f"sim araç yanıtı: {ad} → KABUL (mod değişti)")
        elif self.politika == "althold":
            self.r5f.komut_gonder(mav.DO_SET_MODE, 1.0, 3.0)
            self.bekleyen_ack = (time.time(), mav.DO_SET_MODE, "AltHold (GNSS'siz irtifa tutma)")
            self.eylem("oxipilot'a komut: DO_SET_MODE → AltHold")
        elif self.politika == "inis":
            self.r5f.komut_gonder(mav.NAV_LAND)
            self.bekleyen_ack = (time.time(), mav.NAV_LAND, "İniş (NAV_LAND)")
            self.eylem("oxipilot'a komut: NAV_LAND → iniş")

    def alarm_kapandi(self):
        self.eylem("GNSS yeniden tutarlı: alarm kalktı")
        self._statustext(6, "OxiGuard: GNSS guvenilir, alarm kalkti")
        if self.karantina:
            self.karantina = False
            self.eylem("GNSS karantinası kaldırıldı")
        if self.sim_mod is not None:
            self.sim_mod = None
            self.eylem("sim araç göreve (Mission) döndü")

    def _ack_kontrol(self):
        if not self.bekleyen_ack:
            return
        t0, komut, ad = self.bekleyen_ack
        for t, k, sonuc in list(self.r5f.acklar):
            if k == komut and t >= t0:
                durum = mav.ACK_ADLARI.get(sonuc, str(sonuc))
                ek = "" if sonuc == 0 else (" (araç silahsız: masa testi)" if not self.r5f.silahli else "")
                self.eylem(f"oxipilot yanıtı: {ad} → {durum}{ek}")
                self.bekleyen_ack = None
                return
        if time.time() - t0 > 3:
            self.eylem(f"oxipilot yanıtı: {ad} → yanıt yok")
            self.bekleyen_ack = None

    # --- panelden gelen komutlar ---
    def komut(self, ad: str, govde: dict):
        if ad == "politika":
            if govde.get("politika") in POLITIKALAR:
                self.politika = govde["politika"]
                self.eylem(f"Yanıt politikası: {POLITIKALAR[self.politika]}")
            return
        if ad == "dur":
            self.spoofer.durdur()
        elif ad in ("suruklenme", "sicrama"):
            self.spoofer.baslat(ad, ivme=float(govde.get("ivme", 0.5)), ofset=float(govde.get("ofset", 60)),
                                aci_derece=govde.get("aci"), dikey=float(govde.get("dikey", 0.0)))
        self._statustext(6, f"OxiGuard: test saldirisi {ad}" if ad != "dur" else "OxiGuard: test saldirisi durdu")

    def _statustext(self, onem, metin):
        self.r5f.gonder(self.kod.statustext(onem, metin))

    def calis(self):
        t0 = time.perf_counter()
        adim = 0
        son_bilgi = 0.0
        while True:
            hedef = t0 + adim * 0.1
            bekle = hedef - time.perf_counter()
            if bekle > 0:
                time.sleep(bekle)
            adim += 1
            t = adim * 0.1
            if self.ucus is not None:   # oxipilot SITL uçuş kaydı, döngüde oynatılır
                u = self.ucus[(adim - 1) % len(self.ucus)]
                f, jiro, q = u[10:13], u[13:16], u[16:20]
                irtifa = u[20]
                pos, vel = u[1:4].copy(), u[4:7].copy()
                hacc, sacc, uydu = u[7], u[8], u[9]
            else:
                imu = self.r5f.imu_satiri()
                if imu is None:
                    continue
                f, jiro, q, irtifa = imu
                pos, vel, hacc, sacc, uydu = self.alici.adim()
            pos, vel, uydu = self.spoofer.uygula(pos, vel, uydu)
            satir = np.concatenate([[t], pos, vel, [hacc, sacc, uydu], f, jiro, q, [irtifa]]).astype(np.float32)
            assert len(satir) == len(SUTUNLAR)
            if self.a.kayit:
                self.kayit.append(satir)
                if len(self.kayit) % 100 == 0:
                    print(f"kayıt: {len(self.kayit)} satır ({len(self.kayit) / 10:.0f} s)", flush=True)
                if len(self.kayit) >= self.a.sure * 10:
                    np.save(self.a.kayit, np.stack(self.kayit))
                    print(f"kaydedildi: {self.a.kayit}", flush=True)
                    return
                continue
            self.tampon.append(satir)
            if self.karantina:
                cikis_pos, cikis_vel = self.guvenilir, np.zeros(3)
            else:
                cikis_pos, cikis_vel = pos, vel
            if self.ucus is not None:
                if self.sim_mod == 7:   # Land: sim araç son güvenilir konumda 3 m/s ile iner
                    self.inis_z = min(0.0, (cikis_pos[2] if self.inis_z is None else self.inis_z) + 0.3)
                    cikis_pos = np.array([cikis_pos[0], cikis_pos[1], self.inis_z])
                    cikis_vel = np.array([0.0, 0.0, 3.0 if self.inis_z < 0 else 0.0])
                else:
                    self.inis_z = None
                self._sim_arac(adim, q, jiro, cikis_pos, cikis_vel)
            self._mavlink_gnss(cikis_pos, cikis_vel, hacc, uydu)
            self.konumlar.append((self.karar.ema, pos.copy()))
            self._ack_kontrol()
            olay = {"t": round(t, 1), "n": round(float(pos[0]), 2), "e": round(float(pos[1]), 2),
                    "on": round(float(cikis_pos[0]), 2), "oe": round(float(cikis_pos[1]), 2),
                    "karantina": self.karantina, "saldiri": self.spoofer.tur, "roll": round(math.degrees(math.atan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))), 1)}
            if len(self.tampon) == PENCERE:
                x = model_girdisi([np.stack(self.tampon)])
                b = time.perf_counter()
                logit = self.ot.run(None, {self.giris: x})[0][0]
                self.gecikmeler.append((time.perf_counter() - b) * 1000)
                e = np.exp(logit - logit.max())
                olas = e / e.sum()
                k = self.karar.guncelle(olas)
                olay.update(olasilik=[round(float(v), 3) for v in olas], p=round(k["p_spoof"], 3),
                            ema=round(k["ema"], 3), alarm=k["alarm"], tur=k["tur"])
                if k["degisti"]:
                    if k["alarm"]:
                        self.alarm_acildi(k["tur"])
                    else:
                        self.alarm_kapandi()
                if adim % 10 == 0:
                    print(f"t={t:7.1f}s saldiri={self.spoofer.tur:<10} P(spoof)={k['p_spoof']:.2f} "
                          f"alarm={'EVET ' + k['tur'] if k['alarm'] else 'hayir':<16} "
                          f"cikarim={np.mean(self.gecikmeler):.2f} ms [{self.saglayici}]", flush=True)
            if time.time() - son_bilgi > 15:
                son_bilgi = time.time()
                g = f"{np.mean(self.gecikmeler):.1f} ms" if self.gecikmeler else "-"
                self._statustext(6, f"OxiGuard aktif: {self.kart} {self.saglayici[:4]} {g}")
            with self.kilit:
                self.gecmis.append(olay)
                self.son = olay

    def _sim_arac(self, adim, q, jiro, pos, vel):
        """Sim uçuşundaki aracı OxiDeck'e gösterir: tutum kayıttan, konum OxiGuard'ın çıkışından."""
        ms = adim * 100
        w, x, y, z = (float(v) for v in q)
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.r5f.gonder(self.arac.mesaj(30, ms, roll, pitch, yaw, *(float(v) for v in jiro)))
        # Aracın kendi konum kestirimi (otopilot kestiricisi gibi): GNSS hızıyla öngör, ölçümle hafifçe
        # düzelt. Ham GNSS'in ~0.7 m'lik ölçüm gürültüsü OxiDeck'te zikzak iz bırakmasın; 20 m'den büyük
        # sıçramada (karantina kalkınca) doğrudan ölçüme geçilir. Modele giden veri değişmez.
        pos = np.asarray(pos, dtype=float)
        if self.kestirim is None or np.linalg.norm(pos - self.kestirim) > 20.0:
            self.kestirim = pos.copy()
        else:
            ongoru = self.kestirim + np.asarray(vel, dtype=float) * 0.1
            self.kestirim = ongoru + 0.12 * (pos - ongoru)
        self.r5f.gonder(self.arac.mesaj(32, ms, *(float(v) for v in self.kestirim), *(float(v) for v in vel)))
        if adim % 10 == 0:
            havada = -pos[2] > 0.5
            ap = self.r5f.autopilot if self.r5f.autopilot is not None else 0
            mod = (self.sim_mod or 5) if havada else 0
            self.r5f.gonder(self.arac.mesaj(0, mod, 2, ap, 129 if havada else 1, 4, 3))

    def _mavlink_gnss(self, pos, vel, hacc, uydu):
        lat, lon = ned_to_latlon(float(pos[0]), float(pos[1]))
        ms = self.r5f.zaman_ms
        alt_mm = int((EV_ALT_M - pos[2]) * 1000)
        hiz = math.hypot(vel[0], vel[1])
        if self.ucus is not None:
            ms = self.r5f_sim_ms = getattr(self, "r5f_sim_ms", 0) + 100
        self.r5f.gonder(self.kod.mesaj(33, ms, int(lat * 1e7), int(lon * 1e7), alt_mm, int(-pos[2] * 1000),
                                       int(vel[0] * 100), int(vel[1] * 100), int(vel[2] * 100), 65535))
        self.r5f.gonder(self.kod.mesaj(24, ms * 1000, int(lat * 1e7), int(lon * 1e7), alt_mm, int(hacc * 100),
                                       150, int(hiz * 100), 65535, 3, int(uydu)))

    def _mod_adi(self) -> str:
        if self.ucus is None:
            return self.r5f.mod
        return "sim araç: " + mav.MOD_ADLARI[self.sim_mod or 5]

    def durum(self, n: int) -> dict:
        with self.kilit:
            g = [o for o in self.gecmis if o["t"] > n]
            son_t = self.gecmis[-1]["t"] if self.gecmis else 0.0
        return {"kart": self.kart, "saglayici": self.saglayici,
                "gecikme_ms": round(float(np.mean(self.gecikmeler)), 2) if self.gecikmeler else None,
                "r5f": {str(k): v for k, v in self.r5f.sayac.items()}, "olaylar": g, "son_t": son_t,
                "mod": self._mod_adi(), "silahli": True if self.ucus is not None else self.r5f.silahli, "politika": self.politika,
                "karantina": self.karantina, "eylemler": list(self.eylemler),
                "oxideck": bool(self.a.oxideck),
                "kaynak": ("oxipilot SITL uçuşu " + self.a.ucus.name) if self.a.ucus else "ICM-20948 → R5F oxipilot"}


def http_baslat(servis: Servis, port: int):
    panel = (KOK / "panel.html").read_bytes()

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _yaz(self, govde: bytes, tur="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", tur)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(govde)

        def do_GET(self):
            if self.path.startswith("/durum"):
                n = float(self.path.split("n=")[1]) if "n=" in self.path else 0.0
                self._yaz(json.dumps(servis.durum(n)).encode())
            else:
                self._yaz(panel, "text/html; charset=utf-8")

        def do_POST(self):
            uz = int(self.headers.get("Content-Length") or 0)
            govde = json.loads(self.rfile.read(uz) or b"{}") if uz else {}
            servis.komut(self.path.strip("/"), govde)
            self._yaz(b"{}")

    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", port), Isleyici).serve_forever, daemon=True).start()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=KOK.parent / "model" / "oxiguard.onnx")
    p.add_argument("--oxideck", help="OxiDeck'in adresi, ör. 192.168.137.1:14550")
    p.add_argument("--http", type=int, default=8090)
    p.add_argument("--politika", choices=list(POLITIKALAR), default="karantina",
                   help="saldırı altında yanıt (panelden de değiştirilebilir)")
    p.add_argument("--ucus", type=Path, help="oxipilot SITL uçuş kaydı (.npy): kart masadaki IMU yerine bu "
                   "uçuşu 10 Hz'de oynatır, OxiDeck'te uçan araç görünür; çıkarım yine kartta")
    p.add_argument("--kayit", type=Path, help="çıkarım yapmadan gerçek sensör akışını .npy'ye kaydet")
    p.add_argument("--sure", type=float, default=600, help="kayıt süresi, s")
    a = p.parse_args()
    if a.oxideck:
        h, pt = a.oxideck.rsplit(":", 1)
        a.oxideck = (h, int(pt))
    s = Servis(a)
    if not a.kayit:
        http_baslat(s, a.http)
        print(f"OxiGuard kart servisi: panel http://<kart>:{a.http}  sağlayıcı {s.saglayici}  "
              f"OxiDeck {a.oxideck or 'yok'}", flush=True)
    s.calis()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
