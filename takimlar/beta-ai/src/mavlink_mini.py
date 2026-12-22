"""Bağımlılıksız, küçük bir MAVLink 2 kodlayıcı/çözücü (yalnızca OxiGuard'ın kullandığı mesajlar).

Kartta pymavlink yok ve internet yok; bu yüzden ihtiyaç duyulan birkaç mesaj elle tanımlandı.
Alan sırası MAVLink "wire order"dır (büyük alanlar önce); CRC_EXTRA değerleri common.xml'den.
"""

from __future__ import annotations

import struct

# msgid: (CRC_EXTRA, struct biçimi, alan adları)
MESAJLAR = {
    0: (50, "<IBBBBB", ("custom_mode", "type", "autopilot", "base_mode", "system_status", "mavlink_version")),
    1: (124, None, ()),
    24: (24, "<QiiiHHHHBB", ("time_usec", "lat", "lon", "alt", "eph", "epv", "vel", "cog", "fix_type", "satellites_visible")),
    30: (39, "<I6f", ("time_boot_ms", "roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed")),
    32: (185, "<I6f", ("time_boot_ms", "x", "y", "z", "vx", "vy", "vz")),
    33: (104, "<IiiiihhhH", ("time_boot_ms", "lat", "lon", "alt", "relative_alt", "vx", "vy", "vz", "hdg")),
    36: (222, None, ()),
    65: (118, None, ()),
    76: (152, "<7fHBBB", ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "command", "target_system", "target_component", "confirmation")),
    77: (143, "<HB", ("command", "result")),
    253: (83, "<B50s", ("severity", "text")),
}

SISTEM_ID = 1        # aracın sistem kimliği (oxipilot)
OXIGUARD_BILESEN = 191  # MAV_COMP_ID_ONBOARD_COMPUTER
GCS_SISTEM = 255


MOD_ADLARI = ["Disarmed", "Manual", "Stabilize", "AltHold", "PosHold", "Mission", "RTL", "Land",
              "SafetyOverride", "Hold", "Takeoff"]   # oxipilot FlightMode::code sırası
ACK_ADLARI = {0: "KABUL", 1: "GEÇİCİ RED", 2: "RED", 3: "DESTEKLENMİYOR", 4: "BAŞARISIZ", 5: "SÜRÜYOR"}
DO_SET_MODE, NAV_LAND = 176, 21


def x25(veri: bytes, crc: int = 0xFFFF) -> int:
    for b in veri:
        t = b ^ (crc & 0xFF)
        t = (t ^ (t << 4)) & 0xFF
        crc = ((crc >> 8) ^ (t << 8) ^ (t << 3) ^ (t >> 4)) & 0xFFFF
    return crc


class Kodlayici:
    """Tek bir (sistem, bileşen) adına MAVLink 2 çerçevesi üretir."""

    def __init__(self, sistem: int, bilesen: int):
        self.sistem, self.bilesen, self.sira = sistem, bilesen, 0

    def cerceve(self, msgid: int, yuk: bytes) -> bytes:
        while len(yuk) > 1 and yuk[-1] == 0:  # MAVLink 2 sondaki sıfırları kırpar
            yuk = yuk[:-1]
        bas = bytes([len(yuk), 0, 0, self.sira & 0xFF, self.sistem, self.bilesen]) + struct.pack("<I", msgid)[:3]
        self.sira += 1
        crc = x25(bas + yuk)
        crc = x25(bytes([MESAJLAR[msgid][0]]), crc)
        return b"\xfd" + bas + yuk + struct.pack("<H", crc)

    def mesaj(self, msgid: int, *alanlar) -> bytes:
        return self.cerceve(msgid, struct.pack(MESAJLAR[msgid][1], *alanlar))

    def heartbeat_gcs(self) -> bytes:
        return self.mesaj(0, 0, 6, 8, 0, 0, 3)

    def statustext(self, onem: int, metin: str) -> bytes:
        return self.mesaj(253, onem, metin.encode("ascii", "replace")[:50])


def cerceveler(veri: bytes):
    """Bir UDP datagramındaki MAVLink 2 çerçevelerini (msgid, yük, ham çerçeve) olarak verir."""
    i = 0
    while i + 12 <= len(veri):
        if veri[i] != 0xFD:
            i += 1
            continue
        uz = veri[i + 1]
        imzali = veri[i + 2] & 1
        son = i + 12 + uz + (13 if imzali else 0)
        if son > len(veri):
            break
        msgid = int.from_bytes(veri[i + 7:i + 10], "little")
        yield msgid, veri[i + 10:i + 10 + uz], veri[i:son]
        i = son


def coz(msgid: int, yuk: bytes) -> dict | None:
    t = MESAJLAR.get(msgid)
    if not t or not t[1]:
        return None
    boy = struct.calcsize(t[1])
    return dict(zip(t[2], struct.unpack(t[1], (yuk + bytes(boy))[:boy])))
