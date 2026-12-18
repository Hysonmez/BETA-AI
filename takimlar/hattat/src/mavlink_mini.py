"""Bağımlılıksız, küçük bir MAVLink v2 gönderici (yalnız karar katmanının kullandığı mesajlar).

pymavlink jüri kurulumunu riske atmasın diye kullanılmadı. Mesaj tanımları MAVLink
common.xml'den; CRC_EXTRA değerleri resmî tanımlardaki değerlerdir.
"""
import socket
import struct
import threading
import time

# msgid: (CRC_EXTRA, yük biçimi)
HEARTBEAT = 0
STATUSTEXT = 253
COMMAND_LONG = 76
SET_MODE = 11
CRC_EXTRA = {HEARTBEAT: 50, STATUSTEXT: 83, COMMAND_LONG: 152, SET_MODE: 89}

MAV_CMD_DO_SET_MODE = 176
MAV_CMD_CONDITION_YAW = 115
MAV_CMD_COMPONENT_ARM_DISARM = 400
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1

# ArduPlane özel modları (QuadPlane dahil)
PLANE_MODLARI = {"AUTO": 10, "GUIDED": 15, "QLOITER": 19, "QHOVER": 18, "RTL": 11}
# ArduCopter özel modları
COPTER_MODLARI = {"AUTO": 3, "GUIDED": 4, "LOITER": 5, "BRAKE": 17, "RTL": 6}


def _crc_x25(veri: bytes, crc: int = 0xFFFF) -> int:
    for b in veri:
        tmp = b ^ (crc & 0xFF)
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


class MavlinkGonderici:
    """MAVLink v2, TCP ya da UDP. Varsayılan: aynı karttaki ArduPilot/SITL'in SERIAL1 TCP kapısı.

    baglanti: "tcp:127.0.0.1:5762" (SITL SERIAL1 sunucusu) ya da "udp:ip:port" (karşı taraf dinliyorsa).
    bosalt: TCP'de gelen telemetriyi arka planda okuyup atar (okunmazsa soket arabelleği dolar).
    """

    def __init__(self, baglanti="tcp:127.0.0.1:5762", sistem_id=1, bilesen_id=191, hedef_sistem=1, hedef_bilesen=1,
                 bosalt=True):
        tur, ip, port = baglanti.split(":")
        self.hedef = (ip, int(port))
        self.sistem_id = sistem_id
        self.bilesen_id = bilesen_id  # 191 = MAV_COMP_ID_ONBOARD_COMPUTER
        self.hedef_sistem = hedef_sistem
        self.hedef_bilesen = hedef_bilesen
        self.sira = 0
        if tur == "tcp":
            self.soket = socket.create_connection(self.hedef, timeout=5)
            self._yaz = self.soket.sendall
            if bosalt:
                self.soket.settimeout(None)
                threading.Thread(target=self._bosalt, daemon=True).start()
        elif tur == "udp":
            self.soket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._yaz = lambda veri: self.soket.sendto(veri, self.hedef)
        else:
            raise ValueError(f"bilinmeyen bağlantı türü: {baglanti} (tcp:ip:port ya da udp:ip:port)")

    def _bosalt(self):
        try:
            while self.soket.recv(4096):
                pass
        except OSError:
            pass

    def _gonder(self, msgid: int, yuk: bytes):
        yuk = yuk.rstrip(b"\x00") or b"\x00"  # MAVLink v2 sondaki sıfırları kırpar
        baslik = struct.pack("<BBBBBBBHB", 0xFD, len(yuk), 0, 0, self.sira & 0xFF,
                             self.sistem_id, self.bilesen_id, msgid & 0xFFFF, msgid >> 16)
        crc = _crc_x25(baslik[1:] + yuk)
        crc = _crc_x25(bytes([CRC_EXTRA[msgid]]), crc)
        self._yaz(baslik + yuk + struct.pack("<H", crc))
        self.sira += 1

    def heartbeat(self):
        # type=18 (MAV_TYPE_ONBOARD_CONTROLLER), autopilot=8 (INVALID), base_mode, custom_mode, status=4 (ACTIVE)
        self._gonder(HEARTBEAT, struct.pack("<IBBBBB", 0, 18, 8, 0, 4, 3))

    def durum_metni(self, metin: str, onem: int = 6):
        veri = metin.encode("utf-8")[:50].ljust(50, b"\x00")
        self._gonder(STATUSTEXT, struct.pack("<B50sHB", onem, veri, 0, 0))

    def komut(self, komut: int, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=0.0, p6=0.0, p7=0.0):
        self._gonder(COMMAND_LONG, struct.pack("<7fHBBB", p1, p2, p3, p4, p5, p6, p7, komut,
                                               self.hedef_sistem, self.hedef_bilesen, 0))

    def silahlandir(self, zorla=False):
        """ARM. zorla=True yalnız benzetimde (21196: ön kontrolleri atla)."""
        self.komut(MAV_CMD_COMPONENT_ARM_DISARM, 1.0, 21196.0 if zorla else 0.0)

    def mod_degistir(self, ozel_mod: int):
        self.komut(MAV_CMD_DO_SET_MODE, MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, float(ozel_mod))

    def burnu_cevir(self, aci_derece: float, goreli=True, hiz_dps=20.0):
        """CONDITION_YAW: göreli dönüş (+ saat yönü)."""
        yon = 1.0 if aci_derece >= 0 else -1.0
        self.komut(MAV_CMD_CONDITION_YAW, abs(aci_derece), hiz_dps, yon, 1.0 if goreli else 0.0)


if __name__ == "__main__":
    g = MavlinkGonderici()
    g.heartbeat()
    g.durum_metni("hattat: test")
    print("gönderildi", time.strftime("%H:%M:%S"))
