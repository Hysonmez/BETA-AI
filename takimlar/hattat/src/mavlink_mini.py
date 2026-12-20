"""Bağımlılıksız, küçük bir MAVLink v2 istemcisi (yalnız karar katmanının kullandığı mesajlar).

pymavlink jüri kurulumunu riske atmasın diye kullanılmadı. Mesaj tanımları MAVLink
common/standard/minimal.xml'den; CRC_EXTRA değerleri resmî tanımlardan hesaplanmıştır.
"""
import math
import socket
import struct
import threading
import time
from dataclasses import dataclass

HEARTBEAT = 0
SET_MODE = 11
GLOBAL_POSITION_INT = 33
COMMAND_INT = 75
COMMAND_LONG = 76
HOME_POSITION = 242
STATUSTEXT = 253
CRC_EXTRA = {HEARTBEAT: 50, SET_MODE: 89, GLOBAL_POSITION_INT: 104, COMMAND_INT: 158, COMMAND_LONG: 152,
             HOME_POSITION: 104, STATUSTEXT: 83}
# Okunan mesajların tam yük boyu (MAVLink v2 sondaki sıfırları kırpar; çözmeden önce tamamlanır)
YUK_BOYU = {HEARTBEAT: 9, GLOBAL_POSITION_INT: 28, HOME_POSITION: 52}

MAV_CMD_CONDITION_YAW = 115
MAV_CMD_DO_SET_MODE = 176
MAV_CMD_DO_REPOSITION = 192
MAV_CMD_COMPONENT_ARM_DISARM = 400
MAV_CMD_SET_MESSAGE_INTERVAL = 511
MAV_CMD_REQUEST_MESSAGE = 512
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128
MAV_DO_REPOSITION_FLAGS_CHANGE_MODE = 1
MAV_FRAME_GLOBAL_RELATIVE_ALT = 3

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


def cerceveleri_ayikla(veri: bytes, istenen=YUK_BOYU):
    """Akıştaki doğrulanmış MAVLink v1/v2 çerçevelerinden istenenleri (msgid, sistem, bilesen, yuk) olarak ve
    tüketilen bayt sayısını döndürür. Yarım kalan son çerçeve tüketilmez; sonraki okumayla birleştirilir."""
    mesajlar = []
    i = 0
    while i + 8 <= len(veri):
        if veri[i] == 0xFD:  # v2: başlık 10, imza bayrağı varsa +13
            if i + 12 > len(veri):
                break
            uzunluk = veri[i + 1]
            sistem, bilesen = veri[i + 5], veri[i + 6]
            msgid = veri[i + 7] | veri[i + 8] << 8 | veri[i + 9] << 16
            bas, son = i + 10, i + 12 + uzunluk + (13 if veri[i + 2] & 1 else 0)
        elif veri[i] == 0xFE:  # v1: başlık 6
            uzunluk = veri[i + 1]
            sistem, bilesen, msgid = veri[i + 3], veri[i + 4], veri[i + 5]
            bas, son = i + 6, i + 8 + uzunluk
        else:
            i += 1
            continue
        if son > len(veri):
            break
        if msgid in istenen and msgid in CRC_EXTRA:
            crc = _crc_x25(veri[i + 1:bas + uzunluk])
            crc = _crc_x25(bytes([CRC_EXTRA[msgid]]), crc)
            if crc == struct.unpack_from("<H", veri, bas + uzunluk)[0]:
                mesajlar.append((msgid, sistem, bilesen, veri[bas:bas + uzunluk].ljust(istenen[msgid], b"\x00")))
                i = son
                continue
            i += 1  # bozuk ya da yanlış hizalanmış çerçeve: bir bayt kaydırıp yeniden ara
            continue
        i = son
    return mesajlar, i


@dataclass
class Telemetri:
    """Otopilottan okunan son durum (yalnız autopilot bileşeninden, sistem 1 / bileşen 1)."""
    enlem: float = 0.0
    boylam: float = 0.0
    irtifa_goreli: float = 0.0  # m, eve göre
    yon: float = 0.0            # derece, kuzeyden saat yönünde
    hiz: float = 0.0            # m/s, yatay
    konum_zamani: float = 0.0   # time.monotonic()
    ev_enlem: float = None
    ev_boylam: float = None
    silahli: bool = False
    mod: int = -1

    def taze(self, en_cok_sn=2.0):
        return self.konum_zamani > 0 and time.monotonic() - self.konum_zamani <= en_cok_sn


class MavlinkGonderici:
    """MAVLink v2, TCP ya da UDP. Varsayılan: aynı karttaki ArduPilot/SITL'in SERIAL1 TCP kapısı.

    baglanti: "tcp:127.0.0.1:5762" (SITL SERIAL1 sunucusu) ya da "udp:ip:port" (karşı taraf dinliyorsa).
    bosalt: TCP'de gelen akışı arka planda okur (okunmazsa soket arabelleği dolar); konum, ev konumu,
    mod ve ARM durumu `telemetri` alanında tutulur.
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
        self.telemetri = Telemetri()
        self._yaz_kilidi = threading.Lock()
        if tur == "tcp":
            self.soket = socket.create_connection(self.hedef, timeout=5)
            self._yaz = self.soket.sendall
            if bosalt:
                self.soket.settimeout(None)
                threading.Thread(target=self._oku, daemon=True).start()
        elif tur == "udp":
            self.soket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._yaz = lambda veri: self.soket.sendto(veri, self.hedef)
        else:
            raise ValueError(f"bilinmeyen bağlantı türü: {baglanti} (tcp:ip:port ya da udp:ip:port)")

    def _oku(self):
        tampon = b""
        try:
            while True:
                parca = self.soket.recv(4096)
                if not parca:
                    return
                tampon += parca
                mesajlar, tuketilen = cerceveleri_ayikla(tampon)
                tampon = tampon[tuketilen:][-8192:]
                for msgid, sistem, bilesen, yuk in mesajlar:
                    if sistem == self.hedef_sistem and bilesen == self.hedef_bilesen:
                        self._isle(msgid, yuk)
        except OSError:
            pass

    def _isle(self, msgid, yuk):
        t = self.telemetri
        if msgid == GLOBAL_POSITION_INT:
            _, lat, lon, _, goreli, vx, vy, _, hdg = struct.unpack_from("<IiiiihhhH", yuk)
            t.enlem, t.boylam, t.irtifa_goreli = lat * 1e-7, lon * 1e-7, goreli / 1000.0
            t.hiz = math.hypot(vx, vy) / 100.0
            if hdg != 65535:
                t.yon = hdg / 100.0
            t.konum_zamani = time.monotonic()
        elif msgid == HOME_POSITION:
            lat, lon = struct.unpack_from("<ii", yuk)
            t.ev_enlem, t.ev_boylam = lat * 1e-7, lon * 1e-7
        elif msgid == HEARTBEAT:
            ozel_mod, _, _, temel_mod = struct.unpack_from("<IBBB", yuk)
            t.mod, t.silahli = ozel_mod, bool(temel_mod & MAV_MODE_FLAG_SAFETY_ARMED)

    def _gonder(self, msgid: int, yuk: bytes):
        yuk = yuk.rstrip(b"\x00") or b"\x00"  # MAVLink v2 sondaki sıfırları kırpar
        with self._yaz_kilidi:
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
        """CONDITION_YAW: göreli dönüş (+ saat yönü) ya da goreli=False ile mutlak yön (kuzeyden derece)."""
        yon = 1.0 if aci_derece >= 0 or not goreli else -1.0
        self.komut(MAV_CMD_CONDITION_YAW, abs(aci_derece) if goreli else aci_derece % 360.0, hiz_dps, yon,
                   1.0 if goreli else 0.0)

    def komut_int(self, komut: int, cerceve: int, p1=0.0, p2=0.0, p3=0.0, p4=0.0, x=0, y=0, z=0.0):
        self._gonder(COMMAND_INT, struct.pack("<4fiifHBBBBB", p1, p2, p3, p4, int(x), int(y), z, komut,
                                              self.hedef_sistem, self.hedef_bilesen, cerceve, 0, 0))

    def yeniden_konumlan(self, enlem: float, boylam: float, irtifa_goreli: float):
        """DO_REPOSITION: aracı GUIDED'a alır ve verilen noktaya gönderir (QuadPlane'de Q_GUIDED_MODE=1 ile VTOL)."""
        self.komut_int(MAV_CMD_DO_REPOSITION, MAV_FRAME_GLOBAL_RELATIVE_ALT, -1.0,
                       float(MAV_DO_REPOSITION_FLAGS_CHANGE_MODE), 0.0, float("nan"),
                       round(enlem * 1e7), round(boylam * 1e7), irtifa_goreli)

    def mesaj_araligi(self, msgid: int, hz: float):
        self.komut(MAV_CMD_SET_MESSAGE_INTERVAL, float(msgid), 1e6 / hz)

    def mesaj_iste(self, msgid: int):
        self.komut(MAV_CMD_REQUEST_MESSAGE, float(msgid))

    def telemetri_baslat(self, hz=10.0):
        """Konum akışını ve ev konumunu ister (SITL'de SERIAL1'e akış varsayılan olarak gönderilmez)."""
        self.mesaj_araligi(GLOBAL_POSITION_INT, hz)
        self.mesaj_iste(HOME_POSITION)


if __name__ == "__main__":
    g = MavlinkGonderici()
    g.heartbeat()
    g.durum_metni("hattat: test")
    print("gönderildi", time.strftime("%H:%M:%S"))
