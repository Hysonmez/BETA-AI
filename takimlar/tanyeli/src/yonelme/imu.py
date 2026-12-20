#!/usr/bin/env python3
"""Gemstone uzerindeki ICM-20948: ivme (g) ve jiroskop (derece/sn). Ek kutuphane gerekmez."""
import ctypes, fcntl, math, os, struct, time


class Imu:
    def __init__(self, yol="/dev/spidev0.3"):
        self.fd = os.open(yol, os.O_RDWR)
        fcntl.ioctl(self.fd, 0x40016B01, struct.pack("B", 3))          # SPI mode 3
        self.yaz(0x7F, 0x00)
        kimlik = self.oku_ham(0x00, 1)[0]
        if kimlik != 0xEA: raise RuntimeError(f"ICM-20948 bulunamadi (kimlik 0x{kimlik:02X})")
        self.yaz(0x06, 0x01); time.sleep(0.05); self.yaz(0x03, 0x10); self.yaz(0x07, 0x00)
        self.yaz(0x7F, 0x20); self.yaz(0x01, 0x1B); self.yaz(0x14, 0x1B)  # 500 dps, 4 g, alcak geciren
        self.yaz(0x7F, 0x00); time.sleep(0.1)
        self.kayma = (0, 0, 0)

    def aktar(self, veri):
        tx = ctypes.create_string_buffer(bytes(veri), len(veri)); rx = ctypes.create_string_buffer(len(veri))
        fcntl.ioctl(self.fd, 0x40206B00, struct.pack("=QQIIHBBBBBB", ctypes.addressof(tx), ctypes.addressof(rx),
                                                     len(veri), 1000000, 0, 8, 0, 0, 0, 0, 0))
        return rx.raw

    def yaz(self, r, d): self.aktar([r, d])
    def oku_ham(self, r, n): return self.aktar([r | 0x80] + [0] * n)[1:]

    def oku(self):
        v = struct.unpack(">6h", self.oku_ham(0x2D, 12))
        return [a / 8192 for a in v[:3]], [g / 65.5 - k for g, k in zip(v[3:], self.kayma)]

    def kalibre(self, n=200):
        """Kart HAREKETSIZ dururken jiroskop sifirini bulur."""
        o = []
        for _ in range(n): o.append(self.oku()[1]); time.sleep(0.005)
        self.kayma = tuple(sum(k) / n for k in zip(*o))
        return [max(k) - min(k) for k in zip(*o)]


if __name__ == "__main__":
    i = Imu(); oynama = i.kalibre(); print("sifir kaymasi", [round(k, 2) for k in i.kayma], "oynama", [round(k, 2) for k in oynama])
    t = time.time()
    for _ in range(500): i.oku()
    print(f"okuma {500 / (time.time() - t):.0f} Hz")
    for _ in range(5):
        a, g = i.oku(); print("ivme g", [round(v, 3) for v in a], "toplam", round(math.hypot(*a), 3), "| donus der/sn", [round(v, 2) for v in g]); time.sleep(0.2)
