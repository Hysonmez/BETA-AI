"""Deneyap OLED (SSD1306, 128x64, I2C) — Pillow ile çizip smbus2 ile gönderir. Ekran yoksa sessizce atlanır."""
from __future__ import annotations

_TR = str.maketrans("çğıöşüÇĞİÖŞÜ°", "cgiosuCGIOSU ")


class Oled:
    def __init__(self, bus, adres: int):
        self.bus, self.adres, self.var = bus, adres, False
        if bus is None:
            return
        try:
            from PIL import Image, ImageDraw, ImageFont
            self._Image, self._Draw, self._font = Image, ImageDraw, ImageFont.load_default()
            for k in (0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00, 0xA1, 0xC8,
                      0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF):
                bus.write_byte_data(adres, 0x00, k)
            self.var = True
        except Exception:
            self.var = False

    def goster(self, satirlar: list[str]):
        if not self.var:
            return
        try:
            img = self._Image.new("1", (128, 64))
            d = self._Draw.Draw(img)
            for i, s in enumerate(satirlar[:6]):
                d.text((0, i * 10), s.translate(_TR)[:21], font=self._font, fill=1)
            for k in (0x21, 0, 127, 0x22, 0, 7):
                self.bus.write_byte_data(self.adres, 0x00, k)
            px = img.load()
            for sayfa in range(8):
                satir = []
                for x in range(128):
                    b = 0
                    for bit in range(8):
                        if px[x, sayfa * 8 + bit]:
                            b |= 1 << bit
                    satir.append(b)
                for i in range(0, 128, 16):
                    self.bus.write_i2c_block_data(self.adres, 0x40, satir[i:i + 16])
        except Exception:
            self.var = False
