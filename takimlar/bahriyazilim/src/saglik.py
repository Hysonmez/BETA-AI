"""Check actual live camera frames, not replay or the generated example."""
import zlib
import time
import numpy as np


class Camera:
    def __init__(self):
        self.key=None
        self.since=None

    def check(self,rgb,now=None):
        now=time.monotonic() if now is None else now
        key=zlib.crc32(rgb.tobytes())
        if key!=self.key:
            self.key=key
            self.since=now
        brightness=float(rgb[::4,::4].mean())
        if brightness<14:return 'Kamera çok karanlık'
        if brightness>249:return 'Görüntü aşırı aydınlık'
        if now-self.since>=3:return 'Görüntü değişmiyor · Kamerayı kontrol et'
        return ''
