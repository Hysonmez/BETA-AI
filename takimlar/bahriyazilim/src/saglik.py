"""Check actual live camera frames, not replay or the generated example."""
import zlib
import time
import numpy as np


class Camera:
    def __init__(self):
        self.is_frozen=False
        self.key=None
        self.since=None
        self.watch=Watch()

    def check(self,rgb,now=None):
        now=time.monotonic() if now is None else now
        frozen=self.frozen(rgb,now)
        self.is_frozen=frozen
        brightness=float(rgb[::4,::4].mean())
        if brightness<14:return 'Kamera çok karanlık'
        if brightness>249:return 'Görüntü aşırı aydınlık'
        if frozen:return 'Görüntü değişmiyor · Kamerayı kontrol et'
        return self.watch.check(rgb,now)

    def frozen(self,rgb,now):
        key=zlib.crc32(rgb.tobytes())
        if key!=self.key:
            self.key=key
            self.since=now
        return now-self.since>=2-1e-8


class Watch:
    """Look for sustained changes in a fixed upper landmark region."""
    def __init__(self):
        self.template=None
        self.fault=''
        self.since=None

    def check(self, rgb, t):
        from girdi import grid
        a=grid(rgb).astype(np.float32).mean(axis=2)[:48]
        sharp=float(np.abs(np.diff(a,axis=1)).mean())
        if self.template is None:
            self.template=a
            self.edge=sharp
            return ''
        ref=self.template
        fault=''
        if self.edge>4 and sharp < .24*self.edge:
            fault='Üst bölgede ayrıntı kaybı · Lens veya odak kontrolü'
        elif self.edge>4 and np.abs(ref-a).mean()>8:
            # Require a clear improvement after translating the landmark.
            cut=a[9:-9,12:-12:2]
            score=lambda dy,dx:float(np.mean(np.abs(cut-ref[9+dy:39+dy,12+dx:148+dx:2])))
            base=score(0,0)
            if min(score(dy,dx) for dy in (-8,0,8) for dx in (-12,-8,0,8,12)) < .36*base:
                fault='Kamera konumu değişti · Ölçüm alanını yeniden seç'
        if fault!=self.fault:
            self.fault,self.since=fault,t
        return fault if fault and t-self.since>=.8-1e-8 else ''
