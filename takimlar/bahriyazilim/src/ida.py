"""V7 · Görüntü ve ortam için ayrı zaman çizgileri. Aktüatör çıkışı yok."""
import math
import threading
import time
from collections import deque
from functools import lru_cache

import numpy as np

from aqua import ROOT
from dogrulama import BoundaryTracker
from iklim7.iklim import sensor, kontrol, csv_oku
from iklim7.izle import Takip, modeller
from iklim7.motor import Cnn
from pompa import Pump

CASES = ('seyir', 'sizinti', 'baskin', 'sicak', 'nem', 'dalga', 'kamera', 'birlikte')
Y, X = np.mgrid[:192, :160]
BG = np.repeat((210 + X//20 + Y//30)[:, :, None], 3, axis=2)


def pixels(case, t):
    """Generate only the camera input. No level or scenario label goes to the network."""
    if case == 'kamera' and 6 <= t < 19:
        return None
    speed = {'sizinti': .19, 'baskin': .81, 'birlikte': .53}.get(case, 0)
    cm = min(14., 3.2 + speed*max(0., t-3))
    slope = 2.4*math.sin(3*t) if case == 'dalga' else 0
    line = 192 - 12*cm + slope*(X-79.5)/16 + np.sin(t+X*.07)
    image = BG.copy()
    image[Y >= line] -= [90, 43, 19]
    image[abs(Y-line) < 1] -= 19
    image[:, 120:131] += 11
    return image.astype(np.uint8)


def climate_input(case, sec):
    dt = max(0, sec-4)
    rise = min(10., .37*dt) if case in ('sicak', 'birlikte') else 0
    damp = min(39., 1.48*dt) if case in ('nem', 'birlikte') else 0
    return 36.2 + .012*math.sin(sec/4) + rise, 49 + .02*math.cos(sec/3) + damp


class Climate:
    def __init__(self, net=None):
        self.tracker = Takip(modeller(), net)
        self.fan = False
        self.history = deque(maxlen=31)
        self.base = [0., 0.]

    def add(self, sample, source):
        temp, rh = kontrol(*sample)
        r = self.tracker.ekle((temp, rh))
        pred = r['tahmin']
        self.history.append((temp, rh))
        if temp >= 42:
            self.fan = True
        elif temp <= 40:
            self.fan = False
        n, et, eh = self.tracker.hatalar[30]
        if n:
            for j in range(2):
                self.base[j] += abs(sample[j]-self.history[0][j])
        return dict(source=source, index=r['s'], temp=round(temp, 4), rh=round(rh, 4),
                    pred=[round(float(x), 4) for x in pred] if pred else None,
                    n=n, baseline=[round(b/n, 5) for b in self.base] if n else None,
                    mae=[round(et/n, 5), round(eh/n, 5)] if n else None,
                    fan=self.fan, note=r['durum'], mismatch=bool(r['uyumsuz']),
                    rising=bool(r['artis'] or r['kalan'] or r['durum']=='Isınma eğilimi'),
                    damp=bool(rh >= 80 or len(self.history)==31 and rh-self.history[0][1] >= 10))


class Live:
    """One system clock, independent of browsers. Invalidate after gaps."""
    def __init__(self, read=None):
        self.read = read or sensor()
        self.net = Cnn()
        self.stop = threading.Event()
        self.last = (0, None)
        self.model = None

    def step(self, stamp):
        prev, _ = self.last
        if self.model is None or not .5 <= stamp-prev <= 1.5:
            self.model = Climate(self.net)
        try:
            result = self.model.add(self.read(), 'hdc')
        except (ValueError, OSError, RuntimeError):
            self.model = None
            result = None
        self.last = (stamp, result)

    def run(self):
        target = time.monotonic()
        while not self.stop.wait(max(0, target-time.monotonic())):
            now = time.monotonic()
            self.step(now)
            target = target+1 if now-target < .5 else now+1

    def get(self, now):
        stamp, v = self.last
        return v if 0 <= now-stamp <= 1.6 else None


def assess(water, climate):
    """Advisory combination. No inference that one channel caused the other."""
    causes, missing = [], []
    critical = False
    if not water or water.get('cm') is None:
        missing.append('Su okunamıyor')
    elif water['state'] == 'limit':
        causes.append('Su eşiği')
        critical = True
    elif water['state'] in ('rising','near'):
        causes.append('Su yükseliyor')
    if climate is None:
        missing.append('Sensör verisi yok')
    else:
        if climate['temp'] >= 42:
            causes.append('Sıcaklık eşiği')
            critical = True
        elif climate['rising']:
            causes.append('Isınma eğilimi')
        if climate['damp']:
            causes.append('Nem artışı' if climate['rh'] < 80 else 'Yüksek nem')
    title = ('Çoklu risk' if len(causes) > 1 else causes[0] if causes else
             'Eksik veri' if missing else 'Olağan seyir')
    return dict(title=title, severity=2 if critical else int(bool(causes or missing)),
                details=causes+missing)


@lru_cache(maxsize=1)
def archive():
    return csv_oku(ROOT/'docs/v7/oda.csv')


class Scenario:
    def __init__(self, case, source, cnn=None):
        if case not in CASES or source not in ('sim', 'hdc', 'archive'):
            raise ValueError('Kaynak seçimi')
        self.case, self.source = case, source
        self.step = -1
        self.air = Climate(cnn) if source != 'hdc' else None
        self.watcher = BoundaryTracker(12)
        self.pump = Pump()
        self.value = None

    def tick(self, model, live=None):
        self.step += 1
        t, sec = self.step/5, self.step//5
        image = pixels(self.case, t)
        obs = (None, 0., 'Görüntü yok') if image is None else model.measure(image, 16)
        water = self.watcher.update(t, *obs)
        if image is None:
            water.update(cm=None, state='unseen', eta=None)
        pump = self.pump.update(water, 12)
        if self.source == 'hdc':
            self.value = live.get(time.monotonic()) if live else None
        elif self.step % 5 == 0:
            sample = archive()[sec] if self.source == 'archive' else climate_input(self.case, sec)
            self.value = self.air.add(sample, self.source)
        return dict(t=t, water={k:water.get(k) for k in ('cm','eta','state','note')},
                    pump=pump, air=self.value, engine=model.mode, input=image is not None,
                    risk=assess(water, self.value))
