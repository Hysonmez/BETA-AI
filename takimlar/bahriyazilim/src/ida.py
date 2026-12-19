"""V7.5 · Görüntü ve ortam için ayrı zaman çizgileri. Aktüatör çıkışı yok."""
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
from iklim7.sicak75 import Temperature
from iklim7.uyarlama import Cusum, Secici, nem_egilimi
from saglik import Camera
from statistics import median
from pompa import Pump
from deney73 import Conditional, environment

CASES = ('seyir', 'sizinti', 'baskin', 'sicak', 'nem', 'dalga', 'kamera', 'donma', 'birlikte')
EXPERIMENTS = CASES + ('sensor', 'donma_baskin', 'donma_dur', 'doygun')
FLOW = {'sizinti': .19, 'baskin': .81, 'birlikte': .53, 'donma_baskin': .81, 'donma_dur': .81}
FROZEN = ('donma', 'donma_baskin', 'donma_dur')
Y, X = np.mgrid[:192, :160]
BG = np.repeat((210 + X//20 + Y//30)[:, :, None], 3, axis=2)


def pixels(case, t):
    """Generate only the camera input. No level or scenario label goes to the network."""
    if case == 'donma' and 10 <= t < 20:
        t = 10.
    if case == 'kamera' and 6 <= t < 19:
        return None
    speed = {'sizinti': .19, 'baskin': .81, 'birlikte': .53}.get(case, 0)
    cm = min(14., 3.2 + speed*max(0., t-3))
    return render_water(case,t,cm)


def render_water(case,t,cm):
    slope = 2.4*math.sin(3*t) if case == 'dalga' else 0
    line = 192 - 12*cm + slope*(X-79.5)/16 + np.sin(t+X*.07)
    image = BG.copy()
    image[Y >= line] -= [90, 43, 19]
    image[abs(Y-line) < 1] -= 19
    image[:, 120:131] += 11
    return image.astype(np.uint8)


def climate_input(case, sec):
    if case == 'sensor' and 20 <= sec < 35:
        return None
    if case == 'doygun':
        return 25., min(97., 64.+sec*1.4)
    dt = max(0, sec-4)
    rise = min(10., .37*dt) if case in ('sicak', 'birlikte') else 0
    damp = min(39., 1.48*dt) if case in ('nem', 'birlikte') else 0
    return 36.2 + .012*math.sin(sec/4) + rise, 49 + .02*math.cos(sec/3) + damp


class Climate:
    def __init__(self, net=None, fan=False):
        self.tracker = Takip(modeller(), net)
        self.select = Secici(('v7', 'v7_cevrimsiz', 'medyan5'), 'v7_cevrimsiz')
        self.cusum = Cusum()
        self.raw = None
        self.last_warning = -100
        self.proven = False
        self.fan = bool(fan)
        self.history = deque(maxlen=31)
        self.base = [0., 0.]
        self.adapt = [0, 0., 0.]
        self.pending = deque()
        self.rh_pending = deque()
        self.rh_error = 0.

    def add(self, sample, source):
        temp, rh = kontrol(*sample)
        r = self.tracker.ekle((temp, rh))
        pred = r['tahmin']
        self.history.append((temp, rh))
        recent = list(self.history)[-5:]
        cands = None if not pred else {
            'v7': pred[2:4], 'v7_cevrimsiz': self.tracker.dongu.cevrimsiz30,
            'medyan5': tuple(median(v[j] for v in recent) for j in range(2))}
        adaptive = self.select.ekle((temp, rh), cands)
        if len(self.pending) == 30:
            old = self.pending.popleft()
            if old is not None:
                self.adapt[0] += 1
                for j in range(2):
                    self.adapt[j+1] += abs((temp, rh)[j]-old[j])
        self.pending.append(adaptive)
        humidity, drift = nem_egilimi(self.history, adaptive[1]) if adaptive else (None, False)
        if len(self.rh_pending) == 30:
            past = self.rh_pending.popleft()
            if past is not None:
                self.rh_error += abs(past-rh)
        self.rh_pending.append(humidity)
        # Isınma: CUSUM her zaman; çevrim ön uyarısı yalnız oturumda kanıtlandıysa.
        d = self.tracker.dongu
        change = self.cusum.ekle(temp)
        if self.raw is not None:
            age = d.an - self.raw
            if d.artis and 0 < age <= 30:
                self.proven, self.raw = True, None
            elif age >= 30:
                self.proven, self.raw = False, None
        if d.uyari:
            self.raw = d.an
        warning = bool((change or (self.proven and d.uyari)) and
                       d.an-self.last_warning > 30 and d.an-d.son_artis > 30)
        if warning:
            self.last_warning = d.an
        active = self.last_warning > d.son_artis and d.an-self.last_warning < 30
        rising = active or 0 <= d.an-d.son_artis < 5
        note = r['durum']
        if active:
            note = 'Ön uyarı · sıcaklık'
        elif r['kalan'] and not self.proven:
            note = 'Çevrim tahmini doğrulanmadı'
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
                    pred72=[round(float(adaptive[0]), 4),round(float(humidity),4)] if adaptive else None,
                    humidity_trend=drift, cnn_calls=self.tracker.cnn.sayac,
                    mae72=[round(self.adapt[1]/n,5),round(self.rh_error/n,5)] if n else None,
                    pred_adaptive=[round(float(x), 4) for x in adaptive] if adaptive else None,
                    choice=list(self.select.secim) if adaptive else None,
                    mae_adaptive=[round(self.adapt[1]/self.adapt[0], 5), round(self.adapt[2]/self.adapt[0], 5)] if self.adapt[0] else None,
                    fan=self.fan, mismatch=bool(r['uyumsuz']),
                    note=note, cycle_proven=self.proven, warning=warning,
                    heating_event=bool(d.artis), rising=rising,
                    **environment(temp,rh),
                    damp=bool(rh >= 80 or len(self.history)==31 and rh-self.history[0][1] >= 10))


class Climate75(Climate):
    """Expose the older predictions separately for a simultaneous control."""
    def __init__(self, net=None, fan=False):
        super().__init__(net, fan)
        self.temperature = Temperature()

    def add(self, sample, source):
        out = super().add(sample, source)
        temp, signal, active = self.temperature.update(sample[0], out['heating_event'])
        if out['n'] != self.temperature.count:
            raise RuntimeError('Hedef sırası')
        out['pred75'] = [temp, out['pred72'][1]] if temp is not None else None
        out['mae75'] = ([round(self.temperature.error/out['n'],5),out['mae72'][1]]
                        if out['n'] else None)
        out['warning73'] = out['warning']
        out['warning'] = signal
        out['rising'] = active or self.temperature.i-self.temperature.event<5
        if active:
            out['note'] = 'Kısa vadeli ısınma uyarısı'
        elif out['note']=='Ön uyarı · sıcaklık':
            out['note'] = 'Sıcaklık izleniyor'
        return out


class Live:
    """One system clock, independent of browsers. Invalidate after gaps."""
    def __init__(self, read=None):
        self.read = read or sensor()
        self.net = Cnn()
        self.stop = threading.Event()
        self.last = (0, None)
        self.model = None
        self.fan = False
        self.valid_stamp = None

    def step(self, stamp):
        prev, _ = self.last
        if self.model is None or not .5 <= stamp-prev <= 1.5:
            # Tahmin geçmişi sıfırlanır, fan histerezisi korunur.
            recent = self.valid_stamp is not None and 0 < stamp-self.valid_stamp <= 3
            self.model = Climate75(self.net, fan=recent and self.fan)
        try:
            result = self.model.add(self.read(), 'hdc')
            self.fan = result['fan']
            self.valid_stamp = stamp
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


def assess(water, climate, kinds=None):
    """Advisory combination. No inference that one channel caused the other.
    kinds=(su_kaynagi, ortam_kaynagi): 'yapay', 'kayit' veya 'canli'. Türler farklıysa
    iki neden tek bir fiziksel olay gibi 'Çoklu risk' başlığında birleştirilmez."""
    causes, missing = [], []
    critical = False
    if not water or water.get('cm') is None:
        missing.append('Su okunamıyor')
    elif water['state'] == 'limit':
        causes.append('Su eşiği')
        critical = True
    elif water['state'] in ('rising','near'):
        causes.append('Su yükseliyor')
    water_risk = bool(causes)
    if climate is None:
        missing.append('Sensör verisi yok')
    else:
        if climate['temp'] >= 42:
            causes.append('Sıcaklık eşiği')
            critical = True
        elif climate['rising']:
            causes.append('Isınma eğilimi')
        if climate['damp']:
            if climate.get('near_saturation'):
                causes.append('Yüksek nem · Doyuma yakın')
            else:
                causes.append('Nem artışı' if climate['rh'] < 80 else 'Yüksek nem')
    separate = water_risk and bool(kinds) and kinds[0] != kinds[1]
    title = ('Ayrı kaynaklarda risk' if len(causes) > 1 and separate else
             'Çoklu risk' if len(causes) > 1 else causes[0] if causes else
             'Eksik veri' if missing else 'Olağan seyir')
    return dict(title=title, severity=2 if critical else int(bool(causes or missing)),
                details=causes+missing, missing=missing, kinds=list(kinds) if kinds else None)


@lru_cache(maxsize=1)
def archive():
    return csv_oku(ROOT/'docs/v7/oda.csv')


class Scenario:
    def __init__(self, case, source, cnn=None, *, closed=False, capacity=1.):
        if case not in EXPERIMENTS or source not in ('sim','hdc','archive'):
            raise ValueError('Kaynak seçimi')
        if type(closed) is not bool or not isinstance(capacity,(float,int)) or not 0 <= capacity <= 2:
            raise ValueError('Pompa ayarı')
        if case in ('sensor','doygun') and source!='sim':
            raise ValueError('Bu deney yalnızca yapay ortamla çalışır')
        self.case, self.source = case, source
        self.step = -1
        self.air = Climate75(cnn) if source != 'hdc' else None
        self.watcher = BoundaryTracker(12)
        self.pump = Pump()
        self.value = None
        self.camera = Camera()
        self.advice = Conditional()
        self.level = 3.2
        self.closed, self.capacity = closed, float(capacity)
        self.last_image = None
        self.peak = self.level
        self.saturated = False
        self.discharged = 0.

    def tick(self, model, live=None):
        self.step += 1
        t, sec = self.step/5, self.step//5
        truth = self.level
        started = time.perf_counter()
        if self.case in FROZEN and 10 < t < 20:
            image = self.last_image
        elif self.case == 'kamera' and 6 <= t < 19:
            image = None
        elif self.closed or self.case in ('donma_baskin','donma_dur'):
            image = render_water(self.case,t,truth)
        else:
            # Retain original open-loop input, including injectable faults.
            image = pixels(self.case,t)
        self.last_image = image
        generated = time.perf_counter()
        if image is None:
            self.camera = Camera()
        frozen = image is not None and self.camera.frozen(image, t)
        obs = ((None, 0., 'Görüntü yok') if image is None else
               (None, 0., 'Görüntü donmuş') if frozen else model.measure(image, 16))
        water = self.watcher.update(t, *obs)
        if image is None or frozen:
            water.update(cm=None, state='unseen', eta=None, note=obs[2])
        hint = self.advice.update(t, water['cm'], 12, self.camera.since if frozen else None)
        pump = self.pump.update(water,12)
        flow = FLOW.get(self.case,0.) if t>=3 else 0.
        if self.case=='donma_dur' and t>=10:
            flow = 0.
        drain = self.capacity if self.closed and pump['durum']=='çalışıyor' else 0.
        # Model tank cross-section 200/3 cm² gives 4 L/min at 1 cm/s.
        if self.closed:
            pump['litre'] = round(self.discharged,3)
            self.discharged += drain*.2/15
        self.peak = max(self.peak,truth)
        ceiling = 15.5 if self.closed or self.case in ('donma_baskin','donma_dur') else 14.
        self.level = min(ceiling,max(0.,truth+.2*(flow-drain)))
        self.saturated |= truth >= ceiling
        if self.source == 'hdc':
            self.value = live.get(time.monotonic()) if live else None
        elif self.step % 5 == 0:
            sample = archive()[sec] if self.source == 'archive' else climate_input(self.case, sec)
            if sample is None:
                if self.value is not None:
                    self.air = Climate75(self.air.tracker.cnn)
                self.value = None
            else:
                self.value = self.air.add(sample, self.source)
        risk = assess(water,self.value,('yapay',{'sim':'yapay','archive':'kayit','hdc':'canli'}[self.source]))
        view = {k:water.get(k) for k in ('cm','eta','state','note')}
        view.update(conditional=hint, true_cm=round(truth,4),
                    error_cm=None if water['cm'] is None else round(abs(truth-water['cm']),4))
        return dict(t=t,water=view,pump=pump,air=self.value,engine=model.mode,
                    input=image is not None and not frozen,risk=risk,
                    sim=dict(closed=self.closed,capacity=self.capacity,flow=flow,drain=drain,
                             peak_cm=round(self.peak,4),capped=self.saturated),
                    render_ms=round((generated-started)*1000,5))
