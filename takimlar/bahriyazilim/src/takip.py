"""Causal, robust trends over two time scales. No stale reading on missing data."""
from collections import deque
from statistics import median
import math

from egilim import pulses, swell


def fit(q,t,seconds,bins):
    cells=[[] for _ in range(bins)]
    for s,z in reversed(q):
        if t-s>seconds:
            break
        cells[min(bins-1,int((t-s)*bins/seconds))].append((s,z))
    samples=[(median(s for s,_ in g),median(z for _,z in g)) for g in cells if g]
    if len(samples)<bins*.72 or samples[0][0]-samples[-1][0]<seconds*.66:
        return None
    rates=[(z-w)/(s-r) for i,(s,z) in enumerate(samples)
           for r,w in samples[i+1:] if s-r>=seconds*.3]
    v=median(rates)
    b=median(z-v*(s-t) for s,z in samples)
    residuals=[abs(z-b-v*(s-t)) for s,z in samples]
    spread=max(1.48*median(abs(a-v) for a in rates),2*median(residuals)/seconds)
    return v,spread,max(residuals)


class Tracker:
    extended = True
    forecast_cycles = False

    def __init__(self,limit):
        if not math.isfinite(limit) or limit<=0:
            raise ValueError('Geçersiz eşik')
        self.limit=limit
        self.q=deque(maxlen=1600)
        self.last=self.jump=self.candidate=self.release=None
        self.latch=False
        self.wave_until=0
        self.near=False
        self.conditional=False
        self.active=None
        self.exit_since=None

    def update(self,t,value,score=0.,reason=''):
        r=self._estimate(t,value,score,reason)
        # Do not hold an expired cycle forecast as a confirmed warning.
        if self.conditional and r['state'] != 'near':
            self.active=self.exit_since=None
            self.near=False
        self.conditional = r.pop('_cycle', False)
        if r['state'] in ('limit','unseen','wait') or r['note']=='Seviye düşüyor':
            self.active=self.exit_since=None
            self.near=False
        elif r['state']=='near' or (r['state']=='rising' and self.active!='near'):
            self.active=r['state']
            self.exit_since=None
        elif self.active:
            if self.exit_since is None:self.exit_since=t
            if t-self.exit_since<3:
                # Keep only the warning. Do not invent a countdown during instability.
                r.update(state=self.active,note='Eğilim yeniden doğrulanıyor',
                         eta=None,lo=None,hi=None)
                self.near=self.active=='near'
            else:
                self.active='rising' if r['state']=='rising' else None
                self.near=False
                self.exit_since=None
        return r

    def _estimate(self,t,value,score,reason):
        if not math.isfinite(t) or t<0:
            raise ValueError('Geçersiz zaman')
        q=self.q
        if self.last is not None and (t<=self.last or t-self.last>3):
            self.__init__(self.limit)
            q=self.q
        self.last=t
        if q and t-q[-1][0]>1.5:
            q.clear()
            self.candidate=self.jump=self.release=None
        r=dict(t=round(t,3),cm=None,speed=None,eta=None,lo=None,hi=None,score=score,
               state='unseen',note=reason or 'Ölçüm yok')
        if value is None or not math.isfinite(value):
            self.release=None
            return r
        if q and abs(value-q[-1][1])>2.5*(t-q[-1][0])+.65:
            if not self.jump or abs(self.jump[1]-value)>.6:
                self.jump=(t,value)
            if t-self.jump[0]<.85:
                r['note']='Ani değişim doğrulanıyor'
                return r
            q.clear()
            self.candidate=None
        self.jump=None
        q.append((t,value))
        while t-q[0][0]>65:
            q.popleft()
        level=median(z for s,z in list(q)[-8:] if t-s<=.55)
        r.update(cm=round(level,3),state='wait',note='Eğilim ölçülüyor')
        if level>=self.limit:
            self.latch=True
        if self.latch:
            if level<=self.limit-.25:
                if self.release is None:self.release=t
                if t-self.release>=1.5:
                    self.latch=False
                    self.release=None
                    self.candidate=None
            else:
                self.release=None
            if self.latch:
                above=level>=self.limit
                r.update(state='limit',eta=0 if above else None,
                         note='Deney eşiğine ulaşıldı' if above else 'Eşik uyarısı sürüyor')
                return r
        age=t-q[0][0]
        if age<4 or len(q)<8:
            return r
        f=fit(q,t,min(age,6.),8)
        if f is None:
            self.candidate=None
            return r
        speed,spread,res=f
        r.update(speed=round(speed,4),state='steady',note='Belirgin yükseliş yok')
        if self.extended and age >= 11.5:
            trend = swell(q, t)
            if trend is not None:
                rate, width, center = trend
                left = self.limit-center
                if left > 0:
                    self.candidate = None
                    eta = left/rate
                    self.near = eta <= (17 if self.near else 15)
                    r.update(state='near' if self.near else 'rising',
                             speed=round(rate,5), eta=round(eta,1),
                             lo=round(left/(rate+width),1), hi=round(left/(rate-width),1),
                             note='Dalga ortalaması yükseliyor')
                    return r
            periodic = pulses(q, t, self.limit) if self.forecast_cycles else None
            if periodic is not None:
                rate, eta, width = periodic
                self.candidate = None
                self.near = True
                r.update(state='near', _cycle=True, speed=round(rate,5), eta=round(eta,1),
                         lo=round(max(0,eta-width),1), hi=round(eta+width,1),
                         note='Koşullu ön uyarı · Bir sonraki dolum gerçekleşirse')
                return r
        long=fit(q,t,min(age,60),12) if age>=24 else None
        slow=False
        if long and .004<=long[0]<=.085 and long[0]>2*long[1] and long[2]<.24:
            if abs(speed)<.085 and res<.24:
                speed,spread,res=long
                slow=True
        # A large residual alone can be the start of a steady fill. Look for a reversal.
        if res>.40:
            trace=[z for s,z in q if t-s<6]
            if (max(trace)>max(trace[0],trace[-1])+.35 or
                    min(trace)<min(trace[0],trace[-1])-.35):
                self.wave_until=t+5
        if t<self.wave_until:
            self.candidate=None
            r.update(state='irregular',note='Dalga veya düzensiz değişim')
            return r
        if not slow and (speed<.075 or speed<=1.2*spread or res>max(.32,speed*.32)):
            self.candidate=None
            if res>.40:
                r.update(state='irregular',note='Dalga veya düzensiz değişim')
            elif speed<-.06 and -speed>1.55*spread:
                r['note']='Seviye düşüyor'
            return r
        recent=[z for s,z in q if 1.1<=t-s<=1.95]
        if not slow and (not recent or level-median(recent)<speed*.28 and abs(level-median(z for s,z in q if t-s<=1.8))<.055):
            self.candidate=None
            r.update(state='steady',note='Yükseliş doğrulanamadı')
            return r
        # Never start a fresh countdown on a plateau left by a short pour.
        if self.extended and not slow and not self.near:
            tail = [z for s,z in reversed(q) if t-s <= .85]
            if len(tail) >= 3 and max(tail)-min(tail) < .01:
                self.candidate = None
                return r
        if self.candidate is None:self.candidate=t
        if t-self.candidate<1.6:
            r.update(note='Yükseliş doğrulanıyor')
            return r
        left=self.limit-level
        eta=left/speed
        # Descriptive sensitivity interval, not a calibrated confidence interval.
        width=max(spread,.05*speed)
        self.near=eta<=(17 if self.near else 15)
        r.update(state='near' if self.near else 'rising',
                 note='Eşik yaklaşıyor' if self.near else
                      ('Yavaş yükseliş' if slow else 'Seviye yükseliyor'),
                 speed=round(speed,5),eta=round(eta,1),
                 lo=round(left/(speed+width),1),hi=round(left/(speed-width),1))
        return r
