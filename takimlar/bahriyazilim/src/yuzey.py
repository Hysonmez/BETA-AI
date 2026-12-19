"""AQUA V5. Causal fusion in a fixed, rectified, explicitly dry-start view."""
from collections import deque
from statistics import median

import numpy as np

from girdi import grid, tensor
from referans import COUNT, EmptyReference, ReferenceError
from takip import Tracker

HEIGHT = 192
ROWS = np.arange(HEIGHT, dtype=np.float32)
SHIFTS = np.arange(-5, 6)


def box(x, radius):
    """Running vertical mean, replicated border."""
    pad = [(radius+1, radius)] + [(0, 0)]*(x.ndim-1)
    a = np.pad(x, pad, mode='edge').cumsum(0, dtype=np.float32)
    w = 2*radius+1
    return (a[w:] - a[:-w])/w


def gray(im):
    p = im.astype(np.float32)
    return (p[:,:,0]+p[:,:,1]+p[:,:,2])*(1/3)


def strips(a):
    return a.reshape(HEIGHT, 10, 16).mean(axis=2)


def rise(a):
    s = box(a, 1)
    return s - np.roll(s, 3, axis=0)


def detail(a):
    # Horizontal variation within each row. No edge across the image border.
    return np.abs(np.diff(a, axis=1)).mean(axis=1)


def local_max(a, radius):
    return np.maximum.reduce([np.roll(a, n, axis=0) for n in range(-radius, radius+1)])


class DryView:
    """Track small translations using stationary detail above the water."""
    def __init__(self, reference):
        self.ref = gray(reference)
        self.edges = np.diff(strips(self.ref), axis=0)[6:36]
        self.ref_lines = strips(self.ref)
        self.known = local_max(rise(self.ref_lines), 1).clip(0)
        self.anchors = np.abs(rise(self.ref_lines))>24
        self.texture = box(detail(self.ref), 3)
        self.dotted = bool(np.mean(self.texture[30:160] > 5) > .35)
        self.dx = self.dy = 0

    def align(self, image):
        # Use the rim in the upper portion only. Ambiguous alignments stay put.
        g = gray(image)
        ref = self.edges
        band = np.diff(strips(g)[:43], axis=0)
        patches = band[SHIFTS[:, None]+np.arange(6, 36)]
        cost = np.abs(patches-ref).clip(max=12).mean((1,2))
        idx = int((cost + .035*np.abs(SHIFTS)).argmin())
        if cost[idx] < 2.8 and cost.max()-cost[idx] > .35:
            self.dy = int(SHIFTS[idx])
        if self.dotted:
            # Use a textured area high in the view. Do not lock onto foam.
            a = self.ref[40:68:2, 8:-8:2]
            b = g[40+self.dy:68+self.dy:2]
            c = b[:, np.arange(8,152,2)[None,:]+SHIFTS[:,None]]
            diff = c-a[:,None,:]
            err = np.abs(diff-diff.mean((0,2))[None,:,None]).mean((0,2))
            if err.min()<14 and err.max()-err.min()>4:
                self.dx = int(SHIFTS[err.argmin()])
        if self.dx or self.dy:
            # Duplicate border pixels instead of wrapping opposite edges.
            iy = np.clip(np.arange(192)+self.dy, 0, 191)
            ix = np.clip(np.arange(160)+self.dx, 0, 159)
            image = image[iy[:,None], ix]
            g = g[iy[:,None], ix]
        return image, g

    def evidence(self, g, logits):
        # Broad support across strips suppresses localized splash highlights.
        lines = strips(g)
        diff = (rise(lines) - .9*self.known).clip(0)
        region = local_max(diff, 2)
        support = (region > 5).mean(axis=1)
        light = (region.clip(max=23).mean(axis=1) +
                 .24*diff.clip(max=18).mean(axis=1))*support
        texture = np.zeros(HEIGHT, dtype=np.float32)
        changed = np.abs(lines-self.ref_lines)
        if self.dotted:
            # Loss of detail is expected below the interface, not above it.
            energy = box(detail(g), 3)
            lost = 12*(1-energy/np.maximum(self.texture,1)).clip(0,1)*np.minimum(1.,self.texture/6)
            transition = (np.roll(lost,-5)-np.roll(lost,5)).clip(0)
            texture = 1.7*transition*np.minimum(1.,np.roll(energy,5)/4)
        elif np.mean(detail(g)>5)>.30:
            return None  # Untextured scene replaced by a patterned object.
        else:
            # A dark object entering the tank must not be treated as a glint.
            light *= np.clip((np.median(lines,axis=1)-np.median(self.ref)*.70)/40,0,1)
        # The local CNN vote is meaningful even for several competing peaks.
        # Never use the network score as a calibrated probability.
        if not np.isfinite(logits).all():
            raise ValueError('Model çıktısı sonlu değil')
        vote = local_max(logits.reshape(HEIGHT,10), 2)
        cnn = np.mean((vote>.6) & (local_max(changed,2)>6),axis=1)
        score = (light + texture)*(1+.25*cnn) + 3*cnn*support
        score[:8] = score[-14:] = 0
        return score, light, texture, cnn


class Surface:
    """One object per stream. Samples never see reference labels or future frames."""
    def __init__(self):
        self.samples = deque(maxlen=COUNT)
        self.view = None
        self.last = self.first = None
        self.history = deque(maxlen=12)
        self.pending = deque(maxlen=4)
        self.info = {}
        self.seen = None
        self.levels = deque(maxlen=5)

    @property
    def ready(self):
        return self.view is not None

    def add(self, rgb, t):
        if self.ready or not np.isfinite(t) or t<0:
            raise ReferenceError('Yeni bir boş kap oturumu aç.')
        if self.last is not None and not .05 <= t-self.last <= .65:
            raise ReferenceError('Kalibrasyon kesildi. Kabı boşaltıp yeniden başla.')
        if self.first is None:
            self.first = t
        if t-self.first >= 5:
            raise ReferenceError('İlk beş saniyede sabit boş kap bulunamadı.')
        self.last = t
        im = grid(rgb)
        self.samples.append((t,im.copy()))
        if len(self.samples)<COUNT:
            return len(self.samples)
        check = EmptyReference()
        try:
            for stamp, frame in self.samples:
                check.add(frame,stamp)
        except ReferenceError:
            self.samples.popleft()
            return len(self.samples)
        self.view = DryView(np.median([f for _,f in self.samples],axis=0))
        self.samples.clear()
        return COUNT

    def refine(self, g, row):
        return row

    def measure(self, model, rgb, span, t):
        if not self.ready or not 0<t-self.last<=3 or not 0<span<=200:
            raise ReferenceError('Akış veya ölçek değişti. Referansı yeniden al.')
        self.last=t
        image, g = self.view.align(grid(rgb))
        self.info = dict(dx=self.view.dx,dy=self.view.dy,desen=self.view.dotted)
        if hasattr(model, 'compare_view'):
            cues = model.compare_view(self, g)

        else:
            cues = self.view.evidence(g, model.infer(tensor(image)))
        if cues is None:
            self.pending.clear()
            return None,0.,'Arka plan değişti'
        score,light,texture,cnn=cues
        history=self.history
        while history and t-history[0][0]>2.0:
            history.popleft()
        weight=score.copy()
        if history:
            recent=median([r for _,r in list(history)[-3:]])
            gap=t-history[-1][0]
            weight *= np.maximum(.10, 1-abs(ROWS-recent)/(27+10*gap))
        i=int(weight.argmax())
        if hasattr(model, 'compare_view') and getattr(self,'votes',None) is not None:
            self.info['oylar'] = [round(float(a),3) for a in self.votes[i]]
        self.info.update(isik=round(float(light[i]),2),doku=round(float(texture[i]),2),
                         cnn=round(float(cnn[i]),2))
        if score[i]<5 or weight[i]<3:
            if (hasattr(model, 'compare_view') and history and gap <= .4 + 1e-8
                    and weight[i]>=4 and cnn[i]>=.60 and abs(i-recent)<=3):
                # Candidate for independent patch matching only.
                self.info['aday_satir'] = i
            self.pending.clear()
            return None,0.,'Ortak yüzey çizgisi bulunamadı'
        window=slice(i-2,i+3)
        strength=score[window]**2
        row=float((ROWS[window]*strength).sum()/strength.sum())
        row = self.refine(g, row)
        if hasattr(model, 'compare_view'):
            row = model.fuse(row, cnn, score[i], self.info)
        # Strong dry landmarks above a candidate must survive. A moving
        # sign or a replaced background must not seed a new track.
        if not history and not self.view.dotted:
            stop = max(0,i-10)
            anchors = self.view.anchors[:stop]
            if anchors.sum()>=10:
                match = local_max(abs(rise(strips(g))),2)[:stop] > 12
                if match[anchors].mean()<.65:
                    self.pending.clear()
                    return None,0.,'Sabit işaretler değişti'
        if not history or abs(row-recent)>12:
            if self.pending and (abs(row-self.pending[-1][1])>9 or t-self.pending[-1][0]>.6):
                self.pending.clear()
            self.pending.append((t,row))
            if len(self.pending)<3:
                return None,0.,'Çizgi sürekliliği doğrulanıyor'
            # A dry-start stream must establish its first track in the lower half.
            if not history and (self.seen is None or t-self.seen>5) and row<HEIGHT*.50:
                return None,0.,'Tabandan başlayan dolum görülmedi'
            history.clear()
        self.pending.clear()
        history.append((t,row))
        self.seen = t
        level=(1-row/HEIGHT)*span
        # Suppress brief reversals from bubbles and the reflected lower edge.
        # Operate only on observed samples and never fill in missing frames.
        while self.levels and t-self.levels[0][0]>.85:
            self.levels.popleft()
        self.levels.append((t,level))
        filtered=median([v for _,v in self.levels])
        self.info.update(brut_cm=round(level,3))
        return float(filtered),round(min(1.,float(score[i])/28),4),''


class SurfaceTracker(Tracker):
    def update(self,t,value,score=0.,reason=''):
        # Old alarms must not reappear after an extended absence of a boundary.
        if self.q and t-self.q[-1][0]>1.5:
            self.__init__(self.limit)
        return super().update(t,value,score,reason)
