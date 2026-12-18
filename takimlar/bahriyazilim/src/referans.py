"""Explicit, per-stream dry calibration for a fixed view. Never adapt after arming."""
import numpy as np
from girdi import tensor
from algila import locate

COUNT = 10


class ReferenceError(ValueError):
    pass


class EmptyReference:
    def __init__(self):
        self.samples = []
        self.light = []
        self.last = None
        self.base = None
        self.tolerance = None

    @property
    def ready(self):
        return self.base is not None

    def add(self, rgb, t):
        if self.ready:
            raise ReferenceError('Referans sabit. Yenilemek için yeni ölçüm aç.')
        if not np.isfinite(t) or (self.last is not None and not .05 <= t-self.last <= .65):
            raise ReferenceError('Kare akışı kesildi. Boş kapla tekrar başla.')
        light = float(rgb[::4, ::4].mean())
        if not 20 <= light <= 242:
            raise ReferenceError('Boş kap çok karanlık veya fazla aydınlık.')
        self.light.append(light)
        self.samples.append(tensor(rgb)[0])
        self.last = t
        n = len(self.samples)
        if n == COUNT:
            stack = np.stack(self.samples)
            center = np.median(stack, axis=0)
            diff = np.abs(stack - center)
            # Reject even a narrow moving line if it spans half the field.
            changed = (diff.max(axis=1) > .32).sum(axis=2)
            if np.ptp(self.light) > 12 or changed.max() >= 5:
                raise ReferenceError('Işık veya çizgiler oynadı. Kamerayı ve kabı sabitle.')
            self.tolerance = np.maximum(.16, 5 * np.median(diff, axis=0))
            self.base = center
            self.samples.clear()
        return n

    def locate(self, x, z, span):
        if not self.ready:
            raise ReferenceError('Boş kap referansı hazır değil.')
        # Tensor channels are local differences. A uniform brightness shift cancels.
        changed = (np.abs(x[0] - self.base) > self.tolerance).any(axis=0)
        support = changed.copy()
        for k in (1, 2):
            support[k:] |= changed[:-k]
            support[:-k] |= changed[k:]
        scores = np.asarray(z).reshape(192, 10)
        if not np.isfinite(scores).all():
            raise ValueError('Model çıktısı sonlu değil')
        y, quality, note = locate(np.where(support, scores, -1000.))
        if y is None:
            if not support.any():
                note = 'Boş referanstan ayrılan çizgi yok'
            return None, quality, note
        return float((1 - y/192) * span), quality, note

    def measure(self, model, rgb, span, t):
        if not self.ready or not 0 < t-self.last <= 3:
            raise ReferenceError('Referans akışı kesildi. Boş kapla tekrar başla veya referansı kapat.')
        x = tensor(rgb)
        result = self.locate(x, model.infer(x), span)
        self.last = t
        return result
