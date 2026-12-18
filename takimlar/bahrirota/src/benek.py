"""Explicit V5.1 partial-fill mode. Only the exposed upper texture is checked."""
import numpy as np

from girdi import grid
from referans import COUNT, ReferenceError
from yuzey import Surface, DryView, gray, strips, local_max


class PatternView(DryView):
    def evidence(self, g, logits):
        cues = super().evidence(g, logits)
        if cues is None:
            return None
        score, light, texture, cnn = cues
        # A strong, fixed highlight can survive reference subtraction.
        # Require a local change in several strips before starting a track.
        delta = local_max(np.abs(strips(g) - self.ref_lines), 3)
        score[(delta > 2).sum(axis=1) < 3] = 0
        return score, light, texture, cnn


class PatternStart(Surface):
    """Keep V5 tracking and change only the initial reference check.

    A stable, textured upper region is a precondition, not evidence of water.
    The lower half may already contain liquid. Its initial level is unknown.
    """
    def add(self, image, t):
        if self.ready or not np.isfinite(t) or t < 0:
            raise ReferenceError('Yeni bir benekli ölçüm başlat.')
        if self.last is not None and not .05 <= t-self.last <= .65:
            raise ReferenceError('Kareler kesildi. Benekli ölçümü yeniden başlat.')
        self.last = t
        self.samples.append((t, grid(image).copy()))
        if len(self.samples) < COUNT:
            return len(self.samples)

        stack = np.stack([f for _, f in self.samples])
        ref = np.median(stack, axis=0)
        view = PatternView(ref)
        upper = slice(40, 80)
        if not view.dotted or np.mean(view.texture[upper] > 5) < .75:
            raise ReferenceError('Üst bölgede yeterli benek görünmüyor. Deseni ve kadrajı kontrol et.')
        band = stack[:, upper].astype('float32').mean(axis=-1)
        mid = gray(ref)[upper]
        errors = np.mean(np.abs(band-mid), axis=(1, 2))
        if np.percentile(errors, 90) > 15 or not 20 < mid.mean() < 242:
            raise ReferenceError('Üst desen oynuyor veya ışık uygun değil. Yeniden başlat.')
        self.view = view
        self.samples.clear()
        return COUNT
