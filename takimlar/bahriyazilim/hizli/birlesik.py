"""CPU deneyi. Claude'un 65 çift hesabını STABIL'in kilitli ORT girişine uygular.

Kullanılan modüller aday.py (Claude dönüşü) ve gru_tam.py (O1-11 hızlı sürüm).
Veri, model, eşikler, bekleme sınırı ve kalibrasyon aynıdır.
"""
import math
import numpy as np

from aday import _sonda, olcek, kanallar
from gru_tam import Candidate as Hizli
from src.features09 import features
from src.predict09 import Candidate as Referans


class Kompakt:
    """Yalnızca Hizli.scores içindeki örnek kilidi altında çalışır."""
    def __init__(self, dest):
        self.dest = dest

    def __call__(self, g):
        g = np.asarray(g, dtype=np.float32)
        if g.shape != (20, 3):
            raise ValueError('history')
        p, scale = olcek(g)
        if not math.isfinite(float(scale[0])):
            raise ValueError('history')
        np.copyto(self.dest, kanallar(g, p, scale))
        return self.dest, scale


class Birlesik(Hizli):
    """Tek örnekte tek yürütme, paylaşılmayan sonuçlar ve başlangıç denetimi."""
    def __init__(self, settings=None):
        super().__init__(settings)
        self._lags = Kompakt(self._x)
        for g in _sonda():
            x, s = features(g[None])
            y, scale = Referans.scores(self, g)
            pred, factor = self.scores(g)
            if (self._x.tobytes() != x.tobytes() or pred.dtype != y.dtype
                    or pred.tobytes() != y.tobytes() or factor != scale
                    or factor != float(s[0, 0])):
                raise RuntimeError("GRU self-test failed")
        self.calls = 0

    def scores(self, g):
        if self.cfg['weights'] != {'gru': 1.0}:
            raise ValueError('expected GRU only')
        return super().scores(g)
