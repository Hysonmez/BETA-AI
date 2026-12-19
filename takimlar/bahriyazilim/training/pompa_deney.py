"""Yalnız kapalı çevrim deneyi için sanal pompa. Uygulama bu sınıfı kullanmaz."""
from pompa import Pump


class HoldPump(Pump):
    def __init__(self):
        super().__init__()
        self.seen = None

    def update(self, r, limit):
        t = r['t']
        if r['cm'] is not None and r['state'] != 'unseen':
            self.seen = t
        elif self.on and self.seen is not None and 0 <= t-self.seen <= 10 and 0 <= t-self.last <= .65:
            self.litres += (t-self.last)*4/60
            self.last = t
            return dict(durum='çalışıyor', litre=round(self.litres, 3), gorus=False)
        return super().update(r, limit)
