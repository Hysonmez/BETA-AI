"""Isolated virtual pump. No GPIO, network commands or impact on measured level."""
class Pump:
    def __init__(self):
        self.last=None
        self.on=False
        self.litres=0.

    def update(self,r,limit):
        t=r['t']
        cm=r['cm']
        dt=t-self.last if self.last is not None else 0
        self.last=t
        if not 0<=dt<=.65 or cm is None or r['state']=='unseen':
            self.on=False
            state='askıda'
        else:
            if self.on:
                self.litres+=dt*4/60
            if cm>=limit and r['state']=='limit':
                self.on=True
            elif cm<=limit-min(1.,limit*.2):
                self.on=False
            state='çalışıyor' if self.on else 'beklemede'
        return dict(durum=state,litre=round(self.litres,3))
