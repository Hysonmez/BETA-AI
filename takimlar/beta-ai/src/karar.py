"""Akan çıkarım sonuçları için kararlı alarm katmanı (histerezis).

Model her 100 ms'de bir pencere için sınıf olasılıkları verir. Tek bir yüksek değer alarm
çaldırmaz: P(spoof) = 1 − P(temiz) üstel ortalaması AÇMA eşiğini art arda `acma_adim` kez
geçince alarm açılır, KAPAMA eşiğinin altında `kapama_adim` kez kalınca kapanır.
Alarmın türü, alarm süresince biriken saldırı sınıfı olasılıklarının en büyüğüdür.
"""

from __future__ import annotations

import numpy as np

SINIFLAR = ["temiz", "sicrama", "suruklenme", "gecikme"]


class KararKatmani:
    def __init__(self, acma=0.85, kapama=0.35, acma_adim=3, kapama_adim=15, alfa=0.5):
        self.acma, self.kapama = acma, kapama
        self.acma_adim, self.kapama_adim, self.alfa = acma_adim, kapama_adim, alfa
        self.sifirla()

    def sifirla(self):
        self.ema = 0.0
        self.alarm = False
        self.sayac = 0
        self.birikim = np.zeros(len(SINIFLAR) - 1)

    def guncelle(self, olasilik) -> dict:
        olasilik = np.asarray(olasilik, dtype=np.float64)
        p = 1.0 - olasilik[0]
        self.ema = self.alfa * p + (1 - self.alfa) * self.ema
        degisti = False
        if not self.alarm:
            self.sayac = self.sayac + 1 if self.ema >= self.acma else 0
            if self.sayac >= self.acma_adim:
                self.alarm, self.sayac, degisti = True, 0, True
                self.birikim[:] = 0
        else:
            self.sayac = self.sayac + 1 if self.ema < self.kapama else 0
            if self.sayac >= self.kapama_adim:
                self.alarm, self.sayac, degisti = False, 0, True
        if self.alarm:
            self.birikim += olasilik[1:]
        tur = SINIFLAR[1 + int(self.birikim.argmax())] if self.alarm else "temiz"
        return {"p_spoof": float(p), "ema": float(self.ema), "alarm": self.alarm, "tur": tur, "degisti": degisti}
