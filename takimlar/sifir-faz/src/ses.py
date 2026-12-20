"""Ses kaynakları. Hepsi aynı arayüzü sunar: vurus_al(hucre, k, tetik) -> ~1 s ham pencere (vuruşu içerir).

SensorGirisi: Piezo sensör -> ön yükselteç -> USB ses kartı hat/mikrofon girişi. ALSA `arecord` ile sürekli
               akış okunur (ek Python ses kütüphanesi gerekmez). USB mikrofonla da aynen çalışır.
KlasorKaynagi: Önceden kaydedilmiş p{panel}_{satir}{sutun}_{vurus}.wav dosyalarını sırayla oynatır
               (sensörsüz geliştirme ve demo provası için).
"""
import glob
import os
import subprocess
import threading
import time
from collections import defaultdict

import numpy as np

from onisleme import gurultu_tabani, vurus_bul
from veri import SR, coz, oku

PENCERE = SR          # tetikten sonra alınan pencere: 1 s


class SensorGirisi:
    def __init__(self, cihaz="default", tampon_s=10):
        self.boy = SR * tampon_s
        self.tampon = np.zeros(self.boy, np.float32)
        self.toplam = 0
        self.kilit = threading.Lock()
        self.p = subprocess.Popen(["arecord", "-q", "-D", cihaz, "-f", "S16_LE", "-r", str(SR), "-c", "1", "-t", "raw"],
                                  stdout=subprocess.PIPE, bufsize=0)
        threading.Thread(target=self._oku, daemon=True).start()
        time.sleep(0.5)

    def _oku(self):
        while True:
            veri = self.p.stdout.read(1024)
            if not veri:
                break
            x = np.frombuffer(veri[: len(veri) // 2 * 2], np.int16).astype(np.float32) / 32768
            with self.kilit:
                i = self.toplam % self.boy
                ilk = min(len(x), self.boy - i)
                self.tampon[i:i + ilk] = x[:ilk]
                self.tampon[: len(x) - ilk] = x[ilk:]
                self.toplam += len(x)

    def simdi(self):
        return self.toplam

    def al(self, bas, n, zaman_asimi=5.0):
        son = time.time() + zaman_asimi
        while self.toplam < bas + n:
            if time.time() > son or self.p.poll() is not None:
                raise RuntimeError("Ses kartından veri gelmiyor (arecord -l ile cihazı kontrol edin).")
            time.sleep(0.005)
        with self.kilit:
            if bas < self.toplam - self.boy:
                raise RuntimeError("Tampon taştı")
            idx = np.arange(bas, bas + n) % self.boy
            return self.tampon[idx].copy()

    def vurus_al(self, hucre=None, k=0, tetik=None, zaman_asimi=10.0):
        if tetik is not None:                    # otomatik vurucu: tetikle, 1 s dinle
            bas = self.simdi()
            tetik()
            x = self.al(bas, PENCERE)
            if hasattr(tetik, "bekle"):
                tetik.bekle()                    # "OK" yanıtını tüket
            return x
        # El ile vuruş: sessizlik tabanına göre bekle
        adim = SR // 10
        bas = self.simdi()
        taban = gurultu_tabani(self.al(max(bas - SR, 0), min(SR, bas) or adim))
        son = time.time() + zaman_asimi
        while time.time() < son:
            x = self.al(bas, adim + 64)
            i = vurus_bul(x, taban=taban)
            if i is not None:
                b = max(bas + i - SR // 20, 0)
                return self.al(b, PENCERE)
            bas += adim
        return None

    def kapat(self):
        self.p.terminate()


class KlasorKaynagi:
    def __init__(self, klasor, hiz=1.0):
        self.d = defaultdict(list)
        for f in sorted(glob.glob(os.path.join(klasor, "**", "*.wav"), recursive=True)):
            b = coz(f)
            if b:
                self.d[(b[1], b[2])].append((b[3], f))
        for v in self.d.values():
            v.sort()
        self.hiz = hiz
        self.rng = np.random.default_rng(0)

    def vurus_al(self, hucre, k=0, tetik=None):
        if tetik is not None:
            tetik()
        liste = self.d.get(tuple(hucre))
        if not liste:
            return None
        time.sleep(0.25 / self.hiz)              # gerçek vurucunun temposu
        x = oku(liste[k % len(liste)][1])
        on = (0.002 * self.rng.standard_normal(SR // 10)).astype(np.float32)
        x = np.concatenate([on, x])
        return np.pad(x, (0, max(PENCERE - len(x), 0)))[:max(PENCERE, len(x))]

    def kapat(self):
        pass
