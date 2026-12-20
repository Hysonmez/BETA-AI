"""Çıkarımı değiştirmeden kaynak uyarılarını açıkla ve eksik okumaları izle."""

from collections import deque

from src.izleme import Olcum, sabitle
from src.tahmin import basitler, ozellik

EGITIM = "Eğitim aralığı dışında"
OZELLIKLER = ("son", "ortalamadan fark", "5 s fark", "15 s fark", "30 s fark",
              "59 s fark", "10 s eğim", "30 s eğim", "60 s eğim", "yayılım")


def trend30(gecmis):
    return basitler([(o.temp, o.rh) for o in gecmis])["trend30"]


def uyarilari_acikla(gecmis, sabit, paket, canli):
    """Ham uyarılar ve sınırlar donmuş modeldeki gibi kalır."""
    for u in sabit.uyarilar:
        if u == EGITIM:
            x = ozellik([(o.temp, o.rh) for o in gecmis])
            disi = [("T" if i < 10 else "RH") + " " + OZELLIKLER[i % 10]
                    for i, v in enumerate(x) if not paket["min"][i] <= v <= paket["max"][i]]
            yield f"{u}: {', '.join(disi)}. Tahmin ve aralık burada doğrulanmadı."
        elif u.startswith("HDC2010") and not canli:
            yield f"Varsayımsal kart koşulu: {u} (sensör hatası sayılmaz)."
        else:
            yield u


class KayipIzleyici:
    """Her gerçek zaman adımı için tek çağrı. None, o saniyede okuma yok demektir."""

    def __init__(self, paket):
        self.paket = paket
        self.gecmis = deque(maxlen=60)
        self.onceki = None
        self.sabit = None

    def adim(self, sn: int, olcum: Olcum | None):
        if self.onceki is not None and sn != self.onceki + 1:
            raise ValueError("Her saniye sırayla bildirilmeli; eksik okumada None kullanın.")
        if olcum is not None and olcum.saniye != sn:
            raise ValueError("Ölçüm saati uyuşmuyor.")
        self.onceki = sn
        if olcum is not None:
            self.sabit = None
            self.gecmis.append(olcum)
            return "ÖLÇÜM", olcum.rh

        if len(self.gecmis) == 60:
            self.sabit = sabitle(tuple(self.gecmis), self.paket)
        self.gecmis.clear()
        if self.sabit is not None:
            deger = self.sabit.deger(sn)
            if deger is not None:
                return "TAHMİN", deger
            self.sabit = None
        return "BİLİNMİYOR", None
