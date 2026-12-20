"""Oturum, karar noktası ve kronolojik kanıt. Skor üretmez."""

from .init import UygulamaHatasi


class Oturum:
    def __init__(self):
        self.session_id = None
        self.noktalar = []
        self.olaylar = []
        self.son_zaman = None
        self.son_nokta = None

    def ekle(self, kayit, olay):
        kimlik = kayit.get("session_id")
        nokta = kayit.get("decision_point_id")
        zaman = kayit.get("timestamp_ms")
        if not isinstance(kimlik, str) or not kimlik or not isinstance(nokta, str) or not nokta:
            raise UygulamaHatasi("oturum_yok")
        if type(zaman) is not int:
            raise UygulamaHatasi("zaman_gecersiz")
        if self.session_id is None:
            self.session_id = kimlik
        elif kimlik != self.session_id:
            raise UygulamaHatasi("oturum_farkli")
        if self.son_zaman is not None and zaman < self.son_zaman:
            raise UygulamaHatasi("kronoloji")
        if self.son_zaman is not None and zaman == self.son_zaman and nokta != self.son_nokta:
            raise UygulamaHatasi("kronoloji")
        if (nokta, olay) in self.olaylar:
            raise UygulamaHatasi("olay_tekrarli")
        self.olaylar.append((nokta, olay))
        if nokta not in self.noktalar:
            self.noktalar.append(nokta)
        self.son_zaman = zaman
        self.son_nokta = nokta
