"""Uygulama girişi. MCRA, Verify ve O1 denetimini yeniden yazmaz."""


class UygulamaHatasi(Exception):
    """Akış durduğunda kod taşır. Sahte mesaj üretmez."""

    def __init__(self, kod):
        self.kod = kod
        super().__init__(kod)


def uygulama_olustur(mod, recete, kayit_koku, gorsel=None, karar_motoru=None):
    from .pipeline import Hatti

    return Hatti(mod, recete, kayit_koku, gorsel, karar_motoru)
