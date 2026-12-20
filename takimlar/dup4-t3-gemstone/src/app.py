"""Merkezi uygulama. Dört mesajı mevcut modüllere taşır. Algoritma yazmaz."""

from core.init import uygulama_olustur
from core.pipeline import GorselBaglanti, KararBaglanti


def ac(mod, recete, kayit_koku, gorsel=None, karar_motoru=None):
    return uygulama_olustur(mod, recete, kayit_koku, gorsel, karar_motoru)


__all__ = ["GorselBaglanti", "KararBaglanti", "ac"]
