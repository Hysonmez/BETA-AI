"""Bağımsız, saf Python MATLAB v5 (.mat) okuyucu: hücre, yapı, sayısal diziler ve opak (MCOS) nesneler.

Yalnızca standart kütüphane + numpy. MATLAB'in belgelenmiş MAT-File Format (v5) yapısına göre
yazıldı. Opak nesnelerin içeriği (__function_workspace__ altındaki MCOS yığını) çözümlenmez, ham
öğe ağacı olarak döner; anlamlandırma işi çağırana kalır (bkz. halmstad_coco.py).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

# Veri türleri (miXXX)
MI_INT8, MI_UINT8, MI_INT16, MI_UINT16, MI_INT32, MI_UINT32 = 1, 2, 3, 4, 5, 6
MI_SINGLE, MI_DOUBLE, MI_INT64, MI_UINT64 = 7, 9, 12, 13
MI_MATRIX, MI_COMPRESSED, MI_UTF8, MI_UTF16, MI_UTF32 = 14, 15, 16, 17, 18

_NUMPY = {MI_INT8: "i1", MI_UINT8: "u1", MI_INT16: "i2", MI_UINT16: "u2", MI_INT32: "i4",
          MI_UINT32: "u4", MI_SINGLE: "f4", MI_DOUBLE: "f8", MI_INT64: "i8", MI_UINT64: "u8",
          MI_UTF8: "u1", MI_UTF16: "u2", MI_UTF32: "u4"}

# Dizi sınıfları (mxXXX_CLASS)
MX_CELL, MX_STRUCT, MX_OBJECT, MX_CHAR, MX_SPARSE = 1, 2, 3, 4, 5
MX_OPAQUE = 17


@dataclass
class Dizi:
    sinif: int
    boyut: tuple
    ad: str = ""
    veri: object = None  # numpy dizisi, liste (hücre), sözlük (yapı) ya da opak içerik
    opak_tur: str = ""
    opak_sinif: str = ""
    alanlar: list = field(default_factory=list)

    def __repr__(self):
        return f"Dizi(sinif={self.sinif}, boyut={self.boyut}, ad={self.ad!r}, opak={self.opak_sinif!r})"


class Okuyucu:
    def __init__(self, veri: bytes, endian: str = "<"):
        self.b = veri
        self.e = endian

    def eleman(self, o: int):
        """o konumundaki öğe: (tür, yük başlangıcı, yük uzunluğu, sonraki öğe konumu)."""
        ilk = struct.unpack_from(self.e + "I", self.b, o)[0]
        if ilk >> 16:  # küçük öğe biçimi: tür ve boyut tek 4 baytta, veri sonraki 4 baytta
            tur, uz = ilk & 0xFFFF, ilk >> 16
            return tur, o + 4, uz, o + 8
        tur, uz = struct.unpack_from(self.e + "II", self.b, o)
        bas = o + 8
        son = bas + uz
        if tur != MI_COMPRESSED and son % 8:
            son += 8 - son % 8
        return tur, bas, uz, son

    def sayisal(self, o: int):
        tur, bas, uz, son = self.eleman(o)
        dt = np.dtype(self.e + _NUMPY[tur])
        return np.frombuffer(self.b, dtype=dt, count=uz // dt.itemsize, offset=bas).copy(), son

    def metin(self, o: int):
        tur, bas, uz, son = self.eleman(o)
        return self.b[bas:bas + uz].decode("latin-1"), son

    def matris(self, bas: int, uz: int) -> Dizi:
        """miMATRIX yükünü çözümler."""
        son_sinir = bas + uz
        if uz == 0:
            return Dizi(0, (0, 0))
        bayrak, o = self.sayisal(bas)
        sinif = int(bayrak[0] & 0xFF)
        if sinif == MX_OPAQUE:
            ad, o = self.metin(o)
            opak_tur, o = self.metin(o)
            opak_sinif, o = self.metin(o)
            icerik = self.oge(o)[0] if o < son_sinir else None
            return Dizi(sinif, (), ad, icerik, opak_tur, opak_sinif)
        boyut, o = self.sayisal(o)
        boyut = tuple(int(x) for x in boyut)
        ad, o = self.metin(o)
        d = Dizi(sinif, boyut, ad)
        adet = int(np.prod(boyut)) if boyut else 0
        if sinif == MX_CELL:
            d.veri = []
            for _ in range(adet):
                alt, o = self.oge(o)
                d.veri.append(alt)
        elif sinif in (MX_STRUCT, MX_OBJECT):
            if sinif == MX_OBJECT:
                _, o = self.metin(o)  # sınıf adı
            ad_uz, o = self.sayisal(o)
            ad_uz = int(ad_uz[0])
            tur, abas, auz, o = self.eleman(o)
            ham = self.b[abas:abas + auz]
            d.alanlar = [ham[i:i + ad_uz].split(b"\0")[0].decode("latin-1") for i in range(0, auz, ad_uz)]
            d.veri = []
            for _ in range(adet):
                kayit = {}
                for a in d.alanlar:
                    kayit[a], o = self.oge(o)
                d.veri.append(kayit)
        elif sinif == MX_SPARSE:
            d.veri = None  # bu proje için gerekmiyor
        else:
            gercek, o = self.sayisal(o)
            if sinif == MX_CHAR:
                d.veri = "".join(chr(c) for c in gercek.ravel(order="F")) if gercek.size else ""
            else:
                d.veri = gercek.reshape(boyut, order="F") if gercek.size == adet else gercek
        return d

    def oge(self, o: int):
        """Bir üst düzey öğe: (değer, sonraki konum). Sıkıştırılmışsa açılır."""
        tur, bas, uz, son = self.eleman(o)
        if tur == MI_COMPRESSED:
            ic = Okuyucu(zlib.decompress(self.b[bas:bas + uz]), self.e)
            return ic.oge(0)[0], son
        if tur == MI_MATRIX:
            return self.matris(bas, uz), son
        if tur in _NUMPY:
            return self.sayisal(o)[0], son
        return None, son


def oku(yol) -> dict:
    """Dosyadaki tüm değişkenler: {ad: Dizi}. __function_workspace__ ham bayt olarak döner."""
    b = open(yol, "rb").read()
    endian = ">" if b[126:128] == b"MI" else "<"
    r = Okuyucu(b, endian)
    o, sonuc = 128, {}
    while o + 8 <= len(b):
        deger, o = r.oge(o)
        if isinstance(deger, Dizi):
            sonuc[deger.ad or f"_{len(sonuc)}"] = deger
    return sonuc


def calisma_alani(ham: np.ndarray) -> Dizi:
    """__function_workspace__ baytlarını çözümler: başında 8 baytlık alt sistem başlığı olan bir MAT akışı."""
    b = ham.astype(np.uint8).tobytes()
    endian = ">" if b[2:4] == b"MI" else "<"
    r = Okuyucu(b, endian)
    return r.oge(8)[0]
