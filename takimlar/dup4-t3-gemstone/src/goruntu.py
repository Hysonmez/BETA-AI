"""16 bit başlıklı gri tonlu PNG okuma ve yazma. Yalnızca standart kütüphane."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def png_yaz(yol: Path, pikseller: list[list[int]]) -> None:
    yukseklik = len(pikseller)
    genislik = len(pikseller[0])
    ham = b"".join(b"\x00" + bytes(satir) for satir in pikseller)
    ihdr = struct.pack(">IIBBBBB", genislik, yukseklik, 8, 0, 0, 0, 0)
    veri = b"\x89PNG\r\n\x1a\n" + _parca(b"IHDR", ihdr) + _parca(b"IDAT", zlib.compress(ham, 9)) + _parca(b"IEND", b"")
    yol.write_bytes(veri)


def png_oku(yol: Path) -> list[list[int]]:
    veri = yol.read_bytes()
    if not veri.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"PNG değil: {yol}")
    konum = 8
    genislik = yukseklik = None
    sikistirilmis = b""
    while konum < len(veri):
        uzunluk = struct.unpack(">I", veri[konum : konum + 4])[0]
        tur = veri[konum + 4 : konum + 8]
        icerik = veri[konum + 8 : konum + 8 + uzunluk]
        konum += 12 + uzunluk
        if tur == b"IHDR":
            genislik, yukseklik, bit, renk, _, _, _ = struct.unpack(">IIBBBBB", icerik)
            if bit != 8 or renk != 0:
                raise ValueError(f"yalnızca 8 bit gri PNG desteklenir: {yol}")
        elif tur == b"IDAT":
            sikistirilmis += icerik
        elif tur == b"IEND":
            break
    if genislik is None or yukseklik is None:
        raise ValueError(f"IHDR yok: {yol}")
    ham = zlib.decompress(sikistirilmis)
    beklenen = yukseklik * (1 + genislik)
    if len(ham) != beklenen:
        raise ValueError(f"beklenmeyen PNG boyutu: {yol}")
    satirlar: list[bytes] = []
    for y in range(yukseklik):
        bas = y * (1 + genislik)
        filtre = ham[bas]
        satir = _filtre_coz(filtre, ham[bas + 1 : bas + 1 + genislik], satirlar[-1] if satirlar else None)
        satirlar.append(satir)
    return [list(satir) for satir in satirlar]


def _parca(tur: bytes, icerik: bytes) -> bytes:
    return struct.pack(">I", len(icerik)) + tur + icerik + struct.pack(">I", zlib.crc32(tur + icerik) & 0xFFFFFFFF)


def _filtre_coz(filtre: int, satir: bytes, onceki: bytes | None) -> bytes:
    if filtre == 0:
        return satir
    ust = onceki or bytes(len(satir))
    cikti = bytearray(len(satir))
    for i, deger in enumerate(satir):
        sol = cikti[i - 1] if i else 0
        yukari = ust[i]
        if filtre == 1:
            tahmin = sol
        elif filtre == 2:
            tahmin = yukari
        elif filtre == 3:
            tahmin = (sol + yukari) // 2
        elif filtre == 4:
            yukari_sol = ust[i - 1] if i else 0
            tahmin = _paeth(sol, yukari, yukari_sol)
        else:
            raise ValueError(f"bilinmeyen PNG filtre türü: {filtre}")
        cikti[i] = (deger + tahmin) & 0xFF
    return bytes(cikti)


def _paeth(sol: int, yukari: int, yukari_sol: int) -> int:
    tahmin = sol + yukari - yukari_sol
    sol_fark = abs(tahmin - sol)
    yukari_fark = abs(tahmin - yukari)
    kosegen_fark = abs(tahmin - yukari_sol)
    if sol_fark <= yukari_fark and sol_fark <= kosegen_fark:
        return sol
    if yukari_fark <= kosegen_fark:
        return yukari
    return yukari_sol
