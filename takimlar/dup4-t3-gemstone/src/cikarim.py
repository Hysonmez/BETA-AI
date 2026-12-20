"""Gri görüntüyü kare ya da daire olarak sınıflandıran doğrusal model."""

from __future__ import annotations

import json
import math
from pathlib import Path


def modeli_yukle(yol: Path) -> dict:
    model = json.loads(yol.read_text(encoding="utf-8"))
    gerekli = ("genislik", "yukseklik", "siniflar", "agirlik", "yanli")
    eksik = [alan for alan in gerekli if alan not in model]
    if eksik:
        raise ValueError(f"modelde eksik alan: {', '.join(eksik)}")
    if len(model["siniflar"]) != 2:
        raise ValueError("model iki sınıflı olmalı")
    if len(model["agirlik"]) != model["genislik"] * model["yukseklik"]:
        raise ValueError("ağırlık sayısı görüntü boyutuyla uyuşmuyor")
    return model


def ozellikler(pikseller: list[list[int]], genislik: int, yukseklik: int) -> list[float]:
    if len(pikseller) != yukseklik or any(len(satir) != genislik for satir in pikseller):
        pikseller = _yeniden_boyutla(pikseller, genislik, yukseklik)
    return [deger / 255.0 for satir in pikseller for deger in satir]


def siniflandir(model: dict, pikseller: list[list[int]]) -> tuple[str, float]:
    """İkinci sınıfın olasılığını ve seçilen sınıf adını döndürür."""
    x = ozellikler(pikseller, model["genislik"], model["yukseklik"])
    z = model["yanli"]
    for agirlik, deger in zip(model["agirlik"], x):
        z += agirlik * deger
    olasilik = _sigmoid(z)
    indeks = 1 if olasilik >= 0.5 else 0
    return model["siniflar"][indeks], olasilik


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _yeniden_boyutla(pikseller: list[list[int]], genislik: int, yukseklik: int) -> list[list[int]]:
    kaynak_y = len(pikseller)
    kaynak_x = len(pikseller[0])
    sonuc = []
    for y in range(yukseklik):
        gy = min(kaynak_y - 1, int(y * kaynak_y / yukseklik))
        satir = []
        for x in range(genislik):
            gx = min(kaynak_x - 1, int(x * kaynak_x / genislik))
            satir.append(pikseller[gy][gx])
        sonuc.append(satir)
    return sonuc
