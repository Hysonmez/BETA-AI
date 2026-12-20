"""Poz yardımcıları: kuaterniyon <-> dönme matrisi, 4x4 dönüşümler, TUM biçimli dosyalar.

TUM biçimi: her satır `zaman tx ty tz qx qy qz qw`, # ile başlayan satırlar yorumdur.
Poz T, kamera koordinatlarındaki bir noktayı dünya koordinatlarına taşır (T_dunya_kamera).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def kuaterniyondan_matris(q: np.ndarray) -> np.ndarray:
    """(..., 4) [qx, qy, qz, qw] kuaterniyon(lar)dan (..., 3, 3) dönme matris(ler)i."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matristen_kuaterniyon(r: np.ndarray) -> np.ndarray:
    """3x3 dönme matrisinden [qx, qy, qz, qw] (qw >= 0)."""
    r = np.asarray(r, dtype=np.float64)
    iz = np.trace(r)
    if iz > 0:
        s = 2.0 * np.sqrt(iz + 1.0)
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0, 0.0, 0.0, (r[k, j] - r[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (r[j, i] + r[i, j]) / s
        q[k] = (r[k, i] + r[i, k]) / s
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def poz_matrisi(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """R (3x3) ve t (3,) ile 4x4 dönüşüm matrisi."""
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = np.ravel(t)
    return T


def tum_oku(yol: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """TUM biçimli poz dosyasını okur: (zamanlar (N,), pozlar (N, 7) [tx ty tz qx qy qz qw])."""
    satirlar = []
    for satir in Path(yol).read_text(encoding="utf-8").splitlines():
        satir = satir.strip().replace(",", " ")
        if satir and not satir.startswith("#"):
            satirlar.append([float(v) for v in satir.split()[:8]])
    if not satirlar:
        return np.zeros(0), np.zeros((0, 7))
    veri = np.array(satirlar, dtype=np.float64)
    if veri.shape[1] != 8:
        raise ValueError(f"{yol}: TUM satırı 8 sütun içermeli, {veri.shape[1]} bulundu")
    sira = np.argsort(veri[:, 0], kind="stable")
    return veri[sira, 0], veri[sira, 1:]


def tum_yaz(yol: Path | str, zamanlar: np.ndarray, matrisler: np.ndarray) -> None:
    """4x4 poz matrislerini TUM biçiminde yazar."""
    satirlar = ["# zaman tx ty tz qx qy qz qw"]
    for zaman, T in zip(zamanlar, matrisler):
        q = matristen_kuaterniyon(T[:3, :3])
        satirlar.append(f"{zaman:.6f} " + " ".join(f"{v:.6f}" for v in (*T[:3, 3], *q)))
    Path(yol).write_text("\n".join(satirlar) + "\n", encoding="utf-8")
