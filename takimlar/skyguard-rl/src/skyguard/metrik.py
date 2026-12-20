"""Nesne tespiti metrikleri: COCO usulü 101 noktalı AP, mAP@0.5 ve mAP@0.5:0.95.

pycocotools ile aynı mantık: tahminler skora göre sıralanır, her IoU eşiğinde
her gerçek kutu en fazla bir tahminle eşleşir, kesinlik eğrisi monoton hale getirilip
0..1 arasında 101 geri çağırma noktasında örneklenir.
"""

from __future__ import annotations

import numpy as np

IOU_ESIKLERI = np.linspace(0.5, 0.95, 10)


def kutu_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (aa[:, None] + ab[None, :] - kes + 1e-9)


def _ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """pycocotools ile aynı: 101 geri çağırma noktasında, o noktadan büyük geri çağırmalardaki
    en yüksek kesinliğin ortalaması."""
    zarf = np.flip(np.maximum.accumulate(np.flip(precision)))
    noktalar = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, noktalar, side="left")
    q = np.where(idx < len(zarf), zarf[np.minimum(idx, len(zarf) - 1)], 0.0)
    return float(q.mean())


class TespitDegerlendirici:
    def __init__(self, sinif_sayisi: int):
        self.nc = sinif_sayisi
        self.dogru: list[np.ndarray] = []  # (P, 10) bool
        self.skor: list[np.ndarray] = []
        self.tahmin_sinif: list[np.ndarray] = []
        self.gercek_sinif: list[np.ndarray] = []

    def ekle(self, tahmin_kutu: np.ndarray, tahmin_skor: np.ndarray, tahmin_sinif: np.ndarray,
             gercek_kutu: np.ndarray, gercek_sinif: np.ndarray) -> None:
        p = len(tahmin_kutu)
        dogru = np.zeros((p, len(IOU_ESIKLERI)), dtype=bool)
        if p and len(gercek_kutu):
            iou = kutu_iou(gercek_kutu, tahmin_kutu)  # (G, P)
            ayni = gercek_sinif[:, None] == tahmin_sinif[None, :]
            for j, esik in enumerate(IOU_ESIKLERI):
                g, t = np.nonzero((iou >= esik) & ayni)
                if len(g) == 0:
                    continue
                eslesme = np.stack([g, t, iou[g, t]], axis=1)
                eslesme = eslesme[eslesme[:, 2].argsort()[::-1]]
                eslesme = eslesme[np.unique(eslesme[:, 1], return_index=True)[1]]
                eslesme = eslesme[eslesme[:, 2].argsort()[::-1]]
                eslesme = eslesme[np.unique(eslesme[:, 0], return_index=True)[1]]
                dogru[eslesme[:, 1].astype(int), j] = True
        self.dogru.append(dogru)
        self.skor.append(np.asarray(tahmin_skor, dtype=np.float32))
        self.tahmin_sinif.append(np.asarray(tahmin_sinif, dtype=np.int64))
        self.gercek_sinif.append(np.asarray(gercek_sinif, dtype=np.int64))

    def hesapla(self, skor_esigi: float = 0.25) -> dict:
        dogru = np.concatenate(self.dogru) if self.dogru else np.zeros((0, 10), bool)
        skor = np.concatenate(self.skor) if self.skor else np.zeros(0)
        tsinif = np.concatenate(self.tahmin_sinif) if self.tahmin_sinif else np.zeros(0, int)
        gsinif = np.concatenate(self.gercek_sinif) if self.gercek_sinif else np.zeros(0, int)
        sira = np.argsort(-skor, kind="stable")
        dogru, skor, tsinif = dogru[sira], skor[sira], tsinif[sira]

        ap = np.full((self.nc, len(IOU_ESIKLERI)), np.nan)
        p_sinif, r_sinif = np.full(self.nc, np.nan), np.full(self.nc, np.nan)
        for c in range(self.nc):
            n_g = int((gsinif == c).sum())
            m = tsinif == c
            if n_g == 0:
                continue
            tp = np.cumsum(dogru[m], axis=0).astype(np.float64)
            fp = np.cumsum(~dogru[m], axis=0).astype(np.float64)
            for j in range(len(IOU_ESIKLERI)):
                if m.sum() == 0:
                    ap[c, j] = 0.0
                    continue
                rec = tp[:, j] / n_g
                pre = tp[:, j] / np.maximum(tp[:, j] + fp[:, j], 1e-9)
                ap[c, j] = _ap(rec, pre)
            # skor eşiğindeki kesinlik/geri çağırma (IoU 0.5)
            mm = m & (skor >= skor_esigi)
            tp50 = int(dogru[mm, 0].sum())
            p_sinif[c] = tp50 / max(int(mm.sum()), 1)
            r_sinif[c] = tp50 / n_g

        gecerli = ~np.isnan(ap[:, 0])
        return {
            "map50": float(np.nanmean(ap[:, 0])) if gecerli.any() else 0.0,
            "map50_95": float(np.nanmean(ap[gecerli])) if gecerli.any() else 0.0,
            "ap50_sinif": [None if np.isnan(v) else float(v) for v in ap[:, 0]],
            "precision": float(np.nanmean(p_sinif)) if gecerli.any() else 0.0,
            "recall": float(np.nanmean(r_sinif)) if gecerli.any() else 0.0,
            "gercek_kutu_sayisi": [int((gsinif == c).sum()) for c in range(self.nc)],
        }
