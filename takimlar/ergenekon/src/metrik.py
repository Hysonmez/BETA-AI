"""Nesne tespiti başarım metrikleri: mAP@0.5, mAP@0.5:0.95, kesinlik, duyarlılık.

Ultralytics'in DetectionValidator hesabıyla aynı yöntem (numpy):
  - IoU eşikleri 0.50:0.05:0.95; tahmin-etiket eşleştirmesi IoU sırasına göre birebir
  - AP: kesinlik zarfı üzerinde 101 noktalı (COCO) interpolasyon
  - Kesinlik/duyarlılık: sınıf ortalaması F1'in en yüksek olduğu güven eşiğinde
Böylece kartta hesaplanan değer, modelin eğitim sırasındaki doğrulama metrikleriyle karşılaştırılabilir.
"""
import numpy as np

IOU_ESIKLERI = np.linspace(0.5, 0.95, 10)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def kutu_iou(a, b):
    """a (N, 4), b (M, 4) xyxy -> (N, M) IoU."""
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    kes = np.clip(rb - lt, 0, None).prod(axis=2)
    return kes / (alan_a[:, None] + alan_b[None, :] - kes + 1e-7)


def tahminleri_eslestir(tahmin_sinif, gercek_sinif, iou):
    """Her tahmin için her IoU eşiğinde doğru (TP) olup olmadığı: (n_tahmin, 10) bool."""
    dogru = np.zeros((len(tahmin_sinif), len(IOU_ESIKLERI)), dtype=bool)
    iou = iou * (gercek_sinif[:, None] == tahmin_sinif[None, :])
    for i, esik in enumerate(IOU_ESIKLERI):
        eslesme = np.array(np.nonzero(iou >= esik)).T  # (gerçek, tahmin)
        if eslesme.shape[0]:
            if eslesme.shape[0] > 1:
                eslesme = eslesme[iou[eslesme[:, 0], eslesme[:, 1]].argsort()[::-1]]
                eslesme = eslesme[np.unique(eslesme[:, 1], return_index=True)[1]]
                eslesme = eslesme[np.unique(eslesme[:, 0], return_index=True)[1]]
            dogru[eslesme[:, 1].astype(int), i] = True
    return dogru


def _ap(duyarlilik, kesinlik):
    # Ultralytics 8.4: en yüksek duyarlılıktan sonra kesinlik 0'a düşer (doğrusal interpolasyonla şişmez)
    son = duyarlilik[-1] if len(duyarlilik) else 1.0
    mrec = np.concatenate(([0.0], duyarlilik, [son], [1.0]))
    mpre = np.concatenate(([1.0], kesinlik, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def _yumusat(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


class TespitMetrigi:
    """Görüntü görüntü biriktirir; ozet() ile metrikleri döndürür."""

    def __init__(self, sinif_adlari):
        self.sinif_adlari = list(sinif_adlari)
        self.tp, self.guven, self.tahmin_sinif, self.gercek_sinif = [], [], [], []

    def ekle(self, tahminler, gercekler):
        """tahminler (M, 6) [x1, y1, x2, y2, skor, sınıf]; gercekler (N, 5) [sınıf, x1, y1, x2, y2]."""
        tahminler = np.asarray(tahminler, dtype=np.float64).reshape(-1, 6)
        gercekler = np.asarray(gercekler, dtype=np.float64).reshape(-1, 5)
        self.gercek_sinif.append(gercekler[:, 0])
        if not len(tahminler):
            return
        if len(gercekler):
            dogru = tahminleri_eslestir(tahminler[:, 5], gercekler[:, 0], kutu_iou(gercekler[:, 1:], tahminler[:, :4]))
        else:
            dogru = np.zeros((len(tahminler), len(IOU_ESIKLERI)), dtype=bool)
        self.tp.append(dogru)
        self.guven.append(tahminler[:, 4])
        self.tahmin_sinif.append(tahminler[:, 5])

    def ozet(self):
        gercek_sinif = np.concatenate(self.gercek_sinif) if self.gercek_sinif else np.zeros(0)
        if self.tp:
            tp, guven, tahmin_sinif = (np.concatenate(self.tp), np.concatenate(self.guven),
                                       np.concatenate(self.tahmin_sinif))
        else:
            tp, guven, tahmin_sinif = np.zeros((0, 10), bool), np.zeros(0), np.zeros(0)
        sira = np.argsort(-guven, kind="stable")
        tp, guven, tahmin_sinif = tp[sira], guven[sira], tahmin_sinif[sira]

        siniflar, nt = np.unique(gercek_sinif, return_counts=True)
        x = np.linspace(0, 1, 1000)
        ap = np.zeros((len(siniflar), tp.shape[1]))
        p_egri, r_egri = np.zeros((len(siniflar), 1000)), np.zeros((len(siniflar), 1000))
        for ci, c in enumerate(siniflar):
            i = tahmin_sinif == c
            n_g, n_t = nt[ci], i.sum()
            if n_t == 0 or n_g == 0:
                continue
            fpc, tpc = (1 - tp[i]).cumsum(0), tp[i].cumsum(0)
            duyarlilik = tpc / (n_g + 1e-16)
            kesinlik = tpc / (tpc + fpc)
            r_egri[ci] = np.interp(-x, -guven[i], duyarlilik[:, 0], left=0)
            p_egri[ci] = np.interp(-x, -guven[i], kesinlik[:, 0], left=1)
            for j in range(tp.shape[1]):
                ap[ci, j] = _ap(duyarlilik[:, j], kesinlik[:, j])
        f1 = 2 * p_egri * r_egri / (p_egri + r_egri + 1e-16)
        en_iyi = int(_yumusat(f1.mean(0), 0.1).argmax()) if len(siniflar) else 0
        p, r = p_egri[:, en_iyi], r_egri[:, en_iyi]
        sinif_ap50 = {self.sinif_adlari[int(c)]: float(ap[k, 0]) for k, c in enumerate(siniflar)}
        return {
            "mAP50": float(ap[:, 0].mean()) if len(ap) else 0.0,
            "mAP50_95": float(ap.mean()) if len(ap) else 0.0,
            "kesinlik": float(p.mean()) if len(p) else 0.0,
            "duyarlilik": float(r.mean()) if len(r) else 0.0,
            "en_iyi_guven_esigi": float(x[en_iyi]),
            "sinif_ap50": sinif_ap50,
            "etiket_sayisi": int(len(gercek_sinif)),
        }
