"""Masaüstü eğitim ve doğrulama. Ölçütler RH yüzde puanı cinsinden."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.tahmin import basitler, cikar, ozellik
from training.veri import bolum

BASIT = ("son", "ortalama10", "trend30")
MODELLER = ("ridge", "agac")


@dataclass
class Kume:
    x: np.ndarray
    son: np.ndarray
    hedef: np.ndarray
    gun: np.ndarray
    gecmis: list
    sayac: dict

    def fark(self, h=30):
        return self.hedef[:, h - 1] - self.son


def yukle(yol, ad):
    sayac = Counter(eksik_saniye=0, aday=0, kullanilan=0)
    return matris(bolum(yol, ad, sayac), sayac, ad == "egitim")


def matris(kayitlar, sayac, egitim=False):
    x, son, hedef, gun, gecmis = [], [], [], [], []
    for tarih, _, g, y in kayitlar:
        x.append(ozellik(g))
        son.append(g[-1][1])
        hedef.append(y)
        if not egitim:
            gun.append(tarih)
            gecmis.append(g)
    if not x:
        raise ValueError("Tam pencere yok.")
    return Kume(np.array(x), np.array(son), np.array(hedef), np.array(gun), gecmis, dict(sayac))


def egit(aile, veri, dogrulama, h=30):
    y = veri.fark(h)
    if aile == "ridge":
        olcek = StandardScaler().fit(veri.x)
        m = Ridge(alpha=100.0).fit(olcek.transform(veri.x), y)
        katsayi = m.coef_ / olcek.scale_
        model = {"sabit": float(m.intercept_ - katsayi @ olcek.mean_), "katsayi": katsayi.tolist()}
        farklar = m.predict(olcek.transform(dogrulama.x))
    elif aile == "agac":
        m = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=96, max_leaf_nodes=15, min_samples_leaf=80,
            learning_rate=0.09, early_stopping=False, random_state=1010,
        ).fit(veri.x, y)
        # scikit-learn yalnız eğitimde; sayısal eşikler ve yapraklar saf JSON'a taşınır.
        agaclar = []
        for (agac,) in m._predictors:
            agaclar.append([
                float(d["value"]) if d["is_leaf"] else
                [int(d["feature_idx"]), float(d["num_threshold"]), int(d["left"]), int(d["right"])]
                for d in agac.nodes
            ])
        model = {"sabit": float(m._baseline_prediction.item()), "agaclar": agaclar}
        farklar = m.predict(dogrulama.x)
    else:
        raise ValueError("Bilinmeyen model.")
    return model, dogrulama.son + farklar


def goreli(basit, model):
    return None if basit == 0 else 100 * (basit - model) / basit


def ozet(gercek, tahminler):
    if len(gercek) == 0:
        return {"n": 0}
    sonuc = {"n": len(gercek)}
    for ad, dizi in tahminler.items():
        if dizi.shape != gercek.shape or not np.isfinite(dizi).all() or not np.isfinite(gercek).all():
            raise ValueError("Eksik/sonlu olmayan tahmin veya hedef.")
        hata = np.abs(dizi - gercek)
        sonuc[ad] = {"mae": float(hata.mean()), "p95": float(np.quantile(hata, 0.95))}
    en_iyi = min(BASIT, key=lambda k: sonuc[k]["mae"])
    sonuc["referans"] = en_iyi
    ref = sonuc[en_iyi]["mae"]
    for ad in tahminler:
        mae = sonuc[ad]["mae"]
        sonuc[ad].update(kazanc=ref - mae, yuzde=goreli(ref, mae))
    return sonuc


def gruplar(d, tahminler, esik):
    maskeler = {"tum": np.ones(len(d.son), dtype=bool)}
    maskeler.update({str(g): d.gun == g for g in np.unique(d.gun)})
    maskeler["yuksek"] = np.abs(d.fark()) >= esik
    return {ad: ozet(d.hedef[maske, -1], {k: v[maske] for k, v in tahminler.items()})
            for ad, maske in maskeler.items()}


def karar(sonuclar):
    tum = sonuclar["tum"]
    secim = min(MODELLER, key=lambda ad: tum[ad]["mae"])
    gunler = [s for ad, s in sonuclar.items() if ad not in ("tum", "yuksek")]
    if len(gunler) != 2:
        return secim, "ÖLÇÜLEMEDİ"
    kazanc = tum[secim]["yuzde"]
    gecti = (kazanc is not None and kazanc >= 10 and
             all(g[secim]["kazanc"] > 0 for g in gunler))
    return secim, "DEVAM" if gecti else "DUR"


def ilk_olcum(e, d):
    esik = float(np.quantile(np.abs(e.fark()), 0.90))
    basit = [basitler(g) for g in d.gecmis]
    tahminler = {k: np.array([b[k] for b in basit]) for k in BASIT}
    modeller, farklar = {}, {}
    for aile in MODELLER:
        model, masaustu = egit(aile, e, d)
        hafif = np.array([cikar(g, [model])[1][0] for g in d.gecmis])
        np.testing.assert_allclose(hafif, masaustu, atol=1e-10, rtol=0)
        farklar[aile] = float(np.max(np.abs(hafif - masaustu)))
        modeller[aile] = model
        tahminler[aile] = hafif
    sonuc = gruplar(d, tahminler, esik)
    secim, durum = karar(sonuc)
    return {"egitim": e.sayac, "dogrulama": d.sayac, "esik": esik, "sonuclar": sonuc,
            "azami_aktarim_farki": farklar, "secim": secim, "karar": durum}, modeller[secim]
