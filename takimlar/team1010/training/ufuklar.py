"""DEVAM sonrasında doğrudan 30 çıkış, ayrı kalibrasyon ve ortak ölçüm."""

from collections import Counter
import json
from math import ceil

import numpy as np

from src.izleme import Olcum, paket_oku, sabitle
from src.tahmin import basitler
from training.deney import BASIT, egit, gruplar


def kestirimler(paket, gecmisler):
    return [sabitle([Olcum(i, *cift) for i, cift in enumerate(g)], paket) for g in gecmisler]


def yaricap(gercek, tahmin):
    n = len(gercek)
    k = ceil(0.9 * (n + 1))
    if k > n:
        raise ValueError("Deneysel %90 aralık için kalibrasyon sayısı yetersiz.")
    return np.sort(np.abs(gercek - tahmin), axis=0)[k - 1].tolist()


def tam_egit(e, kal, d, ilk, model30, dosya):
    if ilk["karar"] != "DEVAM":
        raise ValueError("İlk kıyas geçilemedi.")
    aile = ilk["secim"]
    modeller, masaustu = [], []
    for h in range(1, 31):
        model, ongoru = egit(aile, e, d, h)
        modeller.append(model)
        masaustu.append(ongoru)
    if modeller[-1] != model30:
        raise ValueError("+30 modeli ilk karardakiyle farklı.")
    paket = {
        "surum": 1, "aile": aile, "yuksek": ilk["esik"],
        "min": e.x.min(axis=0).tolist(), "max": e.x.max(axis=0).tolist(),
        "yayilim99": np.quantile(e.x[:, [9, 19]], 0.99, axis=0).tolist(),
        "yari_genislik": [0.0] * 30, "modeller": modeller,
    }
    ongoru = np.array([s.egri for s in kestirimler(paket, kal.gecmis)])
    paket["yari_genislik"] = yaricap(kal.hedef, ongoru)
    dosya.write_bytes((json.dumps(paket, allow_nan=False, separators=(",", ":")) + "\n").encode())
    # Ölçümü her zaman serileştirilip tekrar açılmış sürümle yap.
    paket = paket_oku(dosya)
    sabitler = kestirimler(paket, d.gecmis)
    fark = np.abs(np.array([s.egri for s in sabitler]) - np.array(masaustu).T)
    if not np.isfinite(fark).all() or fark.max() > 1e-10:
        raise ValueError("Masaüstü ve CPU çıktıları uyuşmuyor.")
    return {"kalibrasyon": kal.sayac, "azami_aktarim_farki": float(fark.max()),
            "yari_genislik": paket["yari_genislik"], **degerlendir(d, sabitler, paket)}


def degerlendir(d, sabitler, paket):
    """Tüm pencereler puanlanır. Tek bir eksik tahmin de varsa ölçüm iptal edilir."""
    sayac = d.sayac
    if len(sabitler) != sayac["aday"] or len(sabitler) != len(d.hedef):
        raise ValueError(f"Aday={sayac['aday']}, tahmin={len(sabitler)}. Eksik pencere var.")
    gercek = d.hedef
    aile = paket["aile"]
    model = np.array([s.egri for s in sabitler])
    aralik = np.array([s.araliklar for s in sabitler])
    alt, ust = aralik[:, :, 0], aralik[:, :, 1]
    kapsama = (alt <= gercek) & (gercek <= ust)
    genislik = ust - alt
    basit = [[basitler(g, h) for h in range(1, 31)] for g in d.gecmis]
    tum = {k: np.array([[b[k] for b in pencere] for pencere in basit]) for k in BASIT}
    tum[aile] = model
    hata = {k: np.abs(v - gercek) for k, v in tum.items()}
    ufuklar = []
    for i in range(30):
        mae = {k: float(v[:, i].mean()) for k, v in hata.items()}
        en_iyi = min(BASIT, key=mae.get)
        ufuklar.append({"saniye": i + 1, "mae": mae, "en_iyi_basit": en_iyi,
                        "p95": float(np.quantile(hata[aile][:, i], 0.95)),
                        "kapsama": float(kapsama[:, i].mean()),
                        "genislik": float(genislik[:, i].mean())})
    return {
        "pencere": sayac, "vazgecilen": sayac["aday"] - len(sabitler),
        "uyarilar": dict(Counter(u for s in sabitler for u in s.uyarilar)),
        "sonuclar": gruplar(d, {k: v[:, -1] for k, v in tum.items()}, paket["yuksek"]),
        "tum_mae": {k: float(v.mean()) for k, v in hata.items()},
        "nokta_kapsama": float(kapsama.mean()), "ortalama_genislik": float(genislik.mean()),
        "egri_kapsama": float(kapsama.all(axis=1).mean()),
        "basit_ustun_sn": [u["saniye"] for u in ufuklar if u["mae"][u["en_iyi_basit"]] < u["mae"][aile]],
        "ufuklar": ufuklar,
    }
