"""Kesintisiz kart kaydında canlı demonun karar mantığıyla yanlış alarm sayımı.

Canlı demo (canli.py) her 0.5 s'de son 30 s'yi modelden geçirir ve canli.Serit ile olay açar. Burada aynı şey
kaydedilmiş bir akış üzerinde beklemeden yapılır. Kayıtta deprem olmadığı için açılan her olay yanlış alarmdır.
Test setindeki pencere bazlı ölçümü tamamlar: kayan pencerede aynı gürültü pek çok kez modelden geçer.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import ayarlar, onislem
from .calistirici import Calistirici
from .canli import Serit

BOSLUK_SN = 0.1


def kayit_tara(yol: str, calistirici: Calistirici, adim: float, p_esik: float, s_esik: float,
               kaydirma: float = 0.0, canli_tohum: int | None = None) -> dict:
    """Kaydı canlı demonun karar mantığıyla tarar.

    kaydirma: ilk adımın kayıt başına göre ek gecikmesi (s).
    canli_tohum: verilirse adımlar canlı demonun 18.12.2026 öğlene kadarki zamanlamasıyla atılır: önceki adımdan
    0.5 s sonra gelen ilk IMU bloğunda (okuma aralığı 50 ms), pencere son örneğe hizalı. Pencerenin örneklere göre
    hizalaması adımdan adıma değişir. Canlı demo artık sabit ızgarada çalışır (canli.py); bu kip yalnız eski
    davranışı ölçmek için durur. Tohum yoksa resmî tarama: sabit 0.5 s adım.
    """
    rng = np.random.default_rng(canli_tohum) if canli_tohum is not None else None

    def sonraki_an(simdi: float) -> float | None:
        if rng is None:
            return simdi + adim
        j = int(np.searchsorted(t, simdi + adim + rng.uniform(0.0, 0.05)))
        return float(t[j]) if j < len(t) else None

    v = np.load(yol, allow_pickle=False)
    t, x = v["zaman_sn"].astype(np.float64), v["ivme_mg"].astype(np.float64)
    # Kayıt boşlukları (FIFO taşması): boşluğu içeren pencereler atlanır
    bosluklar = t[1:][np.diff(t) > BOSLUK_SN]
    serit = Serit("1", "kayıt")
    gunluk: list = []
    p_maks = []
    simdi = t[0] + ayarlar.PENCERE_SN + kaydirma
    bas_i = 0
    taranan_s = 0.0
    bas = time.perf_counter()
    while simdi is not None and simdi <= t[-1]:
        pencere_bas = simdi - ayarlar.PENCERE_SN + 1 / ayarlar.ORNEKLEME_HZ
        if np.any((bosluklar > pencere_bas - 2) & (bosluklar <= simdi)):
            simdi = sonraki_an(simdi)
            continue
        while t[bas_i] < pencere_bas - 2:
            bas_i += 1
        son_i = int(np.searchsorted(t, simdi, side="right"))
        veri = onislem.yeniden_ornekle(t[bas_i:son_i], x[bas_i:son_i], baslangic_sn=pencere_bas,
                                       ornek_sayisi=ayarlar.PENCERE_ORNEK)
        logit, _ = calistirici.zamanla(onislem.model_girdisi(veri))
        o = onislem.softmax_siniflar(logit)
        p_maks.append(float(o[ayarlar.P_DALGASI].max()))
        serit.guncelle(o, pencere_bas, simdi, p_esik, s_esik, gunluk, None)
        yeni = sonraki_an(simdi)
        taranan_s += (yeni - simdi) if yeni is not None else adim
        simdi = yeni
    # yalnız taranan (boşluksuz) süre
    sure_sa = (len(p_maks) * adim if rng is None else taranan_s) / 3600
    p_maks = np.asarray(p_maks)
    return {
        "kayit": Path(yol).name,
        "kaydirma_s": kaydirma,
        "canli_tohum": canli_tohum,
        "taranan_dk": round(sure_sa * 60, 1),
        "pencere": int(len(p_maks)),
        "olay": len(serit.olaylar),
        "p_olay": sum(o["p"] is not None for o in serit.olaylar),
        "yalniz_s_olay": sum(o["p"] is None for o in serit.olaylar),
        "yanlis_alarm_saat": round(len(serit.olaylar) / sure_sa, 2) if sure_sa > 0 else 0.0,
        "p_olasilik_maks_p50": round(float(np.median(p_maks)), 4),
        "p_olasilik_maks_p99": round(float(np.percentile(p_maks, 99)), 4),
        "olay_anlari_dk": [round(((o["p"] if o["p"] is not None else o["s"]) - t[0]) / 60, 2) for o in serit.olaylar],
        "sure_s": round(time.perf_counter() - bas, 1),
    }
