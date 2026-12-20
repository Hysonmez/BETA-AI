"""Aday seçiciyi eğitir ve kart için numpy dizilerine aktarır (model/secici/secici.npz).

Veri: secici_veri.py'nin çıkardığı adaylar (kart hattının kendi koduyla). Etiket: aday doğru
kutuyla IoU >= 0.5 ise 1.

Ölçüm video bazlı 5 katlı çapraz doğrulamayla yapılır (bir videonun adayları ya eğitimde ya
ölçümde). Modülün gerçekte karar verdiği durum ölçülür: takipçi kutusu DOĞRULANAMAYAN çağrılar.
  kurtarma oranı : takipçi hedefi kaybetmişken (takipçi IoU < 0.1) seçicinin doğru adayı seçtiği çağrılar
  bozma oranı    : takipçi hedefin üzerindeyken (takipçi IoU >= 0.5) seçicinin yanlış adaya geçtiği çağrılar
Kabul eşiği R, kurtarılan çağrı sayısı eksi iki kat bozulan çağrı sayısını en büyük yapan değer
olarak, yalnız çapraz doğrulama tahminlerinden seçilir.

Kullanım:
  python secici_egit.py --veri adaylar.npz --cikis ../model/secici/secici.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))
from secici_disa_aktar import disa_aktar  # noqa: E402
sys.path.insert(0, str(BURASI.parent / "src"))
from kurtarma import OLCULER, YERINDE  # noqa: E402

KAT = 5


def model_kur():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.15, random_state=0)


def cagri_ozeti(v, t, tk_iou, iou_gt, p, dog, esikler, iou_tk):
    """Doğrulanamayan her modül çağrısında seçicinin en iyi adayı: kurtarma ve bozma oranları ve
    geçişlerin IoU kazancı. Takipçi kutusuyla YERINDE'den fazla örtüşen adaya geçilmez (kurtarma.py)."""
    anahtar = v * 100000 + t
    sira = np.lexsort((-p, anahtar))
    anahtar, p, iou_gt, tk_iou, dog, iou_tk = (anahtar[sira], p[sira], iou_gt[sira], tk_iou[sira],
                                               dog[sira], iou_tk[sira])
    ilk = np.r_[True, anahtar[1:] != anahtar[:-1]]
    p, iou_gt, tk_iou, dog, iou_tk = p[ilk], iou_gt[ilk], tk_iou[ilk], dog[ilk], iou_tk[ilk]
    secim = ~dog & (iou_tk < YERINDE)
    kayip = secim & (tk_iou < 0.1)
    yerinde = secim & (tk_iou >= 0.5)
    hedef_var = (iou_gt >= 0.5)
    sonuc = []
    for r in esikler:
        kabul = p >= r
        kurtar = float(np.mean(kabul[kayip] & hedef_var[kayip])) if kayip.any() else 0.0
        boz = float(np.mean(kabul[yerinde] & ~hedef_var[yerinde])) if yerinde.any() else 0.0
        fark = (iou_gt - tk_iou)[secim & kabul]
        # geçişlerin IoU kazancı; kötüleşme iki kat sayılır (bozulan iz geri beslemeyle sürer)
        kazanc = float(np.clip(fark, 0, None).sum() - 2 * np.clip(-fark, 0, None).sum())
        sonuc.append((float(r), kurtar, boz, int(kayip.sum()), int(yerinde.sum()), kazanc, len(fark)))
    return sonuc


def yerinde_tablosu(v, t, tk_iou, iou_gt, p, dog, iou_tk, R=0.2):
    """YERINDE eşiğinin dayanağı: seçilen adayın takipçi kutusuyla örtüşmesine göre geçişin IoU etkisi."""
    anahtar = v * 100000 + t
    sira = np.lexsort((-p, anahtar))
    anahtar, p, iou_gt, tk_iou, dog, iou_tk = (anahtar[sira], p[sira], iou_gt[sira], tk_iou[sira],
                                               dog[sira], iou_tk[sira])
    ilk = np.r_[True, anahtar[1:] != anahtar[:-1]]
    p, iou_gt, tk_iou, dog, iou_tk = p[ilk], iou_gt[ilk], tk_iou[ilk], dog[ilk], iou_tk[ilk]
    sec = ~dog & (p >= R)
    print("seçilen adayın takipçiyle örtüşmesine göre geçiş etkisi (R=%.2f, çapraz doğrulama):" % R)
    for a, b in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)):
        m = sec & (iou_tk >= a) & (iou_tk < b)
        if m.any():
            fark = iou_gt[m] - tk_iou[m]
            print("  örtüşme %.1f-%.1f: %5d geçiş, ortalama IoU etkisi %+.3f, iyileşen %.2f, kötüleşen %.2f" % (
                a, b, m.sum(), fark.mean(), (fark > 0.05).mean(), (fark < -0.05).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--R", type=float, default=None,
                    help="kabul eşiğini zorla (hat_ayar.py'nin uçtan uca seçtiği değer); verilmezse çağrı ölçüsünden")
    ap.add_argument("--kutu-en-az", type=float, default=0.35, help="geri besleme için en az tespit güveni")
    ap.add_argument("--dislanan", default=None,
                    help="bu videolar eğitime girmez (hat_ayar.py'nin ayar videoları: her 4. video)")
    a = ap.parse_args()

    d = np.load(a.veri, allow_pickle=False)
    veri, sutun = d["veri"], list(d["sutunlar"])
    if a.dislanan == "ayar":
        adlar = [str(x) for x in d["videolar"]]
        ayar = set(sorted(adlar)[::4])
        tut = np.array([adlar[int(i)] not in ayar for i in veri[:, sutun.index("video")]])
        veri = veri[tut]
        print("ayar videoları dışarıda: %d video, %d aday kaldı" % (len(adlar) - len(ayar), len(veri)))
    v = veri[:, sutun.index("video")].astype(int)
    t = veri[:, sutun.index("t")].astype(int)
    dog = veri[:, sutun.index("dogrulandi")] > 0
    iou_gt = veri[:, sutun.index("iou_gt")]
    tk_iou = veri[:, sutun.index("tk_iou")]
    X = veri[:, 5:]
    y = (iou_gt >= 0.5).astype(int)
    print("%d aday, %d video, olumlu oran %.3f, doğrulanamayan çağrıdaki aday %d" % (
        len(y), len(np.unique(v)), y.mean(), int((~dog).sum())))

    # video bazlı katlar
    videolar = np.unique(v)
    rng = np.random.RandomState(0)
    rng.shuffle(videolar)
    kat_no = {vid: i % KAT for i, vid in enumerate(videolar)}
    k = np.array([kat_no[x] for x in v])
    p = np.zeros(len(y))
    for i in range(KAT):
        m = model_kur().fit(X[k != i], y[k != i])
        p[k == i] = m.predict_proba(X[k == i])[:, 1]
    auc_hepsi = roc_auc_score(y, p)
    auc_secim = roc_auc_score(y[~dog], p[~dog]) if len(np.unique(y[~dog])) > 1 else float("nan")
    esikler = np.round(np.arange(0.05, 0.96, 0.05), 2)
    ozet = cagri_ozeti(v, t, tk_iou, iou_gt, p, dog, esikler, X[:, OLCULER.index("iou_tk")])
    print("çapraz doğrulama ROC-AUC: tüm adaylar %.3f, doğrulanamayan çağrılar %.3f" % (auc_hepsi, auc_secim))
    print("   R   kurtarma  bozma   geçiş   IoU kazancı  (kayıp çağrı %d, yerinde-doğrulanamayan %d)" % (
        ozet[0][3], ozet[0][4]))
    for r, ku, bo, _, _, kz, n in ozet:
        print("  %.2f   %.3f    %.3f   %5d   %+8.1f" % (r, ku, bo, n, kz))
    yerinde_tablosu(v, t, tk_iou, iou_gt, p, dog, X[:, OLCULER.index("iou_tk")])
    en_iyi = max(ozet, key=lambda s: s[5])
    print("çağrı ölçüsüne göre R = %.2f (geçişlerin IoU kazancı en büyük, kötüleşme 2 kat sayılır)" % en_iyi[0])
    if a.R is not None:
        en_iyi = (a.R,) + tuple(en_iyi[1:])
        print("kullanılan R = %.2f (hat_ayar.py, uçtan uca)" % a.R)

    son = model_kur().fit(X, y)
    Path(a.cikis).parent.mkdir(parents=True, exist_ok=True)
    disa_aktar(son, a.cikis, X[rng.choice(len(X), min(5000, len(X)), replace=False)], R=en_iyi[0],
               kutu_en_az=a.kutu_en_az, yerinde=YERINDE)
    rapor = {"aday": int(len(y)), "video": int(len(videolar)), "roc_auc_cv": round(auc_hepsi, 4),
             "roc_auc_cv_dogrulanamayan": round(auc_secim, 4), "R": en_iyi[0],
             "esik_tablosu": [dict(R=r, kurtarma=round(ku, 4), bozma=round(bo, 4), gecis=n, iou_kazanci=round(kz, 1))
                              for r, ku, bo, _, _, kz, n in ozet]}
    Path(a.cikis).with_suffix(".json").write_text(json.dumps(rapor, indent=1, ensure_ascii=False))
    print("kaydedildi:", a.cikis)


if __name__ == "__main__":
    main()
