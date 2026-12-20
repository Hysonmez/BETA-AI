"""Optik model, paket sayacı ve hibrit karar: zamansal karşılaştırma.

ÖNEMLİ SINIRLAMA
  Etiket, aynı 1 s pencerenin paket teslim oranından (PDR) üretilir. Gecikmesiz, 1 s pencereli
  bir paket sayacı bu yüzden etiketi tanım gereği %100 doğru verir. Bu bir model başarısı değildir.
  Karşılaştırma ancak sayaç bilgisi gecikirse, kaybolursa ya da henüz oluşmamışsa anlam taşır.
  Bu koşullar burada YAPAY OLARAK SİMÜLE EDİLİR (gerçek deneyde ölçülmedi).

Veri
  * optik_kayit.csv: 10 oturumun 1 s'lik raporları (eğitim verisi, teslim klasöründe yok).
  * PDR dosyası (session_id, timestamp_ns, pdr_pct): etiketlemede kullanılan PDR.
    Verici 10 Hz paket yolladığı için (PDR = rx / (10 Hz × pencere)) pencere başına
    rx ≈ round(PDR / 10) alınır. TX sayacı deneyde ölçülmedi, tahmin edildi.
  * oof_tahminler.csv (ablasyon_optik.py çıktısı): model tahminleri, her örnek kendi oturumu
    eğitimde YOKKEN (LOSO) üretilmiş tahminlerdir. Böylece zamansal analizde veri sızıntısı yoktur.

Zaman
  * Oturumlar kayıt aralarında (>1,5 s boşluk) koşulara bölünür. Sayaç durumu her koşu başında sıfırlanır
    (bu "ilk bağlantı kurulumu" koşuludur). Koşu ve oturum sınırları aşılmaz.
  * t anındaki karar yalnız t ve öncesindeki bilgiyle verilir.

Hibrit kural canlı uygulamadaki src/gemswarm_canli.py RxDenetci sınıfının kendisidir (kopyası değil).

Kullanım:
  python3 zamansal_analiz.py --veri optik_kayit.csv --pdr pdr.csv --oof ../../docs/ablasyon/oof_tahminler.csv \
                             --cikti ../../docs/ablasyon
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "src"))
from gemswarm_canli import RxDenetci  # noqa: E402  (canlı sistemdeki kural)

SINIF = ["HEALTHY", "DEGRADED", "FAILED"]
TX_HZ = 10
BOSLUK_S = 1.5
SEED = 2026


def pdr_sinifi(pdr):
    return np.where(pdr > 80, 0, np.where(pdr >= 30, 1, 2))


def kosular(d):
    """(session_id, başlangıç, bitiş) koşu listesi; zaman boşluğu > BOSLUK_S ise yeni koşu."""
    out = []
    for s, g in d.groupby("session_id", sort=False):
        i = g.index.to_numpy()
        kes = np.where(np.diff(g.timestamp_ns.to_numpy()) / 1e9 > BOSLUK_S)[0] + 1
        for parca in np.split(i, kes):
            out.append((s, parca))
    return out


# ------------------------------------------------------------------ karar yöntemleri (bir koşu için)
def sadece_model(tahmin, sayac_gorunen):
    return tahmin.copy()


def sadece_sayac(tahmin, sayac_gorunen, pencere=2):
    """Yalnız paket sayacı: son `pencere` rapor aralığındaki artıştan PDR kestirimi.

    Sayaç değeri yoksa (henüz oluşmadı / kayıp) son karar korunur; hiç karar yoksa FAILED
    (bilgi yokken kanal kullanılabilir sayılmaz).
    """
    out, gecmis, son = np.full(len(tahmin), 2), [], None
    for t, rx in enumerate(sayac_gorunen):
        if rx is not None:
            gecmis.append(rx)
        if rx is not None and len(gecmis) > pencere:
            d = gecmis[-1] - gecmis[-1 - pencere]
            son = int(pdr_sinifi(np.array([100.0 * d / (TX_HZ * pencere)]))[0])
        out[t] = son if son is not None else 2
    return out


class OncekiRxDenetci(RxDenetci):
    """KARŞILAŞTIRMA İÇİN: v3'e kadar canlıda kullanılan kural (artık kullanılmıyor).
    FAILED → DEGRADED için 2 s'de 2 paket yeterliydi ve sayaç hiç artmadıysa denetim devreye girmiyordu."""
    AKIYOR = 2

    def denetle(self, s, rx):
        s = dict(s, ham=s["durum"], rx_denetim="")
        if rx is None:
            return s, ""
        rx = int(rx)
        self.gecmis.append(rx)
        if self.ilk is None:
            self.ilk = rx
        self.aktif = self.aktif or rx != self.ilk
        if not self.aktif or len(self.gecmis) <= self.PENCERE:
            return s, ""
        d = self.gecmis[-1] - self.gecmis[0]
        if d < 0:
            d = self.gecmis[-1]
        if s["ham"] in ("HEALTHY", "DEGRADED") and d == 0:
            s.update(durum="FAILED")
        elif s["ham"] == "FAILED" and d >= self.AKIYOR:
            s.update(durum="DEGRADED")
        return s, ""


def hibrit(tahmin, sayac_gorunen, sinif=RxDenetci):
    """Model + canlı RxDenetci kuralı (src/gemswarm_canli.py)."""
    den, out = sinif(), np.empty(len(tahmin), dtype=int)
    for t, (p, rx) in enumerate(zip(tahmin, sayac_gorunen)):
        s, _ = den.denetle({"durum": SINIF[p], "optik_uygun": p != 2}, rx)
        out[t] = SINIF.index(s["durum"])
    return out


# ------------------------------------------------------------------ sayaç senaryoları (SİMÜLASYON)
def sayac_dizisi(rx_kum, senaryo, rng):
    n = len(rx_kum)
    tur = senaryo["tur"]
    if tur == "ideal":
        return [int(v) for v in rx_kum]
    if tur == "gecikme":
        k = senaryo["s"]
        return [int(rx_kum[t - k]) if t >= k else None for t in range(n)]
    if tur == "kayip":                                  # patlamalı kayıp: ortalama süre `sure` s
        oran, sure = senaryo["oran"], senaryo["sure"]
        p_bas = oran / (sure * (1 - oran) + 1e-9)       # durağan kayıp oranı ≈ oran
        kayip, out = False, []
        for t in range(n):
            kayip = (rng.random() > 1 / sure) if kayip else (rng.random() < p_bas)
            out.append(None if kayip else int(rx_kum[t]))
        return out
    raise ValueError(tur)


SENARYOLAR = [
    {"ad": "ideal (gecikmesiz, kayıpsız)", "tur": "ideal"},
    {"ad": "sayaç 1 s gecikmeli", "tur": "gecikme", "s": 1},
    {"ad": "sayaç 2 s gecikmeli", "tur": "gecikme", "s": 2},
    {"ad": "sayaç 3 s gecikmeli", "tur": "gecikme", "s": 3},
    {"ad": "sayaç %10 kayıp (ort. 5 s patlama)", "tur": "kayip", "oran": 0.10, "sure": 5},
    {"ad": "sayaç %30 kayıp (ort. 5 s patlama)", "tur": "kayip", "oran": 0.30, "sure": 5},
]


# ------------------------------------------------------------------ metrikler
def gecis_gecikmeleri(y, p):
    """Koşu içindeki gerçek geçişler: kullanılabilir (H/D) → FAILED ve FAILED → kullanılabilir.

    Gecikme: geçişten sonra kararın yeni duruma (kullanılabilir/kullanılamaz) ilk ulaştığı saniye.
    Yeni durum koşu bitmeden ya da gerçek durum yeniden değişmeden yakalanmazsa 'kaçırıldı'.
    """
    yu, pu = y != 2, p != 2
    res = {"kopma": [], "donus": []}
    for t in range(1, len(y)):
        if yu[t] == yu[t - 1]:
            continue
        tur = "kopma" if not yu[t] else "donus"
        gec = None
        for k in range(t, len(y)):
            if yu[k] != yu[t]:
                break
            if pu[k] == yu[t]:
                gec = k - t
                break
        res[tur].append(gec)
    return res


def ozetle(y, p, ilk_mask, gec, toplam_s, gercek_degisim, kosu_sayisi):
    f = y == 2
    degisim = sum(int((np.diff(pp) != 0).sum()) for pp in p["parcalar"])
    def g_ozet(liste):
        bulunan = [v for v in liste if v is not None]
        return {"n": len(liste), "kacirilan": len(liste) - len(bulunan),
                "ort_s": float(np.mean(bulunan)) if bulunan else None,
                "medyan_s": float(np.median(bulunan)) if bulunan else None}
    P = p["tum"]
    return {
        "macro_f1": float(f1_score(y, P, average="macro", labels=[0, 1, 2], zero_division=0)),
        "accuracy": float(accuracy_score(y, P)),
        "yanlis_saglikli_FAILED_iken_HEALTHY": float(((P == 0) & f).sum() / f.sum()),
        "yanlis_kullanilabilir_FAILED_iken_H_veya_D": float(((P != 2) & f).sum() / f.sum()),
        "gereksiz_kapatma_kullanilabilirken_FAILED": float(((P == 2) & ~f).sum() / (~f).sum()),
        "ilk_3s_accuracy": float(accuracy_score(y[ilk_mask], P[ilk_mask])),
        "kopma_algilama": g_ozet(gec["kopma"]),
        "donus_algilama": g_ozet(gec["donus"]),
        "durum_degisimi_100s": 100.0 * degisim / toplam_s,
        "gercek_durum_degisimi_100s": 100.0 * gercek_degisim / toplam_s,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", type=Path, required=True)
    ap.add_argument("--pdr", type=Path, required=True)
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--tekrar", type=int, default=20, help="kayıp senaryolarında rastgele tekrar sayısı")
    a = ap.parse_args()

    d = pd.read_csv(a.veri)
    pdr = pd.read_csv(a.pdr)[["session_id", "timestamp_ns", "pdr_pct"]]
    d = d.merge(pdr, on=["session_id", "timestamp_ns"], how="left", validate="one_to_one")
    assert d.pdr_pct.notna().all(), "PDR eşleşmeyen satır var"
    assert (pdr_sinifi(d.pdr_pct.to_numpy()) == d.gercek_sinif.to_numpy()).all(), "etiket PDR kuralıyla uyuşmuyor"
    oof = pd.read_csv(a.oof)
    assert (oof.session_id.to_numpy() == d.session_id.to_numpy()).all()
    assert (oof.timestamp_ns.to_numpy() == d.timestamp_ns.to_numpy()).all()
    adlar = json.loads((a.oof.parent / "ozet.json").read_text(encoding="utf-8"))["oof_sutunlari"]
    ters = {v: k for k, v in adlar.items()}
    modeller = {"Model (RF, 8 özellik)": oof[ters["RF: 8 özellik (teslim modeli)"]].to_numpy(),
                "Eşik (std)": oof[ters["Eşik: standart sapma (std)"]].to_numpy()}

    y_all = d.gercek_sinif.to_numpy()
    rx_inc = np.rint(d.pdr_pct.to_numpy() / 10).astype(int)
    parcalar = kosular(d)
    toplam_s = len(d)
    gercek_degisim = sum(int((np.diff(y_all[i]) != 0).sum()) for _, i in parcalar)
    ilk = np.zeros(len(d), bool)
    for _, i in parcalar:
        ilk[i[:3]] = True

    yontemler = [("Yalnız model", "Model (RF, 8 özellik)", sadece_model),
                 ("Yalnız eşik (std)", "Eşik (std)", sadece_model),
                 ("Yalnız sayaç (2 s pencere)", None, sadece_sayac),
                 ("Hibrit: güncel canlı kural (6 paket sınırı, iki yönlü)", "Model (RF, 8 özellik)", hibrit),
                 ("Hibrit: önceki canlı kural (2 paket, v3)", "Model (RF, 8 özellik)",
                  lambda t, g: hibrit(t, g, OncekiRxDenetci))]
    satirlar = []
    rng = np.random.default_rng(SEED)
    for sen in SENARYOLAR:
        tekrar = a.tekrar if sen["tur"] == "kayip" else 1
        for ad, mkey, fn in yontemler:
            birikim = []
            for r in range(tekrar):
                tum = np.empty(len(d), int)
                parca_p, gec = [], {"kopma": [], "donus": []}
                for _, i in parcalar:
                    gor = sayac_dizisi(np.cumsum(rx_inc[i]), sen, rng)
                    tah = modeller[mkey][i] if mkey else np.zeros(len(i), int)
                    p = fn(tah, gor)
                    tum[i] = p
                    parca_p.append(p)
                    gg = gecis_gecikmeleri(y_all[i], p)
                    gec["kopma"] += gg["kopma"]
                    gec["donus"] += gg["donus"]
                birikim.append(ozetle(y_all, {"tum": tum, "parcalar": parca_p}, ilk, gec, toplam_s,
                                      gercek_degisim, len(parcalar)))
            # tekrarların ortalaması (sayısal alanlar)
            def ort(anahtar, alt=None):
                v = [b[anahtar][alt] if alt else b[anahtar] for b in birikim]
                v = [x for x in v if x is not None]
                return float(np.mean(v)) if v else None
            satirlar.append({
                "senaryo": sen["ad"], "simulasyon": sen["tur"] != "ideal", "yontem": ad, "tekrar": tekrar,
                "macro_f1": ort("macro_f1"), "accuracy": ort("accuracy"),
                "FAILED_iken_HEALTHY": ort("yanlis_saglikli_FAILED_iken_HEALTHY"),
                "FAILED_iken_kullanilabilir": ort("yanlis_kullanilabilir_FAILED_iken_H_veya_D"),
                "kullanilabilirken_FAILED": ort("gereksiz_kapatma_kullanilabilirken_FAILED"),
                "ilk_3s_accuracy": ort("ilk_3s_accuracy"),
                "kopma_sayisi": birikim[0]["kopma_algilama"]["n"],
                "kopma_kacirilan": ort("kopma_algilama", "kacirilan"),
                "kopma_algilama_ort_s": ort("kopma_algilama", "ort_s"),
                "donus_sayisi": birikim[0]["donus_algilama"]["n"],
                "donus_kacirilan": ort("donus_algilama", "kacirilan"),
                "donus_algilama_ort_s": ort("donus_algilama", "ort_s"),
                "durum_degisimi_100s": ort("durum_degisimi_100s"),
                "gercek_durum_degisimi_100s": birikim[0]["gercek_durum_degisimi_100s"],
            })
        print(f"[{sen['ad']}] tamam", flush=True)

    # Döngüsellik gösterimi: 1 s pencereli gecikmesiz sayaç = etiketin tanımı
    tanim = (pdr_sinifi(100.0 * rx_inc / TX_HZ) == y_all).mean()

    df = pd.DataFrame(satirlar)
    df.to_csv(a.cikti / "zamansal_sonuclar.csv", index=False, float_format="%.4f")
    (a.cikti / "zamansal_ozet.json").write_text(json.dumps({
        "uyari": "Gecikme ve kayıp senaryoları SİMÜLASYONDUR. Etiket aynı pencerenin PDR'ından üretildiği için "
                 "gecikmesiz 1 s sayaç etiketi tanım gereği verir; bu bir başarı ölçüsü değildir.",
        "sayac_1s_gecikmesiz_etiket_uyumu": float(tanim),
        "kosu_sayisi": len(parcalar), "toplam_saniye": int(toplam_s),
        "tx_hizi_hz": TX_HZ, "tekrar": a.tekrar, "seed": SEED,
        "sonuclar": satirlar}, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(f"1 s gecikmesiz sayaç ↔ etiket uyumu: {tanim:.4f} (tanım gereği)")
    print(df[["senaryo", "yontem", "macro_f1", "FAILED_iken_kullanilabilir", "kullanilabilirken_FAILED",
              "ilk_3s_accuracy", "kopma_sayisi", "kopma_algilama_ort_s", "kopma_kacirilan", "donus_sayisi", "donus_kacirilan", "donus_algilama_ort_s",
              "durum_degisimi_100s"]].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
