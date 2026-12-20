#!/usr/bin/env python3
"""Canlı akışta tespit gecikmesi ve uyarı süresi: test setinin depremleri, test oturumunun sürekli gürültüsünde.

Pencere bazlı değerlendirme (degerlendir.py) P'nin pencere içindeki yerini ölçer; canlı akışta alarm ise P
geldikten sonra, model P'yi eşiğin üstünde gördüğü ilk adımda verilir. Bu araç canlı demonun kodunu (canli.Serit,
canli.Enjeksiyon, 0.5 s adım) kullanarak şunları ölçer:

- tespit gecikmesi: P alarmının verildiği an - gerçek P varışı;
- canlı uyarı süresi: gerçek S varışı - P alarmının verildiği an;
- kaçırma oranı: P'den sonraki 10 s içinde P alarmı yoksa.

Olaylar test-seti/etiketler.csv'deki 240 STEAD test olayı, tepe ivmeleri aynı (pga_mg). Gürültü
test-seti/surekli/ kaydının boşluksuz kesitleri. Model ve eşikler değişmez; araç yalnız ölçer.

    PYTHONPATH=src python3 training/akis_uyari.py --stead-test /workspace/veri/stead_test.npz --cikti akis_uyari.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from kuzgun_sismo import ayarlar, onislem  # noqa: E402
from kuzgun_sismo.calistirici import Calistirici  # noqa: E402
from kuzgun_sismo.canli import Enjeksiyon, Olay, Serit  # noqa: E402

ENJEKSIYON_SN = 40.0      # kesit başından P'ye
ADIM = 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stead-test", required=True, help="veri_hazirla.py çıktısı stead_test.npz")
    ap.add_argument("--test-seti", default=str(KOK / "test-seti"))
    ap.add_argument("--model", default=str(KOK / ayarlar.MODEL_YOLU))
    ap.add_argument("--artifacts", default=str(KOK / ayarlar.ARTIFACT_DIZINI))
    ap.add_argument("--saglayici", choices=("otomatik", "tidl", "cpu"), default="cpu")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", required=True)
    args = ap.parse_args()

    v = np.load(args.stead_test)
    satir_indeks = {int(s): i for i, s in enumerate(v["satir"])}
    olaylar = []
    with open(Path(args.test_seti) / "etiketler.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kaynak"].startswith("stead_test_satir_"):
                i = satir_indeks[int(r["kaynak"].rsplit("_", 1)[1])]
                dalga = v["dalga"][i].astype(np.float64)
                olaylar.append((Olay(dalga / np.abs(dalga).max(), int(v["p"][i]), int(v["s"][i]),
                                     r["kaynak"]), float(r["pga_mg"])))

    kayit = np.load(sorted((Path(args.test_seti) / "surekli").glob("*.npz"))[0])
    t_tum, x_tum = kayit["zaman_sn"].astype(np.float64), kayit["ivme_mg"].astype(np.float64)
    # Boşluksuz kesit başlangıçları (kesit: 75 s)
    bosluk = np.flatnonzero(np.diff(t_tum) > 0.1)
    rng = np.random.default_rng(args.tohum)
    calistirici = Calistirici(args.model, args.artifacts, saglayici=args.saglayici)

    sonuclar = []
    for olay, pga in olaylar:
        s_p = (olay.s - olay.p) / ayarlar.ORNEKLEME_HZ
        kesit = ENJEKSIYON_SN + min(s_p, 25.0) + 5.0
        while True:
            t0 = rng.uniform(t_tum[0], t_tum[-1] - kesit - 1)
            if not np.any((t_tum[bosluk] > t0 - 2) & (t_tum[bosluk] < t0 + kesit + 1)):
                break
        m = (t_tum >= t0) & (t_tum <= t0 + kesit)
        t, x = t_tum[m], x_tum[m].copy()
        enj = Enjeksiyon(t0 + ENJEKSIYON_SN, olay, pga, np.linalg.qr(rng.normal(size=(3, 3)))[0])
        x = x + enj.degeri(t)
        serit = Serit("2", "kopya")
        gunluk: list = []
        simdi = t0 + ENJEKSIYON_SN - 2.0
        while simdi <= t[-1]:
            pencere_bas = simdi - ayarlar.PENCERE_SN + 1 / ayarlar.ORNEKLEME_HZ
            sec = (t >= pencere_bas - 2) & (t <= simdi)
            veri = onislem.yeniden_ornekle(t[sec], x[sec], baslangic_sn=pencere_bas,
                                           ornek_sayisi=ayarlar.PENCERE_ORNEK)
            logit, _ = calistirici.zamanla(onislem.model_girdisi(veri))
            serit.guncelle(onislem.softmax_siniflar(logit), pencere_bas, simdi, ayarlar.P_ESIK, ayarlar.S_ESIK,
                           gunluk, enj)
            simdi += ADIM
        # Deprem başladıktan sonraki 10 s içinde açılan ilk P olayı. P'den önce açılan olay gürültü alarmıdır;
        # açık kaldığı sürece asıl P için yeni olay açılmaz, o yüzden bu depremde "P alarmı yok" sayılır.
        p_olay = next((o for o in serit.olaylar if o["p"] is not None
                       and 0.0 <= o["algilama"] - enj.p_an <= 10.0 and abs(o["p"] - enj.p_an) <= 10.0), None)
        sonuclar.append({
            "olay": olay.ad, "pga_mg": pga, "s_p_sn": s_p,
            "p_alarm": p_olay is not None,
            "tespit_gecikmesi_sn": (p_olay["algilama"] - enj.p_an) if p_olay else None,
            "p_hatasi_sn": (p_olay["p"] - enj.p_an) if p_olay else None,
            "canli_uyari_sn": (enj.s_an - p_olay["algilama"]) if p_olay else None,
            "erken_alarm": any(o["algilama"] < enj.p_an for o in serit.olaylar),
        })

    gec = np.array([r["tespit_gecikmesi_sn"] for r in sonuclar if r["p_alarm"]])
    hata = np.array([r["p_hatasi_sn"] for r in sonuclar if r["p_alarm"]])
    uyari = np.array([r["canli_uyari_sn"] for r in sonuclar if r["p_alarm"]])
    ozet = {
        "olay": len(sonuclar),
        "p_alarm_orani": float(np.mean([r["p_alarm"] for r in sonuclar])),
        "p_zamani_dogru_orani": float(np.mean(np.abs(hata) <= ayarlar.TOLERANS_SN)),
        "tespit_gecikmesi_medyan_sn": float(np.median(gec)),
        "tespit_gecikmesi_p90_sn": float(np.percentile(gec, 90)),
        "canli_uyari_medyan_sn": float(np.median(uyari)),
        "canli_uyari_p10_sn": float(np.percentile(uyari, 10)),
        "canli_uyari_p90_sn": float(np.percentile(uyari, 90)),
        "canli_uyari_pozitif_orani": float(np.mean(uyari > 0)),
        "deprem_oncesi_gurultu_alarmi": int(sum(r["erken_alarm"] for r in sonuclar)),
    }
    bantlar = {}
    for ad, alt, ust in ayarlar.MMI_BANTLARI_MG:
        secili = [r for r in sonuclar if alt <= r["pga_mg"] < ust]
        if secili:
            uy = [r["canli_uyari_sn"] for r in secili if r["p_alarm"]]
            bantlar[ad] = {"olay": len(secili), "p_alarm_orani": float(np.mean([r["p_alarm"] for r in secili])),
                           "canli_uyari_medyan_sn": float(np.median(uy)) if uy else None}
    ozet["mmi_bantlari"] = bantlar
    Path(args.cikti).write_text(json.dumps({"ozet": ozet, "olaylar": sonuclar}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
