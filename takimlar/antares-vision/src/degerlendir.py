"""test-seti/ üzerinde mAP@0.5, precision, recall, FPS ve gecikme ölçer; sonuc.json yazar.

Aynı test seti üç kipte ölçülür: iyileştirmesiz (ana metrik), uyarlamalı iyileştirmeli ve
birleşim (ek metrikler).
"""
import argparse
import json
import os

import cv2
import numpy as np

from iyilestirme import sis_gider
from pipeline import OLCEKLER, TESPIT_ESIGI, UZANTILAR, Hat, ciz, goruntu_oku
from tespit import KARO, karo_baslangiclari

CIZGI_ESIGI = TESPIT_ESIGI   # precision/recall hattın tespit eşiğinde raporlanır
AP_ESIGI = 0.001     # AP eğrisi için alt güven eşiği


def etiket_oku(yol, w, h):
    """YOLO biçimi (sınıf cx cy w h, 0-1) -> piksel xyxy. Boş dosya: insansız görüntü."""
    kutular = []
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            if satir.strip():
                _, cx, cy, gw, gh = map(float, satir.split())
                kutular.append([(cx - gw / 2) * w, (cy - gh / 2) * h, (cx + gw / 2) * w, (cy + gh / 2) * h])
    return np.array(kutular, np.float32).reshape(-1, 4)


def etiket_yolu(test_seti, ad):
    return os.path.join(test_seti, "etiketler", os.path.splitext(ad)[0] + ".txt")


def eslestir(kutular, gercek, iou_esigi=0.5):
    """Skora göre sıralı tahminler için doğru/yanlış dizisi; her gerçek kutu bir kez eşleşir."""
    dogru = np.zeros(len(kutular), bool)
    kullanildi = np.zeros(len(gercek), bool)
    for i, k in enumerate(kutular):
        if not len(gercek):
            break
        sol_ust = np.maximum(k[:2], gercek[:, :2])
        sag_alt = np.minimum(k[2:], gercek[:, 2:])
        kesisim = np.prod(np.clip(sag_alt - sol_ust, 0, None), axis=1)
        birlesim = np.prod(k[2:] - k[:2]) + np.prod(gercek[:, 2:] - gercek[:, :2], axis=1) - kesisim
        iou = np.where(kullanildi, 0.0, kesisim / (birlesim + 1e-9))
        j = int(np.argmax(iou))
        if iou[j] >= iou_esigi:
            dogru[i] = kullanildi[j] = True
    return dogru


def ortalama_kesinlik(skorlar, dogru, gercek_sayisi):
    """Tüm noktalı AP (kesinlik zarfının altındaki alan)."""
    if gercek_sayisi == 0 or len(skorlar) == 0:
        return 0.0
    sira = np.argsort(-skorlar, kind="stable")
    tp = np.cumsum(dogru[sira])
    duyarlilik = np.concatenate([[0.0], tp / gercek_sayisi])
    kesinlik = tp / np.arange(1, len(tp) + 1)
    zarf = np.maximum.accumulate(kesinlik[::-1])[::-1]
    return float(np.sum(np.diff(duyarlilik) * zarf))


def sis_gider_karolu(kare):
    """Hattın yaptığı gibi karo karo iyileştirilmiş görüntü (yalnızca gösterim için)."""
    cikti = kare.copy()
    for y in karo_baslangiclari(kare.shape[0]):
        for x in karo_baslangiclari(kare.shape[1]):
            cikti[y:y + KARO, x:x + KARO] = sis_gider(kare[y:y + KARO, x:x + KARO])
    return cikti


def olc(hat, test_seti, adlar):
    """Bir kipte tüm test setini ölçer. (ölçümler, görüntü başına (kutular, skorlar, bilgi))"""
    klasor = os.path.join(test_seti, "goruntuler")
    hat.isle(goruntu_oku(os.path.join(klasor, adlar[0])))       # ısınma, ölçüme girmez
    skorlar, dogrular, sureler, ciktilar, gercek_sayisi = [], [], [], [], 0
    for ad in adlar:
        kare = goruntu_oku(os.path.join(klasor, ad))
        kutular, skor, bilgi = hat.isle(kare)
        sureler.append(bilgi["sure_ms"])
        ustte_kare = skor >= CIZGI_ESIGI
        ciktilar.append((kutular[ustte_kare], skor[ustte_kare], bilgi))

        etiket = etiket_yolu(test_seti, ad)
        if os.path.isfile(etiket):     # etiketsiz görüntü işlenir ama metriğe girmez
            gercek = etiket_oku(etiket, kare.shape[1], kare.shape[0])
            skorlar.append(skor)
            dogrular.append(eslestir(kutular, gercek))
            gercek_sayisi += len(gercek)

    skorlar = np.concatenate(skorlar) if skorlar else np.zeros(0, np.float32)
    dogrular = np.concatenate(dogrular) if dogrular else np.zeros(0, bool)
    ustte = skorlar >= CIZGI_ESIGI
    return {
        "map50": round(ortalama_kesinlik(skorlar, dogrular, gercek_sayisi), 4),
        "precision": round(float(dogrular[ustte].sum()) / max(1, int(ustte.sum())), 4),
        "recall": round(float(dogrular[ustte].sum()) / max(1, gercek_sayisi), 4),
        "fps": round(1000 / float(np.mean(sureler)), 2),
        "gecikme_ort_ms": round(float(np.mean(sureler)), 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
    }, ciktilar


def karsilastirma_resmi(kare, ham, iyi, ikili, genislik=1200):
    """Soldan sağa: iyileştirmesiz (sistemin varsayılanı), uyarlamalı iyileştirmeli, birleşim.
    Kare önce küçültülür, kutular ve yazılar küçük kareye çizilir; böylece yazılar okunur kalır."""
    temiz_kare = sis_gider_karolu(kare) if iyi[2]["iyilestirildi"] else kare
    oran = min(1.0, genislik / kare.shape[1])

    def panel(resim, kutular, skorlar, bilgi):
        kucuk = cv2.resize(resim, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)
        return ciz(kucuk, kutular * oran, skorlar, bilgi, yazi_olcek=1.2 * kucuk.shape[1] / 1200)

    return np.hstack([panel(kare, *ham), panel(temiz_kare, *iyi), panel(temiz_kare, *ikili)])


def main():
    kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", default=os.path.join(kok, "test-seti"))
    ap.add_argument("--sonuc", default="sonuc.json")
    ap.add_argument("--model", default=os.path.join(kok, "model", "model.onnx"))
    ap.add_argument("--tidl", default=os.path.join(kok, "model", "tidl"))
    ap.add_argument("--olcek", type=float, nargs="+", default=list(OLCEKLER))
    a = ap.parse_args()

    klasor = os.path.join(a.test_seti, "goruntuler")
    adlar = sorted(f for f in os.listdir(klasor) if f.lower().endswith(UZANTILAR))
    if not adlar:
        raise SystemExit("Test setinde görüntü yok: " + klasor)

    etiketli = sum(os.path.isfile(etiket_yolu(a.test_seti, ad)) for ad in adlar)
    if etiketli < len(adlar):
        print("UYARI: %d/%d görüntünün etiket dosyası yok; mAP, precision ve recall yalnızca "
              "etiketli %d görüntüden hesaplanır." % (len(adlar) - etiketli, len(adlar), etiketli))

    hat = Hat(a.model, a.tidl, "yok", AP_ESIGI, a.olcek)
    ham, ham_cikti = olc(hat, a.test_seti, adlar)          # varsayılan kip: ana metrik
    hat.mod = "uyarlamali"
    iyi, iyi_cikti = olc(hat, a.test_seti, adlar)          # aynı görüntüler, iyileştirme açık

    hat.mod = "birlesim"
    ikili, ikili_cikti = olc(hat, a.test_seti, adlar)

    resimler = os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), "karsilastirma")
    os.makedirs(resimler, exist_ok=True)
    for ad, h, i, b in zip(adlar, ham_cikti, iyi_cikti, ikili_cikti):
        resim = karsilastirma_resmi(goruntu_oku(os.path.join(klasor, ad)), h, i, b)
        cv2.imencode(".jpg", resim)[1].tofile(os.path.join(resimler, os.path.splitext(ad)[0] + ".jpg"))

    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": ham["map50"],
        "fps": ham["fps"],
        "gecikme_ort_ms": ham["gecikme_ort_ms"],
        "gecikme_p95_ms": ham["gecikme_p95_ms"],
        "ornek_sayisi": len(adlar),
        "ek_metrikler": {
            "precision": ham["precision"],
            "recall": ham["recall"],
            **{"iyilestirmeli_" + k: v for k, v in iyi.items()},
            **{"birlesim_" + k: v for k, v in ikili.items()},
            "etiketli_goruntu": etiketli,
            "iyilestirme_uygulanan_goruntu": sum(c[2]["iyilestirildi"] for c in iyi_cikti),
        },
    }
    with open(a.sonuc, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)
    print("%-22s %8s %10s %7s %6s" % ("kip", "mAP@0.5", "precision", "recall", "FPS"))
    for ad, o in (("iyilestirmesiz", ham), ("uyarlamali iyilestirme", iyi), ("birlesim", ikili)):
        print("%-22s %8.4f %10.4f %7.4f %6.2f" % (ad, o["map50"], o["precision"], o["recall"], o["fps"]))
    print("karşılaştırma resimleri:", resimler)
    print("sağlayıcı:", hat.tespitci.saglayici)


if __name__ == "__main__":
    main()
