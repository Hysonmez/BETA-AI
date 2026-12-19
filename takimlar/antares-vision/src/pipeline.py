"""Uçtan uca hat: kare -> analiz -> (seçilirse) iyileştirme -> karolu tespit.

Varsayılan düzen (yok): tespit ham görüntüde yapılır; sisli karede operatöre iyileştirilmiş görüntü
verilir. "birlesim" (ham + iyileştirilmiş tespit) ve "uyarlamali" kipleri seçenek olarak durur: eğitimde
kullanılmayan 165 büyük görüntüde sentetik sisle insan bulmayı artırmadıkları, yanlış alarmı
yükselttikleri için varsayılan değildir. Güveni düşük tespitler "şüpheli" olarak turuncu çizilir.

Kullanım (takım klasöründen):
  python3 src/pipeline.py --kaynak <görüntü | klasör | video | akış adresi | kamera no>
                          [--model model/model.onnx] [--tidl DİZİN]
                          [--iyilestirme yok|birlesim|uyarlamali|hep] [--gosterim uyarlamali|ham] [--goster] [--kaydet DİZİN]
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

from analiz import analiz_et
from iyilestirme import sis_gider
from tespit import KARO, Tespitci, icerilenleri_sil, karo_baslangiclari, kumeleri_sil, nms

UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")
MODLAR = ("uyarlamali", "yok", "hep", "birlesim")
# birlesim: sisli karede ham ve iyileştirilmiş görüntüde ayrı ayrı tespit yapılır. İkisinin de
# bulduğu kutu normal eşikle kabul edilir; yalnızca birinin bulduğundan daha yüksek güven istenir.
TEK_KAYNAK_ESIGI = 0.35
ESLESME_IOU = 0.3
# İkinci (iyileştirilmiş) tarama yalnızca ham taramada en az bu güvende aday bulunan karolarda yapılır.
ADAY_ESIGI = 0.05
TESPIT_ESIGI = 0.35    # altı tespit sayılmaz
KESIN_ESIGI = 0.50     # altı ekranda "şüpheli" gösterilir (silinmez)
# Tespit ölçeği: kare bu oranda küçültülüp taranır, kutular asıl kareye geri çevrilir. Model, insanların uzun
# kenarı yaklaşık 55 piksel olan karolarla eğitildi; insanlar karede bundan büyük görünüyorsa küçültmek yanlış
# alarmı azaltır. İnsanlar zaten küçükse (yüksek irtifa, ör. HERIDAL) 1.0 verilmelidir. Birden çok ölçek
# verilirse (ör. 0.75 0.5) her biri ayrı taranır ve kutular birleştirilir.
OLCEKLER = (0.75,)


# Havadan görüntüde insan için kutu boyu (alanın karekökü) / görüntü genişliği üst sınırı. Test setindeki en
# büyük insan 0,030; araç gibi büyük nesneler bunun üstünde kalır. Yakın çekimde 0 verilerek kapatılır.
EN_BUYUK_KUTU = 0.04


def buyukleri_sil(kutular, skorlar, genislik, sinir):
    if not sinir:
        return kutular, skorlar
    boy = np.sqrt(np.prod(kutular[:, 2:] - kutular[:, :2], axis=1))
    kalan = boy <= sinir * genislik
    return kutular[kalan], skorlar[kalan]


class Hat:
    def __init__(self, model, tidl=None, iyilestirme="yok", esik=TESPIT_ESIGI, olcekler=OLCEKLER,
                 en_buyuk=EN_BUYUK_KUTU):
        self.en_buyuk = en_buyuk
        self.tespitci = Tespitci(model, tidl)
        self.mod, self.esik, self.olcekler = iyilestirme, esik, olcekler

    def _tara(self, kare, iyilestir, karolar=None, adaylar=None):
        """Kareyi karolara bölüp tespit eder; karo sınırlarındaki kopyalar NMS ile birleşir.
        karolar verilirse yalnızca o (x, y) karoları taranır. adaylar verilirse ADAY_ESIGI üstü
        kutu bulunan karolar bu listeye eklenir."""
        kutular, skorlar = [np.zeros((0, 4), np.float32)], [np.zeros(0, np.float32)]
        h, w = kare.shape[:2]
        for y in karo_baslangiclari(h):
            for x in karo_baslangiclari(w):
                if karolar is not None and (x, y) not in karolar:
                    continue
                karo = kare[y:y + KARO, x:x + KARO]
                if iyilestir:
                    karo = sis_gider(karo)
                if adaylar is None:
                    k, s = self.tespitci.karo_tespit(karo, self.esik)
                else:
                    k, s = self.tespitci.karo_tespit(karo, min(self.esik, ADAY_ESIGI))
                    if (s >= ADAY_ESIGI).any():
                        adaylar.append((x, y))
                    k, s = k[s >= self.esik], s[s >= self.esik]
                kutular.append(k + np.array([x, y, x, y], np.float32))
                skorlar.append(s)
        return nms(np.concatenate(kutular), np.concatenate(skorlar))

    def isle(self, kare):
        """(kutular, skorlar, bilgi). Analiz tüm kare için bir kez, iyileştirme karo başına uygulanır."""
        t0 = time.perf_counter()
        bilgi = analiz_et(kare)
        birlestir = self.mod == "birlesim" and bilgi["sisli"]
        iyilestir = self.mod == "hep" or (self.mod == "uyarlamali" and bilgi["sisli"])
        parcalar, aday_karo = [], 0
        for olcek in self.olcekler:
            tarama = kare
            if olcek != 1:
                tarama = cv2.resize(kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
            adaylar = [] if birlestir else None
            k, s = self._tara(tarama, iyilestir, adaylar=adaylar)
            if birlestir:
                k, s = birlestir_kutular((k, s), self._tara(tarama, True, karolar=set(adaylar)))
                aday_karo += len(adaylar)
            parcalar.append((k / np.float32(olcek), s))      # asıl kare koordinatlarına
        kutular, skorlar = parcalar[0]
        if len(parcalar) > 1:       # ölçekler arası kopyalar
            kutular, skorlar = nms(*(np.concatenate(p) for p in zip(*parcalar)))
        if birlestir:
            bilgi["ikinci_tarama_karo"] = aday_karo
        kutular, skorlar = buyukleri_sil(kutular, skorlar, kare.shape[1], self.en_buyuk)
        kutular, skorlar = icerilenleri_sil(kutular, skorlar)
        kutular, skorlar = kumeleri_sil(kutular, skorlar, TESPIT_ESIGI)
        bilgi.update(iyilestirildi=iyilestir or birlestir, birlesim=birlestir,
                     sure_ms=(time.perf_counter() - t0) * 1000)
        return kutular, skorlar, bilgi


def birlestir_kutular(ham, iyi, ortak_esik=0.25, tek_esik=TEK_KAYNAK_ESIGI):
    """İki taramanın kutularını birleştirir. Diğer taramada da (>= ortak_esik) görülen kutu kalır,
    yalnızca bir taramada görülen kutunun skoru en az tek_esik olmalıdır."""
    secilen_k, secilen_s = [], []
    for (k, s), (dk, ds) in ((ham, iyi), (iyi, ham)):
        dk = dk[ds >= ortak_esik]
        ortak = np.zeros(len(k), bool)
        if len(dk):
            for i, a in enumerate(k):
                w = np.clip(np.minimum(a[2], dk[:, 2]) - np.maximum(a[0], dk[:, 0]), 0, None)
                h = np.clip(np.minimum(a[3], dk[:, 3]) - np.maximum(a[1], dk[:, 1]), 0, None)
                alan = (a[2] - a[0]) * (a[3] - a[1]) + (dk[:, 2] - dk[:, 0]) * (dk[:, 3] - dk[:, 1])
                ortak[i] = (w * h / (alan - w * h + 1e-9) > ESLESME_IOU).any()
        kalan = ortak | (s >= tek_esik)
        secilen_k.append(k[kalan])
        secilen_s.append(s[kalan])
    return nms(np.concatenate(secilen_k), np.concatenate(secilen_s))


def goruntu_oku(yol):
    kare = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)
    if kare is None:
        raise IOError("Okunamadı: " + yol)
    return kare


def kareler(kaynak):
    """(ad, kare) üretir. Kaynak: görüntü, klasör, video dosyası, ağ akışı ya da kamera numarası."""
    if os.path.isdir(kaynak):
        for yol in sorted(glob.glob(os.path.join(kaynak, "*"))):
            if yol.lower().endswith(UZANTILAR):
                yield os.path.basename(yol), goruntu_oku(yol)
    elif kaynak.lower().endswith(UZANTILAR) and os.path.isfile(kaynak):
        yield os.path.basename(kaynak), goruntu_oku(kaynak)
    else:
        akis = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak)
        if not akis.isOpened():
            raise IOError("Kaynak açılamadı: " + kaynak)
        n = 0
        while True:
            tamam, kare = akis.read()
            if not tamam:
                break
            yield "kare_%06d" % n, kare
            n += 1
        akis.release()


def gosterim_hazirla(kare, bilgi, mod, genislik=1600):
    """Operatöre gösterilecek görüntü. Tespiti etkilemez; harcanan süre kare süresine eklenir."""
    bilgi["gosterim_iyi"] = mod == "uyarlamali" and bilgi["sisli"]
    t0 = time.perf_counter()
    cikti = kare
    if genislik and kare.shape[1] > genislik:    # yalnızca ekran; tespiti etkilemez
        boy = int(round(kare.shape[0] * genislik / kare.shape[1]))
        cikti = cv2.resize(kare, (genislik, boy), interpolation=cv2.INTER_AREA)
    if bilgi["gosterim_iyi"]:
        cikti = sis_gider(cikti)     # tüm kare birden: karo sınırı izi olmaz
    bilgi["sure_ms"] += (time.perf_counter() - t0) * 1000
    return cikti


def bilgi_kutusu(resim, satirlar, sagda, olcek=None):
    """Sol ya da sağ üst köşeye yarı saydam zeminli kısa bilgi yazar."""
    olcek = olcek or max(0.5, resim.shape[1] / 1400)
    kalinlik = max(1, int(round(2 * olcek)))
    yazi = cv2.FONT_HERSHEY_SIMPLEX
    bosluk, satir_y = int(12 * olcek), int(36 * olcek)
    genislik = max(cv2.getTextSize(t, yazi, olcek, kalinlik)[0][0] for t in satirlar) + 2 * bosluk
    genislik = min(genislik, resim.shape[1])
    yukseklik = min(satir_y * len(satirlar) + bosluk, resim.shape[0])
    x = resim.shape[1] - genislik if sagda else 0
    bolge = resim[:yukseklik, x:x + genislik]
    bolge[:] = (bolge * 0.35).astype(np.uint8)
    for i, t in enumerate(satirlar):
        cv2.putText(resim, t, (x + bosluk, satir_y * (i + 1)), yazi, olcek, (255, 255, 255), kalinlik, cv2.LINE_AA)


def ciz(kare, kutular, skorlar, bilgi, yazi_olcek=None):
    cikti = kare.copy()
    skor_olcek = max(0.5, cikti.shape[1] / 1950)
    kalinlik = max(1, int(round(2.5 * skor_olcek)))
    for (x1, y1, x2, y2), s in zip(kutular, skorlar):
        renk = (0, 255, 255) if s >= KESIN_ESIGI else (0, 140, 255)     # sarı: insan, turuncu: şüpheli
        cv2.rectangle(cikti, (int(x1), int(y1)), (int(x2), int(y2)), renk, max(2, cikti.shape[1] // 800))
        # Skor yazısı görüntü genişliğiyle büyür; koyu dış çizgi açık ve sisli zeminde de okutur.
        metin, konum = "%.2f" % s, (int(x1), max(int(24 * skor_olcek), int(y1) - 6))
        for c, k in (((0, 0, 0), kalinlik + 3), (renk, kalinlik)):
            cv2.putText(cikti, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, skor_olcek, c, k, cv2.LINE_AA)
    # OpenCV yazı tipi Türkçe harfleri çizemediği için ekran yazıları ASCII'dir.
    sisli = bilgi["sisli"]
    ekran_iyi = bilgi.get("gosterim_iyi", bilgi["iyilestirildi"])
    bilgi_kutusu(cikti, [
        "Goruntu: " + ("SISLI (%s)" % bilgi["yogunluk"] if sisli else "TEMIZ"),
        "Tespit: " + ("ham + iyilestirilmis" if bilgi.get("birlesim") else
                      "iyilestirilmis goruntude" if bilgi["iyilestirildi"] else "ham goruntude"),
        "Ekran: " + ("iyilestirilmis" if ekran_iyi else "ham"),
    ], sagda=False, olcek=yazi_olcek)
    bilgi_kutusu(cikti, [
        "Insan: %d" % (skorlar >= KESIN_ESIGI).sum(),
        "Supheli: %d" % (skorlar < KESIN_ESIGI).sum(),
        "FPS: %.1f" % (1000 / bilgi["sure_ms"]),
        "Sure: %.0f ms" % bilgi["sure_ms"],
    ], sagda=True, olcek=yazi_olcek)
    return cikti


def main():
    kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--model", default=os.path.join(kok, "model", "model.onnx"))
    ap.add_argument("--tidl", default=os.path.join(kok, "model", "tidl"))
    ap.add_argument("--iyilestirme", choices=MODLAR, default="yok")
    ap.add_argument("--esik", type=float, default=TESPIT_ESIGI)
    ap.add_argument("--olcek", type=float, nargs="+", default=list(OLCEKLER),
                    help="tespit ölçekleri (yüksek irtifada: 1.0)")
    ap.add_argument("--en-buyuk", type=float, default=EN_BUYUK_KUTU,
                    help="en büyük kutu boyu / görüntü genişliği (yakın çekimde 0: kapalı)")
    ap.add_argument("--gosterim", choices=("uyarlamali", "ham"), default="ham",
                    help="ekrandaki/kaydedilen görüntü: ham (varsayılan) ya da sisli karede iyileştirilmiş")
    ap.add_argument("--ekran-genislik", type=int, default=1600,
                    help="gösterilen/kaydedilen görüntünün en büyük genişliği (0: küçültme yok)")
    ap.add_argument("--goster", action="store_true", help="sonucu pencerede göster (q ile çıkılır)")
    ap.add_argument("--kaydet", help="kutuları çizilmiş kareleri bu klasöre yaz")
    a = ap.parse_args()

    hat = Hat(a.model, a.tidl, a.iyilestirme, a.esik, a.olcek, a.en_buyuk)
    print("sağlayıcı:", hat.tespitci.saglayici)
    if a.kaydet:
        os.makedirs(a.kaydet, exist_ok=True)
    sureler = []
    for ad, kare in kareler(a.kaynak):
        kutular, skorlar, bilgi = hat.isle(kare)
        ekran = None
        if a.goster or a.kaydet:
            ekran = gosterim_hazirla(kare, bilgi, a.gosterim, a.ekran_genislik)
        sureler.append(bilgi["sure_ms"])
        print("%-28s sis=%-6s insan=%3d supheli=%2d %7.1f ms" % (
            ad, bilgi["yogunluk"], (skorlar >= KESIN_ESIGI).sum(), (skorlar < KESIN_ESIGI).sum(), bilgi["sure_ms"]))
        if a.goster or a.kaydet:
            cikti = ciz(ekran, kutular * (ekran.shape[1] / kare.shape[1]), skorlar, bilgi)
            if a.kaydet:
                cv2.imencode(".jpg", cikti)[1].tofile(os.path.join(a.kaydet, os.path.splitext(ad)[0] + ".jpg"))
            if a.goster:
                cv2.imshow("ANTARES Vision", cikti)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    if sureler:
        print("kare=%d ortalama=%.1f ms p95=%.1f ms" % (
            len(sureler), np.mean(sureler), np.percentile(sureler, 95)))


if __name__ == "__main__":
    main()
