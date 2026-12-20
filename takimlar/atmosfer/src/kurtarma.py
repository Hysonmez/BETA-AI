"""Kaybedilen hedefi yeniden bulma modülü.

Her ADIM karede bir dedektör tüm kareyi arar. Takipçinin kutusu güvenli bir tespitle örtüşüyorsa
takipçi doğrulanır ve hedefin "son görünüşü" güncellenir. Örtüşmüyorsa takipçi hedefi kaybetmiş
olabilir: o karedeki her aday 18 ölçüyle (güven, boyut ve en-boy değişimi, son görülen yere
uzaklık, ima edilen hız, yerinde sayma, önceki aramadaki tespitlere yakınlık, ilk ve son
görünüşe renk/doku benzerliği...) puanlanır ve öğrenilmiş seçici en olası adayı seçer. Seçilen
aday yeterince güvenliyse takipçi o kutuyla yeniden başlatılır (geri besleme).

Seçici bir gradient boosting ağaç topluluğudur; kartta scikit-learn gerekmesin diye ağaçlar
numpy dizileri olarak saklanır (secici.npz) ve burada dolaşılır.
"""
from collections import deque

import cv2
import numpy as np

ADIM = 10          # modül kaç karede bir çalışır
GERI = 5           # geriye bakış: önceki kaç aramanın tespitleri ölçülere girer
EN_DUSUK = 0.10    # bu güvenin altındaki tespitler aday sayılmaz
ONAY = 0.50        # takipçi kutusunu (IoU >= 0.5) bu güvenle örten tespit varsa takipçi doğru sayılır
R = 0.20           # seçicinin aday kabul eşiği (secici.npz'de yoksa)
KUTU_EN_AZ = 0.35  # takipçiyi yeniden başlatmak için seçilen tespitin en az güveni
YERINDE = 0.50     # seçilen aday takipçi kutusuyla bu kadar örtüşüyorsa takipçi zaten hedefin üzerindedir:
                   # kutu değiştirilmez. Seçici verisinin çapraz doğrulamasında (training/secici_egit.py,
                   # YOLOX-s-lite) örtüşmesi 0,5'in üzerindeki adaya geçiş IoU'yu ortalama 0,01 düşürüyor,
                   # 0,3-0,5 arasındaki +0,11, uzak adaya geçiş +0,42 artırıyordu. (Daha zayıf ilk
                   # dedektörde 0,3-0,5 de zararlıydı; eşik dedektöre bağlı, secici.npz'de saklanır.)

OLCULER = ["guven", "sira", "fark", "n_aday", "log_boy", "en_boy", "boyut_oran", "en_boy_oran",
           "uzak_boy", "hiz", "sabit", "onceki_mesafe", "kayip_sure", "iou_tk",
           "hist_ilk", "ncc_ilk", "hist_son", "ncc_son"]


def iou_dizi(a, b):
    kg = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    ky = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    kes = np.clip(kg, 0, None) * np.clip(ky, 0, None)
    bir = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - kes
    return np.where(bir > 0, kes / np.maximum(bir, 1e-9), 0.0)


def ozellik(kare, kutu):
    """Kutunun renk histogramı ve normalize gri yaması; kutu çok küçükse None."""
    x, y, g, h = kutu
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(kare.shape[1], int(np.ceil(x + g))), min(kare.shape[0], int(np.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    parca = kare[y0:y1, x0:x1]
    hist = cv2.calcHist([parca], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3)   # küçük kutuda az kutucuk
    gri = cv2.resize(cv2.cvtColor(parca, cv2.COLOR_BGR2GRAY), (16, 16),
                     interpolation=cv2.INTER_AREA).astype(np.float32)
    gri -= gri.mean()
    gri /= np.linalg.norm(gri) + 1e-6
    return hist, gri


def benzerlik(a, b):
    """(histogram benzerliği 0..1, korelasyon -1..1)."""
    if a is None or b is None:
        return np.nan, np.nan
    return 1.0 - cv2.compareHist(a[0], b[0], cv2.HISTCMP_BHATTACHARYYA), float((a[1] * b[1]).sum())


def olculer(kutular, guven, tk_kutu, son_kutu, son_t, t, gecmis, ilk, son, kare):
    """Aday başına 18 ölçü, OLCULER sırasıyla (n, 18). Hepsi o anda elde olan bilgiden."""
    n = len(kutular)
    boy = np.maximum(kutular[:, 2], kutular[:, 3])
    son_boy = max(max(son_kutu[2], son_kutu[3]), 1)
    uzak = np.hypot(kutular[:, 0] + kutular[:, 2] / 2 - son_kutu[0] - son_kutu[2] / 2,
                    kutular[:, 1] + kutular[:, 3] / 2 - son_kutu[1] - son_kutu[3] / 2)
    sira = np.argsort(np.argsort(-guven))
    en = guven.max()
    ikinci = np.sort(guven)[-2] if n > 1 else 0.0
    sabit = np.zeros(n)
    yakin = np.full(n, 9.0)
    for k, eski in enumerate(gecmis):
        if not len(eski):
            continue
        kg = np.minimum(eski[None, :, 0] + eski[None, :, 2],
                        (kutular[:, 0] + kutular[:, 2])[:, None]) \
            - np.maximum(eski[None, :, 0], kutular[:, 0][:, None])
        ky = np.minimum(eski[None, :, 1] + eski[None, :, 3],
                        (kutular[:, 1] + kutular[:, 3])[:, None]) \
            - np.maximum(eski[None, :, 1], kutular[:, 1][:, None])
        kes = np.clip(kg, 0, None) * np.clip(ky, 0, None)
        bir = (eski[None, :, 2] * eski[None, :, 3]) + (kutular[:, 2] * kutular[:, 3])[:, None] - kes
        sabit += ((kes / np.maximum(bir, 1e-9)) > 0.7).any(1)
        if k == len(gecmis) - 1:
            d = np.hypot(
                eski[None, :, 0] + eski[None, :, 2] / 2 - (kutular[:, 0] + kutular[:, 2] / 2)[:, None],
                eski[None, :, 1] + eski[None, :, 3] / 2 - (kutular[:, 1] + kutular[:, 3] / 2)[:, None])
            yakin = np.minimum(d.min(1) / np.maximum(boy, 1), 9.0)

    oz = [ozellik(kare, k) for k in kutular]
    hb = np.array([benzerlik(o, ilk) for o in oz])
    hs = np.array([benzerlik(o, son) for o in oz])
    kayip = max(t - son_t, 1)
    tk = np.asarray(tk_kutu, float)
    sutunlar = [
        guven, sira, np.where(sira == 0, guven - ikinci, guven - en), np.full(n, n),
        np.log(np.maximum(boy, 1)),
        kutular[:, 2] / np.maximum(kutular[:, 3], 1),
        np.log(np.maximum(boy, 1) / son_boy),
        np.log(np.maximum(kutular[:, 2] / np.maximum(kutular[:, 3], 1), 0.05) /
               max(son_kutu[2] / max(son_kutu[3], 1), 0.05)),
        uzak / son_boy, uzak / kayip, sabit, yakin, np.full(n, t - son_t),
        iou_dizi(kutular, np.repeat(tk[None], n, 0)),
        hb[:, 0], hb[:, 1], hs[:, 0], hs[:, 1],
    ]
    return np.nan_to_num(np.stack(sutunlar, 1).astype(np.float64), nan=0.0)


class Secici:
    """HistGradientBoostingClassifier'ın numpy ile çalıştırılması (ikili sınıflama).

    secici.npz: tüm ağaçların düğümleri art arda (ozellik, esik, sol, sag, yaprak, deger,
    eksik_sola) ve her ağacın ilk düğümünün sırası (baslar), başlangıç değeri (taban).
    """

    def __init__(self, yol):
        d = np.load(yol)
        self.ozellik = d["ozellik"].astype(np.int64)
        self.esik = d["esik"].astype(np.float64)
        self.sol = d["sol"].astype(np.int64)
        self.sag = d["sag"].astype(np.int64)
        self.yaprak = d["yaprak"].astype(bool)
        self.deger = d["deger"].astype(np.float64)
        self.eksik_sola = d["eksik_sola"].astype(bool)
        self.baslar = d["baslar"].astype(np.int64)
        self.taban = float(d["taban"])
        # kabul eşiği seçiciyle birlikte eğitimde seçilir (training/secici_egit.py)
        self.R = float(d["R"]) if "R" in d.files else R
        self.kutu_en_az = float(d["kutu_en_az"]) if "kutu_en_az" in d.files else KUTU_EN_AZ
        self.yerinde = float(d["yerinde"]) if "yerinde" in d.files else YERINDE

    def olasilik(self, X):
        """Tüm ağaçlar birlikte dolaşılır (örnek x ağaç düğüm matrisi): Python döngüsü ağaç sayısı
        kadar değil, en büyük derinlik kadar döner (kartta ~10 kat hızlı)."""
        X = np.asarray(X, np.float64)
        dugum = np.tile(self.baslar, (len(X), 1))
        satir = np.arange(len(X))[:, None]
        while True:
            yap = self.yaprak[dugum]
            if yap.all():
                break
            x = X[satir, self.ozellik[dugum]]
            sola = np.where(np.isnan(x), self.eksik_sola[dugum], x <= self.esik[dugum])
            yeni = np.where(sola, self.sol[dugum], self.sag[dugum]) + self.baslar[None, :]
            dugum = np.where(yap, dugum, yeni)
        ham = self.taban + self.deger[dugum].sum(1)
        return 1.0 / (1.0 + np.exp(-ham))


class Kurtarma:
    """Bir takip akışı için modül durumu (ilk görünüş, son doğrulanan görünüş, geçmiş tespitler)."""

    def __init__(self, secici, kare, kutu):
        self.secici = secici
        kutu = np.asarray(kutu, float)
        self.ilk = ozellik(kare, kutu)
        self.son, self.son_kutu, self.son_t = self.ilk, kutu.copy(), 0
        self.gecmis = deque(maxlen=GERI + 1)
        self.gecmis.append(np.zeros((0, 4)))
        self.cagri = self.dogrulama = self.secim = 0

    def _hazirla(self, kutular, guven):
        sec = guven >= EN_DUSUK
        kutular, guven = kutular[sec], guven[sec]
        self.gecmis.append(kutular)
        self.cagri += 1
        eskiler = [self.gecmis[-1 - k] for k in range(1, GERI + 1) if len(self.gecmis) > k]
        return kutular, guven, eskiler[::-1]

    @staticmethod
    def _onay(kutular, guven, tk_kutu):
        """Takipçi kutusunu (IoU >= 0.5) örten en güvenli tespitin güveni."""
        if not len(kutular):
            return 0.0
        it = iou_dizi(kutular, np.repeat(tk_kutu[None], len(kutular), 0))
        return float(guven[it >= 0.5].max()) if (it >= 0.5).any() else 0.0

    def _dogrula(self, kare, t, tk_kutu):
        self.dogrulama += 1
        f = ozellik(kare, tk_kutu)
        if f is not None:
            self.son, self.son_kutu, self.son_t = f, tk_kutu.copy(), t

    def _tablo(self, kare, t, tk_kutu, kutular, guven, eskiler):
        return olculer(kutular, guven, tk_kutu, self.son_kutu, self.son_t, t,
                       eskiler, self.ilk, self.son, kare)

    def karar(self, kare, t, tk_kutu, kutular, guven):
        """t: modül çağrısının sırası (kare // ADIM). kutular (x, y, g, h), guven: o karenin tespitleri.

        Döndürür: (kutu, degisti, secilen_guven).
        """
        tk_kutu = np.asarray(tk_kutu, float)
        kutular, guven, eskiler = self._hazirla(kutular, guven)
        if self._onay(kutular, guven, tk_kutu) >= ONAY:
            self._dogrula(kare, t, tk_kutu)
            return tk_kutu, False, 0.0
        if not len(kutular):
            return tk_kutu, False, 0.0
        tab = self._tablo(kare, t, tk_kutu, kutular, guven, eskiler)
        p = self.secici.olasilik(tab)
        k = int(np.argmax(p))
        if p[k] >= self.secici.R and tab[k, OLCULER.index("iou_tk")] < self.secici.yerinde:
            self.secim += 1
            return kutular[k].copy(), True, float(guven[k])
        return tk_kutu, False, 0.0

    def veri(self, kare, t, tk_kutu, kutular, guven):
        """Seçici eğitimi için (training/secici_veri.py): karar() ile aynı durum güncellemesi, ama
        doğrulanan karelerde de tüm adayların ölçüleri döndürülür (güncellemeden önceki durumla).

        Döndürür: (kutular, olcu_tablosu ya da None, dogrulandi_mi).
        """
        tk_kutu = np.asarray(tk_kutu, float)
        kutular, guven, eskiler = self._hazirla(kutular, guven)
        dogrulandi = self._onay(kutular, guven, tk_kutu) >= ONAY
        tab = self._tablo(kare, t, tk_kutu, kutular, guven, eskiler) if len(kutular) else None
        if dogrulandi:
            self._dogrula(kare, t, tk_kutu)
        return kutular, tab, dogrulandi
