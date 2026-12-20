"""
gemstone_karar.py
Segmentation + göreli ters derinlik + IMU eğimi -> yön ve hız kararı.

Kurallar
- Yön: + = sol, - = sağ (ROS angular.z ile aynı). direksiyon -1..1 aralığında.
- Sektör 0 en solda, n-1 en sağda. n tek sayı olmalı (bir orta sektör olsun diye).
- Güvenlik kontrolleri (acil durum, eğim) HAM veriyle yapılır.
  Yön seçimi EMA ile yumuşatılmış veriyle yapılır.

Ağacın düğümleri (Karar.dugum alanında görünür)
  D1  Algı verisi yok veya eski                -> DUR
  D2  Eğim, durma sınırını aşıyor              -> DUR
  D3  Robot bandının yakınında aşılamaz şey var -> yan taraf boşsa DON_SOL/DON_SAG, yoksa DUR
  D4  Hiçbir sektörde geçerli koridor yok       -> DUR
  D5  Orta sektör temiz ve hedef öndeyse        -> DUZ
  D6  Skorla sektör seç + histerezis            -> DUZ / HAFIF_SOL / SOL / HAFIF_SAG / SAG
  Hız her zaman min(v_algı, v_eğim) olur.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# ---------------------------------------------------------------- sınıflar
SINIFLAR = [
    "yaya_zemini",              # 0
    "arac_yolu",                # 1
    "dogal_zemin",              # 2
    "su_camur",                 # 3
    "kaldirim_kenari_basamak",  # 4
    "cukur",                    # 5
    "engel",                    # 6
    "gokyuzu_diger",            # 7  ufuk altında görünüyorsa duvar/bina/çit demektir
]
# Beyaz liste mantığı: açıkça zemin olmayan her şey aşılamaz.
MALIYET = np.array([0.0, 0.5, 0.3, 0.8, 1.0, 1.0, 1.0, 1.0], np.float32)
ASILAMAZ = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
KACINILACAK = np.array([0, 0, 0, 1, 0, 0, 0, 0], bool)

GIRDI_HW = (320, 512)
ORTALAMA = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Eylem(str, Enum):
    DUZ = "DUZ"
    HAFIF_SOL = "HAFIF_SOL"
    SOL = "SOL"
    HAFIF_SAG = "HAFIF_SAG"
    SAG = "SAG"
    DON_SOL = "DON_SOL"   # yerinde dönüş (hız 0)
    DON_SAG = "DON_SAG"
    DUR = "DUR"


@dataclass
class Ayarlar:
    # --- görüntü geometrisi (kameraya göre kalibre edin)
    n_sektor: int = 5
    roi_ust: float = 0.45            # görüntünün bu oranından aşağısı kullanılır (ufuk altı)
    alt_kirp: float = 0.0            # robotun kendi gövdesi görünüyorsa alttan kırpılacak oran
    satir_doluluk_esigi: float = 0.15  # sektör satırının bu kadarı aşılamazsa satır "dolu"
    yakin_bolge: float = 0.20        # ROI'nin alttaki bu kısmı "yakın" sayılır
    robot_bandi: float = 0.40        # görüntü ortasında robot genişliğine denk gelen oran
    yakin_engel_esigi: float = 0.04  # yakın bandın bu kadarı aşılamazsa acil durum

    # --- karar eşikleri
    min_serbest_gecerli: float = 0.25  # bundan kısa koridorlu sektör aday olamaz
    min_serbest_duz: float = 0.55      # D5 kısa yolu için
    max_maliyet_duz: float = 0.35
    max_hedef_sapma_duz: float = 0.3
    yerinde_donebilir: bool = True     # diferansiyel sürüşte True, Ackermann'da False

    # --- skor ağırlıkları
    w_serbest: float = 1.0
    w_maliyet: float = 0.6
    w_hedef: float = 0.4
    w_yakinlik: float = 0.3

    # --- yumuşatma ve histerezis
    ema_alfa: float = 0.5          # 1 = yumuşatma yok
    degisim_marji: float = 0.10
    degisim_kare: int = 3

    # --- hız (m/s)
    v_max: float = 1.0
    v_min: float = 0.2
    kacinma_carpani: float = 0.6   # seçilen sektörde su/çamur varsa
    kacinma_esigi: float = 0.05
    donus_cezasi: float = 0.4      # tam direksiyonda hız (1 - 0.4) ile çarpılır

    # --- eğim (derece, + = yokuş yukarı)
    egim_yavaslama_baslangic: float = 5.0
    egim_max_cikis: float = 15.0
    egim_max_inis: float = 12.0
    egim_dur: float = 20.0
    v_egim_min: float = 0.25

    # --- zamanlama
    max_kare_yasi: float = 0.3     # s


@dataclass
class Karar:
    eylem: Eylem
    hiz: float
    direksiyon: float
    dugum: str
    sebep: str
    secilen_sektor: int | None = None
    skorlar: list[float] = field(default_factory=list)
    egim: float | None = None
    v_algi: float | None = None
    v_egim: float | None = None


# ---------------------------------------------------------------- IMU
class EgimFiltresi:
    """
    Tamamlayıcı filtre ile eğim (pitch) kestirimi. Sonuç derece, + = burun yukarı.

    Eksenler: x ileri, y sol, z yukarı (REP-103).
    burun_yukari_hiz: burnun yukarı kalkma hızı (rad/s). REP-103 IMU'da bu -gyro.y olur.
    ileri_ivme: odometriden gelen ileri ivme (m/s^2). Verilirse ivmelenmenin
                eğim gibi okunması engellenir. Verilmezse hızlanırken eğim kayar.
    """

    def __init__(self, alfa: float = 0.98):
        self.alfa = alfa
        self.egim: float | None = None
        self.t: float | None = None

    def guncelle(self, ax, ay, az, burun_yukari_hiz, t, ileri_ivme: float = 0.0) -> float:
        ax = ax - ileri_ivme
        acc_egim = float(np.degrees(np.arctan2(ax, np.hypot(ay, az))))
        if self.egim is None:
            self.egim, self.t = acc_egim, t
            return self.egim
        dt = float(np.clip(t - self.t, 1e-4, 0.1))
        self.t = t
        tahmin = self.egim + float(np.degrees(burun_yukari_hiz)) * dt
        g = float(np.sqrt(ax * ax + ay * ay + az * az))
        alfa = self.alfa if abs(g - 9.81) / 9.81 < 0.1 else 0.995  # sarsıntıda jiroya güven
        self.egim = alfa * tahmin + (1 - alfa) * acc_egim
        return self.egim


def egim_hiz_limiti(egim: float, ay: Ayarlar) -> float:
    e = abs(egim)
    if e >= ay.egim_dur:
        return 0.0
    if e <= ay.egim_yavaslama_baslangic:
        return ay.v_max
    limit = ay.egim_max_cikis if egim >= 0 else ay.egim_max_inis
    if e >= limit:
        return ay.v_egim_min
    oran = (e - ay.egim_yavaslama_baslangic) / (limit - ay.egim_yavaslama_baslangic)
    return ay.v_max - oran * (ay.v_max - ay.v_egim_min)


# ---------------------------------------------------------------- özellikler
@dataclass
class Ozellikler:
    serbest: np.ndarray        # [n] 0-1, alttan ilk dolu satıra kadar koridor uzunluğu
    maliyet: np.ndarray        # [n] ortalama sınıf maliyeti
    yakinlik: np.ndarray       # [n] 0-1, en yakın aşılamaz pikselin göreli yakınlığı
    kacinma: np.ndarray        # [n] su/çamur oranı
    yakin_sektor_dolu: np.ndarray  # [n] bool, sektörün yakın bandında aşılamaz var mı
    robot_bandi_dolu: bool
    robot_bandi_oran: float


def ozellik_cikar(sinif: np.ndarray, ters_derinlik: np.ndarray, ay: Ayarlar) -> Ozellikler:
    s = np.asarray(sinif).squeeze().astype(np.int64)
    d = np.asarray(ters_derinlik, np.float32).squeeze()
    if d.shape != s.shape:
        raise ValueError(f"sinif {s.shape} ve ters_derinlik {d.shape} boyutları farklı")
    s = np.clip(s, 0, len(SINIFLAR) - 1)
    H, W = s.shape
    y0 = int(H * ay.roi_ust)
    y1 = H - int(H * ay.alt_kirp)
    s, d = s[y0:y1], d[y0:y1]
    h = s.shape[0]

    lo, hi = np.percentile(d, [5, 95])
    dn = np.clip((d - lo) / (hi - lo + 1e-6), 0.0, 1.0)  # 1 = yakın

    asilamaz = ASILAMAZ[s]
    maliyet = MALIYET[s]
    kacinma = KACINILACAK[s]
    yakin_y = h - max(1, int(h * ay.yakin_bolge))

    n = ay.n_sektor
    serbest = np.zeros(n, np.float32)
    ort_mal = np.zeros(n, np.float32)
    yakinlik = np.zeros(n, np.float32)
    kac = np.zeros(n, np.float32)
    yakin_dolu = np.zeros(n, bool)
    for k in range(n):
        x0, x1 = k * W // n, (k + 1) * W // n
        e = asilamaz[:, x0:x1]
        satir_dolu = e.mean(axis=1) > ay.satir_doluluk_esigi
        alttan = np.flatnonzero(satir_dolu[::-1])
        serbest[k] = (alttan[0] if alttan.size else h) / h
        ort_mal[k] = maliyet[:, x0:x1].mean()
        if alttan.size:  # koridoru kesen ilk dolu satırdaki engelin göreli yakınlığı
            r = h - 1 - alttan[0]
            yakinlik[k] = dn[r, x0:x1][e[r]].mean()
        kac[k] = kacinma[:, x0:x1].mean()
        yakin_dolu[k] = e[yakin_y:].mean() > ay.yakin_engel_esigi

    bx0 = int(W * (0.5 - ay.robot_bandi / 2))
    bx1 = int(W * (0.5 + ay.robot_bandi / 2))
    bant_oran = float(asilamaz[yakin_y:, bx0:bx1].mean())
    return Ozellikler(serbest, ort_mal, yakinlik, kac, yakin_dolu,
                      bant_oran > ay.yakin_engel_esigi, bant_oran)


# ---------------------------------------------------------------- karar ağacı
class KararAgaci:
    def __init__(self, ayarlar: Ayarlar | None = None):
        self.ay = ayarlar or Ayarlar()
        if self.ay.n_sektor % 2 == 0:
            raise ValueError("n_sektor tek sayı olmalı")
        n = self.ay.n_sektor
        self.orta = n // 2
        # sektör merkezlerinin yönü: + sol, - sağ
        self.yonler = np.array([1 - 2 * (k + 0.5) / n for k in range(n)], np.float32)
        self.yonler_norm = self.yonler / np.abs(self.yonler).max()
        self.sifirla()

    def sifirla(self):
        self.mevcut = self.orta
        self.aday: int | None = None
        self.aday_sayac = 0
        self._ema: dict[str, np.ndarray] | None = None

    # -- yardımcılar
    def _yumusat(self, o: Ozellikler) -> dict[str, np.ndarray]:
        yeni = {"serbest": o.serbest, "maliyet": o.maliyet,
                "yakinlik": o.yakinlik, "kacinma": o.kacinma}
        if self._ema is None:
            self._ema = {k: v.copy() for k, v in yeni.items()}
        else:
            a = self.ay.ema_alfa
            for k, v in yeni.items():
                self._ema[k] = a * v + (1 - a) * self._ema[k]
        return self._ema

    def _skorla(self, f: dict[str, np.ndarray], hedef_yon: float) -> np.ndarray:
        ay = self.ay
        return (ay.w_serbest * f["serbest"]
                - ay.w_maliyet * f["maliyet"]
                - ay.w_hedef * np.abs(self.yonler - hedef_yon) / 2
                - ay.w_yakinlik * f["yakinlik"])

    def _eylem(self, k: int) -> Eylem:
        fark = k - self.orta
        if fark == 0:
            return Eylem.DUZ
        if fark < 0:
            return Eylem.HAFIF_SOL if fark == -1 else Eylem.SOL
        return Eylem.HAFIF_SAG if fark == 1 else Eylem.SAG

    def _hiz(self, f, k: int, v_egim: float, direksiyon: float) -> tuple[float, float]:
        ay = self.ay
        oran = np.clip((f["serbest"][k] - ay.min_serbest_gecerli)
                       / (1 - ay.min_serbest_gecerli), 0, 1)
        v = ay.v_min + oran * (ay.v_max - ay.v_min)
        if f["kacinma"][k] > ay.kacinma_esigi:
            v *= ay.kacinma_carpani
        v *= 1 - ay.donus_cezasi * abs(direksiyon)
        return float(v), float(min(v, v_egim))

    def _dur(self, dugum, sebep, egim, v_egim, skorlar=None) -> Karar:
        return Karar(Eylem.DUR, 0.0, 0.0, dugum, sebep, None,
                     list(map(float, skorlar)) if skorlar is not None else [],
                     egim, 0.0, v_egim)

    # -- ana fonksiyon
    def karar_ver(self, sinif, ters_derinlik, egim: float = 0.0, hedef_yon: float = 0.0,
                  kare_zamani: float | None = None, simdi: float | None = None) -> Karar:
        ay = self.ay
        hedef_yon = float(np.clip(hedef_yon, -1, 1))
        v_egim = egim_hiz_limiti(egim, ay)

        # D1 algı verisi
        if sinif is None or ters_derinlik is None:
            return self._dur("D1", "algı verisi yok", egim, v_egim)
        if kare_zamani is not None:
            simdi = time.monotonic() if simdi is None else simdi
            if simdi - kare_zamani > ay.max_kare_yasi:
                return self._dur("D1", f"kare eski ({simdi - kare_zamani:.2f} s)", egim, v_egim)

        # D2 eğim
        if v_egim <= 0.0:
            return self._dur("D2", f"eğim çok dik ({egim:.1f}°)", egim, v_egim)

        o = ozellik_cikar(sinif, ters_derinlik, ay)
        f = self._yumusat(o)
        skor = self._skorla(f, hedef_yon)

        # D3 yakın engel (ham veriyle)
        if o.robot_bandi_dolu:
            self.aday, self.aday_sayac = None, 0
            if ay.yerinde_donebilir:
                adaylar = [k for k in range(ay.n_sektor)
                           if k != self.orta and not o.yakin_sektor_dolu[k]
                           and o.serbest[k] >= ay.min_serbest_gecerli]
                if adaylar:
                    k = max(adaylar, key=lambda i: skor[i])
                    self.mevcut = k
                    sol = k < self.orta
                    return Karar(Eylem.DON_SOL if sol else Eylem.DON_SAG, 0.0,
                                 1.0 if sol else -1.0, "D3",
                                 f"yakın engel (bant %{o.robot_bandi_oran*100:.0f}), "
                                 f"yerinde dönüş -> sektör {k}",
                                 k, list(map(float, skor)), egim, 0.0, v_egim)
            return self._dur("D3", f"yakın engel (bant %{o.robot_bandi_oran*100:.0f}), kaçış yok",
                             egim, v_egim, skor)

        # D4 geçerli koridor
        gecerli = o.serbest >= ay.min_serbest_gecerli
        if not gecerli.any():
            self.aday, self.aday_sayac = None, 0
            return self._dur("D4", "hiçbir sektörde geçerli koridor yok", egim, v_egim, skor)

        # D5 orta temiz ve hedef önde
        m = self.orta
        if (gecerli[m] and f["serbest"][m] >= ay.min_serbest_duz
                and f["maliyet"][m] <= ay.max_maliyet_duz
                and abs(hedef_yon) <= ay.max_hedef_sapma_duz):
            self.mevcut, self.aday, self.aday_sayac = m, None, 0
            v_algi, v = self._hiz(f, m, v_egim, 0.0)
            return Karar(Eylem.DUZ, v, 0.0, "D5", "orta koridor temiz",
                         m, list(map(float, skor)), egim, v_algi, v_egim)

        # D6 skor + histerezis
        skor_g = np.where(gecerli, skor, -np.inf)
        en_iyi = int(np.argmax(skor_g))
        if not gecerli[self.mevcut]:
            self.mevcut, self.aday, self.aday_sayac = en_iyi, None, 0
            sebep = f"mevcut sektör geçersiz, sektör {en_iyi}"
        elif en_iyi != self.mevcut and skor_g[en_iyi] > skor_g[self.mevcut] + ay.degisim_marji:
            if self.aday == en_iyi:
                self.aday_sayac += 1
            else:
                self.aday, self.aday_sayac = en_iyi, 1
            if self.aday_sayac >= ay.degisim_kare:
                self.mevcut, self.aday, self.aday_sayac = en_iyi, None, 0
                sebep = f"sektör {en_iyi} daha iyi, geçildi"
            else:
                sebep = f"sektör {en_iyi} aday ({self.aday_sayac}/{ay.degisim_kare})"
        else:
            self.aday, self.aday_sayac = None, 0
            sebep = f"sektör {self.mevcut} korunuyor"

        k = self.mevcut
        direksiyon = float(self.yonler_norm[k])
        v_algi, v = self._hiz(f, k, v_egim, direksiyon)
        return Karar(self._eylem(k), v, direksiyon, "D6", sebep,
                     k, list(map(float, skor)), egim, v_algi, v_egim)


# ---------------------------------------------------------------- model
class SegModel:
    """
    ONNX modelini çalıştırır. Kartta TIDL kullanacaksanız providers listesini
    ve derlenmiş artefakt ayarlarını ona göre verin.
    Ön işleme eğitimdekiyle birebir aynı olmalı (düz resize mı, kırpma mı, kontrol edin).
    """

    def __init__(self, yol: str, providers: list | None = None):
        import onnxruntime as ort
        self.oturum = ort.InferenceSession(yol, providers=providers or ["CPUExecutionProvider"])
        self.girdi_adi = self.oturum.get_inputs()[0].name
        self.cikti_adlari = [c.name for c in self.oturum.get_outputs()]

    @staticmethod
    def onisle(bgr: np.ndarray) -> np.ndarray:
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (GIRDI_HW[1], GIRDI_HW[0]), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255.0 - ORTALAMA) / STD
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def __call__(self, bgr: np.ndarray):
        cikti = self.oturum.run(None, {self.girdi_adi: self.onisle(bgr)})
        d = dict(zip(self.cikti_adlari, cikti))
        return d.get("sinif", cikti[0]), d.get("ters_derinlik", cikti[1])


# ---------------------------------------------------------------- hata ayıklama görseli
RENKLER = np.array([  # BGR
    [80, 200, 80], [160, 160, 160], [60, 140, 60], [140, 80, 20],
    [0, 200, 255], [0, 0, 180], [0, 0, 255], [120, 60, 60]], np.uint8)


def ciz(bgr: np.ndarray, sinif: np.ndarray, karar: Karar, ay: Ayarlar) -> np.ndarray:
    import cv2
    s = np.asarray(sinif).squeeze().astype(np.int64)
    img = cv2.resize(bgr, (s.shape[1], s.shape[0]))
    img = cv2.addWeighted(img, 0.5, RENKLER[np.clip(s, 0, 7)], 0.5, 0)
    H, W = s.shape
    y0 = int(H * ay.roi_ust)
    cv2.line(img, (0, y0), (W, y0), (255, 255, 255), 1)
    for k in range(1, ay.n_sektor):
        x = k * W // ay.n_sektor
        cv2.line(img, (x, y0), (x, H), (255, 255, 255), 1)
    if karar.secilen_sektor is not None:
        k = karar.secilen_sektor
        cv2.rectangle(img, (k * W // ay.n_sektor, y0), ((k + 1) * W // ay.n_sektor - 1, H - 1),
                      (0, 255, 255), 2)
    yazi = f"{karar.dugum} {karar.eylem.value} v={karar.hiz:.2f} d={karar.direksiyon:+.2f}"
    cv2.putText(img, yazi, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, karar.sebep[:70], (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img


# ---------------------------------------------------------------- örnek döngü
def calistir(model_yolu: str, kamera: int | str = 0, goster: bool = True):
    import cv2
    ay = Ayarlar()
    model = SegModel(model_yolu)
    agac = KararAgaci(ay)
    cap = cv2.VideoCapture(kamera)
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        t = time.monotonic()
        sinif, ters = model(kare)
        egim = 0.0  # buraya EgimFiltresi.egim gelecek
        karar = agac.karar_ver(sinif, ters, egim=egim, hedef_yon=0.0, kare_zamani=t)
        print(f"{karar.dugum} {karar.eylem.value:9s} v={karar.hiz:.2f} "
              f"d={karar.direksiyon:+.2f} | {karar.sebep}")
        if goster:
            cv2.imshow("karar", ciz(kare, sinif, karar, ay))
            if cv2.waitKey(1) == 27:
                break
    cap.release()


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("kullanım: python gemstone_karar.py model.onnx [kamera_id|video]")
        sys.exit(1)
    kaynak = sys.argv[2] if len(sys.argv) > 2 else 0
    calistir(sys.argv[1], int(kaynak) if str(kaynak).isdigit() else kaynak)
