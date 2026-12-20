"""Hat takibi: aracı enerji hattı boyunca kendisi götüren ve her direkte inceleme yaptıran özerklik katmanı.

Girdi: hat haritası (direklerin eve göre konumu), otopilot telemetrisi (MAVLink) ve kare kare tespitler.
Çıktı: GUIDED hedef noktaları (DO_REPOSITION) ve olay metinleri.

Yönlendirme (pure pursuit): araç hattın üzerine izdüşürülür (hat boyunca uzaklık s, yanal sapma e);
hedef nokta hattın ILERI_BAKIS metre ilerisi, hattın sağına YAN_MESAFE kadar kaydırılmış noktadır.
Hedef her saniye yenilenir; yapay zekâ durursa yeni hedef gitmez ve otopilot son noktada bekler.

Görsel düzeltme: kamerada direk kararlı biçimde görülünce direğin kadrajdaki yatay konumundan hattın
araca göre yanal konumu kestirilir (dik bakış yaklaşımı: zemin genişliği = 2 h tan(YGA/2)) ve haritanın
yanal hatası (delta) düşük kazançla güncellenir; |delta| sınırlıdır, harita kayması ancak bu kadar düzeltilir.

Durumlar:
  BEKLE     ARM ve kalkış irtifası beklenir (VTOL kalkışı AUTO görevinin ilk adımıdır)
  TAKIP     hat boyunca ilerleme
  YAKLASMA  sıradaki direğin inceleme noktasına (direğin YAN_MESAFE yanı) gidiş
  INCELEME  noktada asılı kalma, burnu direğe çevirme, izolatörleri sayma
            izolatör görülmezse bir kez daha yakından bakılır, yine görülmezse "şüpheli" işaretlenir
  BITTI     hat sonu: eve dönüş (RTL)
"""
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from mavlink_mini import COPTER_MODLARI, PLANE_MODLARI

DIREK, IZOLATOR = 0, 1
YER_YARICAPI = 6378137.0


def hat_dosyasi_oku(yol):
    """Her satır: 'kuzey_m dogu_m' (eve göre). '#' ile başlayan satırlar açıklamadır."""
    noktalar = []
    for satir in Path(yol).read_text(encoding="utf-8").splitlines():
        satir = satir.split("#")[0].strip()
        if satir:
            k, d = satir.split()[:2]
            noktalar.append((float(k), float(d)))
    if len(noktalar) < 2:
        raise ValueError(f"{yol}: en az iki direk gerekir")
    return noktalar


class HatHaritasi:
    """Direkleri birleştiren kırık çizgi (yerel kuzey-doğu düzlemi, metre)."""

    def __init__(self, direkler):
        self.direkler = list(direkler)
        self.s_direk = [0.0]
        for (k1, d1), (k2, d2) in zip(self.direkler, self.direkler[1:]):
            self.s_direk.append(self.s_direk[-1] + math.hypot(k2 - k1, d2 - d1))
        self.uzunluk = self.s_direk[-1]

    def izdusur(self, k, d):
        """(s, e, kesit_no): hat boyunca uzaklık, yanal sapma (+ hattın sağı), en yakın kesit."""
        en_iyi = None
        for i, ((k1, d1), (k2, d2)) in enumerate(zip(self.direkler, self.direkler[1:])):
            dk, dd = k2 - k1, d2 - d1
            boy = math.hypot(dk, dd)
            u = max(0.0, min(1.0, ((k - k1) * dk + (d - d1) * dd) / (boy * boy)))
            pk, pd = k1 + u * dk, d1 + u * dd
            uzak = math.hypot(k - pk, d - pd)
            if en_iyi is None or uzak < en_iyi[0]:
                # sağ normal (kuzey-doğu düzleminde yön (dk, dd) için sağ: (-dd, dk))
                e = ((k - pk) * -dd + (d - pd) * dk) / boy
                en_iyi = (uzak, self.s_direk[i] + u * boy, e, i)
        return en_iyi[1], en_iyi[2], en_iyi[3]

    def nokta(self, s, yan=0.0):
        """Hat boyunca s metredeki nokta, hattın sağına yan metre kaydırılmış; ve hattın o noktadaki yönü (derece)."""
        s = max(0.0, min(self.uzunluk, s))
        for i in range(len(self.direkler) - 1):
            if s <= self.s_direk[i + 1] or i == len(self.direkler) - 2:
                (k1, d1), (k2, d2) = self.direkler[i], self.direkler[i + 1]
                boy = self.s_direk[i + 1] - self.s_direk[i]
                u = (s - self.s_direk[i]) / boy
                nk, nd = -(d2 - d1) / boy, (k2 - k1) / boy
                return (k1 + u * (k2 - k1) + yan * nk, d1 + u * (d2 - d1) + yan * nd,
                        math.degrees(math.atan2(d2 - d1, k2 - k1)) % 360.0)

    def direk_yan_noktasi(self, j, yan):
        """j. direğin yan metre sağındaki inceleme noktası (komşu kesitlerin ortalama normali)."""
        ks, ds = 0.0, 0.0
        for a, b in ((j - 1, j), (j, j + 1)):
            if 0 <= a and b < len(self.direkler):
                (k1, d1), (k2, d2) = self.direkler[a], self.direkler[b]
                boy = math.hypot(k2 - k1, d2 - d1)
                ks, ds = ks - (d2 - d1) / boy, ds + (k2 - k1) / boy
        n = math.hypot(ks, ds) or 1.0
        k, d = self.direkler[j]
        return k + yan * ks / n, d + yan * ds / n


def ne_den_enlem_boylam(ev_enlem, ev_boylam, k, d):
    return (ev_enlem + math.degrees(k / YER_YARICAPI),
            ev_boylam + math.degrees(d / (YER_YARICAPI * math.cos(math.radians(ev_enlem)))))


def enlem_boylamdan_ne(ev_enlem, ev_boylam, enlem, boylam):
    return (math.radians(enlem - ev_enlem) * YER_YARICAPI,
            math.radians(boylam - ev_boylam) * YER_YARICAPI * math.cos(math.radians(ev_enlem)))


@dataclass
class HatTakipAyarlari:
    arac: str = "plane"
    ucus_irtifa: float = 25.0     # m, eve göre (dağıtım direkleri ~10-12 m)
    kalkis_irtifa: float = 18.0   # bu irtifadan sonra yönetim devralınır
    yan_mesafe: float = 8.0       # m, hattın sağında güvenli uzaklık
    ileri_bakis: float = 30.0     # m, pure pursuit hedef uzaklığı
    yaklasma: float = 35.0        # m, sıradaki direğe bu kadar kala YAKLASMA
    varis: float = 4.0            # m, inceleme noktasına varış toleransı
    varis_hizi: float = 1.0       # m/s, varış sayılması için aracın yavaşlamış olması gerekir
    inceleme_suresi: float = 6.0  # sn
    yeniden_yan_orani: float = 0.6  # ikinci bakışta yan mesafe bu oranla kısalır
    hedef_araligi: float = 1.0    # sn, GUIDED hedef yenileme
    esik_direk: float = 0.40
    esik_izolator: float = 0.35
    onay_kare: int = 3
    min_izolator_kare: int = 2    # incelemede izolatör görülen en az kare sayısı
    goruntu_yatay_aci: float = 70.0
    delta_kazanc: float = 0.15
    delta_sinir: float = 3.0      # m, görüntünün haritayı en çok düzeltebileceği yanal kayma
    telemetri_zaman_asimi: float = 2.0


@dataclass
class HatTakipDurumu:
    durum: str = "BEKLE"
    sira_direk: int = 0           # incelenecek sıradaki direk
    delta: float = 0.0            # m, harita yanal düzeltmesi (+ hat haritaya göre sağda)
    s: float = 0.0
    e: float = 0.0
    seri_direk: int = 0
    inceleme_basi: float = 0.0
    inceleme_kare: int = 0
    inceleme_izolator: int = 0
    inceleme_en_iyi: float = 0.0
    yeniden_bakiliyor: bool = False
    son_hedef: float = 0.0
    son_hedef_nokta: tuple = None
    sonuclar: list = field(default_factory=list)  # (direk, sonuç, izolatör sayısı, en iyi skor)


class HatTakip:
    def __init__(self, harita: HatHaritasi, ayar: HatTakipAyarlari = HatTakipAyarlari(), mavlink=None):
        self.h = harita
        self.a = ayar
        self.d = HatTakipDurumu()
        self.mav = mavlink
        self.modlar = PLANE_MODLARI if ayar.arac == "plane" else COPTER_MODLARI
        self.ev = None

    def _olay(self, metin):
        if self.mav:
            self.mav.durum_metni(f"hattat: {metin}")
        return metin

    def _hedef(self, k, d, simdi, zorla=False):
        """GUIDED hedefini yalnız değiştiğinde yeniler. ArduPlane her DO_REPOSITION'da VTOL yaklaşmasını baştan
        kurar; sabit hedefi (inceleme noktası) her saniye göndermek aracın frenini bozup hedefi aşmasına yol açıyordu."""
        if not self.mav or self.ev is None:
            return
        onceki = self.d.son_hedef_nokta
        degisti = onceki is None or math.hypot(k - onceki[0], d - onceki[1]) > 1.5
        if zorla or (degisti and simdi - self.d.son_hedef >= self.a.hedef_araligi) or simdi - self.d.son_hedef >= 10.0:
            enlem, boylam = ne_den_enlem_boylam(*self.ev, k, d)
            self.mav.yeniden_konumlan(enlem, boylam, self.a.ucus_irtifa)
            self.d.son_hedef, self.d.son_hedef_nokta = simdi, (k, d)

    def _gorsel_duzeltme(self, direkler, W, irtifa):
        """Kararlı görülen direğin kadrajdaki yatay konumundan haritanın yanal hatasını günceller."""
        if self.d.seri_direk < self.a.onay_kare or not direkler:
            return
        en_iyi = max(direkler, key=lambda t: t[4])
        zemin = 2.0 * max(irtifa, 1.0) * math.tan(math.radians(self.a.goruntu_yatay_aci / 2))
        olculen = ((en_iyi[0] + en_iyi[2]) / 2 / W - 0.5) * zemin  # hattın araca göre yanal konumu (+ sağ)
        beklenen = -self.d.e  # araç düzeltilmiş hattın e metre sağındaysa hat aracın e metre solundadır
        self.d.delta += self.a.delta_kazanc * (olculen - beklenen)
        self.d.delta = max(-self.a.delta_sinir, min(self.a.delta_sinir, self.d.delta))

    def guncelle(self, tespitler, W, H, simdi=None):
        """Döndürür: (durum, olay metni ya da None)."""
        simdi = time.time() if simdi is None else simdi
        t = self.mav.telemetri if self.mav else None
        if t is None or not t.taze(self.a.telemetri_zaman_asimi):
            return f"{self.d.durum} (telemetri yok)", None
        if self.ev is None:
            if t.ev_enlem is None:
                return f"{self.d.durum} (ev konumu bekleniyor)", None
            self.ev = (t.ev_enlem, t.ev_boylam)

        direkler = [x for x in tespitler if x[5] == DIREK and x[4] >= self.a.esik_direk]
        izolatorler = [x for x in tespitler if x[5] == IZOLATOR and x[4] >= self.a.esik_izolator]
        self.d.seri_direk = self.d.seri_direk + 1 if direkler else 0
        k, d = enlem_boylamdan_ne(*self.ev, t.enlem, t.boylam)
        # harita delta kadar sağa kaymış kabul edilir: aracın kaymış hatta göre konumu
        self.d.s, e_harita, _ = self.h.izdusur(k, d)
        self.d.e = e_harita - self.d.delta
        yan = self.a.yan_mesafe + self.d.delta
        olay = None

        if self.d.durum == "BEKLE":
            if t.silahli and t.irtifa_goreli >= self.a.kalkis_irtifa:
                self.d.durum = "TAKIP"
                # en yakın direği atlama: aracın gerisinde kalanlar incelenmiş sayılmaz, sıradaki öndeki direk
                self.d.sira_direk = next((j for j, sj in enumerate(self.h.s_direk) if sj > self.d.s - 1.0),
                                         len(self.h.direkler))
                olay = self._olay(f"hat takibi basladi ({len(self.h.direkler)} direk, {self.h.uzunluk:.0f} m)")
                hk, hd, _ = self.h.nokta(self.d.s + self.a.ileri_bakis, yan)
                self._hedef(hk, hd, simdi, zorla=True)
            return self.d.durum, olay

        if self.d.durum == "TAKIP":
            self._gorsel_duzeltme(direkler, W, t.irtifa_goreli)
            if self.d.sira_direk >= len(self.h.direkler):
                if self.d.s >= self.h.uzunluk - self.a.varis:
                    self.d.durum = "BITTI"
                    if self.mav:
                        self.mav.mod_degistir(self.modlar["RTL"])
                    tamam = sum(1 for r in self.d.sonuclar if r[1] == "dogrulandi")
                    return self.d.durum, self._olay(f"hat bitti: {tamam}/{len(self.d.sonuclar)} direk dogrulandi, RTL")
            elif self.h.s_direk[self.d.sira_direk] - self.d.s <= self.a.yaklasma:
                self.d.durum = "YAKLASMA"
                olay = self._olay(f"direk {self.d.sira_direk + 1}/{len(self.h.direkler)} yaklasiliyor")
            hk, hd, _ = self.h.nokta(self.d.s + self.a.ileri_bakis, yan)
            self._hedef(hk, hd, simdi)
            return self.d.durum, olay

        j = self.d.sira_direk
        if self.d.durum not in ("YAKLASMA", "INCELEME") or j >= len(self.h.direkler):
            return self.d.durum, None
        yan_inceleme = yan * (self.a.yeniden_yan_orani if self.d.yeniden_bakiliyor else 1.0)
        ik, idk = self.h.direk_yan_noktasi(j, yan_inceleme)  # inceleme noktası (yerel)

        if self.d.durum == "YAKLASMA":
            self._hedef(ik, idk, simdi)
            if math.hypot(k - ik, d - idk) <= self.a.varis and t.hiz <= self.a.varis_hizi:
                self.d.durum = "INCELEME"
                self.d.inceleme_basi = simdi
                self.d.inceleme_kare = self.d.inceleme_izolator = 0
                self.d.inceleme_en_iyi = 0.0
                pk, pd = self.h.direkler[j]
                yon = math.degrees(math.atan2(pd - d, pk - k)) % 360.0
                if self.mav:
                    self.mav.burnu_cevir(yon, goreli=False)
                olay = self._olay(f"direk {j + 1}: inceleme, burun {yon:.0f} derece")
            return self.d.durum, olay

        if self.d.durum == "INCELEME":
            self._hedef(ik, idk, simdi)
            if izolatorler:
                self.d.inceleme_kare += 1
                self.d.inceleme_izolator = max(self.d.inceleme_izolator, len(izolatorler))
                self.d.inceleme_en_iyi = max(self.d.inceleme_en_iyi, max(x[4] for x in izolatorler))
            if simdi - self.d.inceleme_basi < self.a.inceleme_suresi:
                return self.d.durum, None
            if self.d.inceleme_kare >= self.a.min_izolator_kare:
                sonuc = "dogrulandi"
            elif not self.d.yeniden_bakiliyor:
                self.d.yeniden_bakiliyor = True
                self.d.durum = "YAKLASMA"
                return self.d.durum, self._olay(f"direk {j + 1}: izolator gorulemedi, yakindan yeniden bakiliyor")
            else:
                sonuc = "supheli"
            self.d.sonuclar.append((j + 1, sonuc, self.d.inceleme_izolator, round(self.d.inceleme_en_iyi, 2)))
            self.d.yeniden_bakiliyor = False
            self.d.sira_direk += 1
            self.d.durum = "TAKIP"
            ek = f"{self.d.inceleme_izolator} izolator, en iyi {self.d.inceleme_en_iyi:.2f}" if sonuc == "dogrulandi" \
                else "elle kontrol gerekli"
            hk, hd, _ = self.h.nokta(self.h.s_direk[j] + self.a.ileri_bakis, yan)
            self._hedef(hk, hd, simdi, zorla=True)
            return self.d.durum, self._olay(f"direk {j + 1}: {sonuc} ({ek})")

    def ozet(self):
        """Ekrana yazılacak kısa durum satırı."""
        toplam = len(self.h.direkler)
        return (f"direk {min(self.d.sira_direk + 1, toplam)}/{toplam} | hat {self.d.s:.0f}/{self.h.uzunluk:.0f} m | "
                f"yan sapma {self.d.e:+.1f} m | gorsel duzeltme {self.d.delta:+.1f} m")
