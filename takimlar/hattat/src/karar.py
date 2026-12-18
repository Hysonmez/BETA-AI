"""Karar katmanı: kare kare tespitleri uçuş komutuna çevirir.

Durumlar:
  TARAMA   hat boyunca ilerleme (otopilot görevde, AUTO)
  YAKLASMA direk görüldü; izolatörler kadrajın ortasına yaklaşıyor
  INCELEME izolatörler kararlı biçimde görüldü -> araç havada asılı (GUIDED; QuadPlane'de Q_GUIDED_MODE=1),
           burun izolatör kümesine çevrilir, INCELEME_SURESI boyunca kayıt
  sonra    TARAMA'ya dönülür (AUTO); aynı direk için tekrar durulmaz

Tek karelik yanlış tespitlerle aracın durmaması için bir nesne, art arda en az ONAY_KARE karede
görülmeden komut gönderilmez.
"""
import time
from dataclasses import dataclass, field

from mavlink_mini import COPTER_MODLARI, PLANE_MODLARI, MavlinkGonderici

DIREK, IZOLATOR = 0, 1


@dataclass
class KararAyarlari:
    arac: str = "plane"          # plane (QuadPlane VTOL) ya da copter
    esik_direk: float = 0.40
    esik_izolator: float = 0.35
    onay_kare: int = 3           # art arda görülme şartı
    merkez_payi: float = 0.25    # izolatör kümesi kadraj merkezinden en çok bu oranda uzak olmalı
    inceleme_suresi: float = 4.0  # sn
    bekleme_suresi: float = 8.0   # inceleme sonrası aynı direk için yeniden durmama süresi
    goruntu_yatay_aci: float = 70.0  # kameranın yatay görüş açısı (derece), burun düzeltmesi için


@dataclass
class KararDurumu:
    durum: str = "TARAMA"
    seri_direk: int = 0
    seri_izolator: int = 0
    inceleme_basi: float = 0.0
    son_inceleme: float = -1e9
    olaylar: list = field(default_factory=list)


class KararKatmani:
    def __init__(self, ayar: KararAyarlari = KararAyarlari(), mavlink: MavlinkGonderici = None):
        self.a = ayar
        self.d = KararDurumu()
        self.mav = mavlink
        self.modlar = PLANE_MODLARI if ayar.arac == "plane" else COPTER_MODLARI
        # QuadPlane'de GUIDED, Q_GUIDED_MODE=1 iken VTOL olarak asılı kalır ve CONDITION_YAW'a uyar
        # (QLOITER'da burun pilot kontrolündedir); Copter'da GUIDED zaten yerinde bekler.
        self.bekle_modu = self.modlar["GUIDED"]

    def _olay(self, metin):
        self.d.olaylar.append((time.time(), metin))
        if self.mav:
            self.mav.durum_metni(f"hattat: {metin}")

    def guncelle(self, tespitler, W, H, simdi=None):
        """tespitler: [x1,y1,x2,y2,skor,sinif]; döndürür: (durum, komut açıklaması ya da None)."""
        simdi = time.time() if simdi is None else simdi
        direkler = [t for t in tespitler if t[5] == DIREK and t[4] >= self.a.esik_direk]
        izolatorler = [t for t in tespitler if t[5] == IZOLATOR and t[4] >= self.a.esik_izolator]
        self.d.seri_direk = self.d.seri_direk + 1 if direkler else 0
        self.d.seri_izolator = self.d.seri_izolator + 1 if izolatorler else 0
        komut = None

        if self.d.durum == "INCELEME":
            if simdi - self.d.inceleme_basi >= self.a.inceleme_suresi:
                self.d.durum = "TARAMA"
                self.d.son_inceleme = simdi
                if self.mav:
                    self.mav.mod_degistir(self.modlar["AUTO"])
                komut = "AUTO (göreve devam)"
                self._olay("inceleme bitti, goreve devam")
            return self.d.durum, komut

        bekliyor = simdi - self.d.son_inceleme < self.a.bekleme_suresi
        if self.d.seri_direk >= self.a.onay_kare and self.d.durum == "TARAMA" and not bekliyor:
            self.d.durum = "YAKLASMA"
            self._olay("direk onaylandi")

        if self.d.durum == "YAKLASMA" and self.d.seri_izolator >= self.a.onay_kare:
            # izolatör kümesinin merkezi
            cx = sum((t[0] + t[2]) / 2 for t in izolatorler) / len(izolatorler)
            cy = sum((t[1] + t[3]) / 2 for t in izolatorler) / len(izolatorler)
            sapma_x, sapma_y = cx / W - 0.5, cy / H - 0.5
            if abs(sapma_x) <= self.a.merkez_payi and abs(sapma_y) <= self.a.merkez_payi:
                self.d.durum = "INCELEME"
                self.d.inceleme_basi = simdi
                donus = sapma_x * self.a.goruntu_yatay_aci
                if self.mav:
                    self.mav.mod_degistir(self.bekle_modu)
                    if abs(donus) > 3:
                        self.mav.burnu_cevir(donus)
                komut = f"GUIDED (asılı) + burun {donus:+.0f}°"
                self._olay(f"izolator kumesi merkezde, inceleme ({len(izolatorler)} izolator)")
        elif self.d.durum == "YAKLASMA" and self.d.seri_direk == 0 and self.d.seri_izolator == 0:
            self.d.durum = "TARAMA"
        return self.d.durum, komut
