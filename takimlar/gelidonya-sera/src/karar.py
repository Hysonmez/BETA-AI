"""Çevrimdışı risk tahmini ve ısıtıcı kararı. İnternet kullanmaz.

Tahmin: sensörün son 24 saatlik ölçümlerinden, önümüzdeki 6 ve 12 saatteki EN DÜŞÜK sıcaklığı tahmin eden
iki model (training/egit.py; hazır dosyalar model/ altındadır). Temkinli olmak için %10'luk alt tahmin kullanılır.
  - 6 saat içinde ürün eşiğine inecek   → "ÖNLEM ALIN"
  - 12 saat içinde eşiğe yaklaşacak     → "TAKİP EDİN"
Isıtıcı: ölçülen sıcaklık (eşik + açılış payı) altına inince açılır, (o + kapanış farkı) üstüne çıkınca kapanır.
Güvenlik: sensör okunamazsa, sera üst sınırı geçerse ya da acil düğmeye basılıysa ısıtıcı kapalıdır.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd

KLASOR = Path(__file__).resolve().parent
MODEL_KLASORU = KLASOR.parent / "model"


@dataclass
class Tahmin:
    min6_p10: float | None = None
    min6_p50: float | None = None
    min12_p10: float | None = None
    min12_p50: float | None = None
    seviye: str = "veri_bekleniyor"     # yok | takip | onlem | veri_bekleniyor
    mesaj: str = "Tahmin için 24 saatlik ölçüm birikmesi bekleniyor."


@dataclass
class IsiticiDurumu:
    acik: bool = False
    neden: str = "başlangıç"


class Tahminci:
    def __init__(self, klasor: Path = MODEL_KLASORU, ek: str = ""):
        import joblib
        self.modeller = {}
        for ufuk in (6, 12):
            yol = klasor / f"model_{ufuk}s{ek}.joblib"
            if yol.exists():
                self.modeller[ufuk] = joblib.load(yol)

    def hazir(self) -> bool:
        return len(self.modeller) == 2

    def ham_tahmin(self, saatlik_zaman, saatlik_sicaklik):
        """Saatlik serinin SON saatinden itibaren {ufuk: (p10, p50)} döndürür; özellik çıkarılamazsa None.

        Çıkarım burada olur: özellikler (ozellik.py) + iki bölüntü modeli (6 ve 12 saat), tamamı CPU'da."""
        from ozellik import ozellik_cikar
        X = ozellik_cikar(saatlik_zaman, saatlik_sicaklik)
        son = X.iloc[[-1]]
        if son.isna().any(axis=1).iloc[0]:
            return None
        sonuc = {}
        for ufuk, paket in self.modeller.items():
            Xs = son[paket["ozellikler"]]
            sonuc[ufuk] = (float(paket["p10"].predict(Xs)[0]), float(paket["p50"].predict(Xs)[0]))
        return sonuc

    def tahmin(self, zamanlar, sicakliklar, don_esik_c: float, temkin: float, takip_payi: float) -> Tahmin:
        if not self.hazir():
            return Tahmin(seviye="veri_bekleniyor", mesaj="Model dosyası yok: python3 training/egit.py ile model/ klasörü oluşturulmalı.")
        s = pd.Series(sicakliklar, index=pd.to_datetime(zamanlar), dtype=float).sort_index()
        saatlik = s.resample("h").mean().interpolate(limit=3)
        if len(saatlik.dropna()) < 25:
            return Tahmin()
        sonuc = self.ham_tahmin(saatlik.index, saatlik.to_numpy())
        if sonuc is None:
            return Tahmin()
        t = Tahmin(min6_p10=round(sonuc[6][0], 1), min6_p50=round(sonuc[6][1], 1),
                   min12_p10=round(sonuc[12][0], 1), min12_p50=round(sonuc[12][1], 1))
        if t.min6_p10 - temkin <= don_esik_c:
            t.seviye = "onlem"
            t.mesaj = (f"ÖNLEM ALIN: önümüzdeki 6 saatte sıcaklık {t.min6_p10:.1f} °C'ye kadar düşebilir "
                       f"(ürün eşiği {don_esik_c:.1f} °C). Isıtmayı hazırlayın.")
        elif t.min12_p10 - temkin <= don_esik_c + takip_payi:
            t.seviye = "takip"
            t.mesaj = (f"TAKİP EDİN: önümüzdeki 12 saatte sıcaklık {t.min12_p10:.1f} °C'ye inebilir; "
                       f"eşiğe ({don_esik_c:.1f} °C) yaklaşıyor.")
        else:
            t.seviye = "yok"
            t.mesaj = f"Don riski yok. 12 saatte beklenen en düşük {t.min12_p50:.1f} °C."
        return t


def isitici_karari(onceki: IsiticiDurumu, sicaklik: float | None, acilis_c: float, kapanis_farki: float,
                   ust_sinir: float, acil: bool, role_var: bool) -> IsiticiDurumu:
    if acil:
        return IsiticiDurumu(False, "acil durdurma düğmesi")
    if not role_var:
        return IsiticiDurumu(False, "röle bulunamadı")
    if sicaklik is None or not np.isfinite(sicaklik):
        return IsiticiDurumu(False, "sensör okunamadı (güvenlik)")
    if sicaklik >= ust_sinir:
        return IsiticiDurumu(False, f"üst sınır {ust_sinir:.0f} °C aşıldı (güvenlik)")
    if sicaklik < acilis_c:
        return IsiticiDurumu(True, f"{sicaklik:.1f} °C < açılış eşiği {acilis_c:.1f} °C")
    if onceki.acik and sicaklik < acilis_c + kapanis_farki:
        return IsiticiDurumu(True, f"ısınıyor: {acilis_c + kapanis_farki:.1f} °C'ye kadar açık")
    return IsiticiDurumu(False, "sıcaklık yeterli")
