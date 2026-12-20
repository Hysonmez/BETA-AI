"""SkyGuard-RL: çoklu nesne takibi ve hareket temelli İHA/kuş ayrımı.

Tek bir karede küçük bir İHA ile kuş birbirine çok benzer. Hareketleri ise farklıdır:
  * Kuş kanat çırpar: kutunun en/boy oranı ve alanı saniyede birkaç kez periyodik değişir.
    İHA katı bir gövdedir; kutusu yalnızca yavaş (uzaklaşma, dönme) değişir.
  * İHA havada asılı kalabilir; kuşların çok büyük kısmı duramaz, hep ilerler.
  * İHA yerinde dikey iner/çıkar ve sağa-sola kayıp aniden geri döner; kuş yay çizerek,
    gittiği yöne doğru döner.

Bu modül her tespite kalıcı bir kimlik (iz) verir, izin son birkaç saniyesindeki kutularını
tutar ve bu hareket özelliklerini hesaplar. Son karar, dedektörün iz boyunca ortalanmış
sınıf olasılığı ile hareket kanıtının toplamıdır (logit uzayında). Hareket kuralları
elle yazılmıştır ve eğitim gerektirmez; eşikler `hareket_ayar.json` ile değiştirilebilir.

Yalnızca NumPy kullanır; CPU'da kare başına < 1 ms.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Varsayılan eşikler. Kendi videolarınızda `canli.py --ozellik-csv` ile ölçüp ayarlayın.
VARSAYILAN_AYAR = {
    "eslesme_min_puan": 0.15,      # IoU + yakınlık puanı bundan küçükse eşleştirme yok
    "onay_kare": 3,                # iz bu kadar kare görülünce "onaylı" olur
    "kayip_sn": 1.0,               # bu kadar süre görülmeyen iz silinir
    "gecmis_sn": 3.0,              # hareket analizi için tutulan süre
    "min_analiz_kare": 12,         # bundan kısa izde hareket kanıtı kullanılmaz
    "asili_hiz": 0.6,              # gövde boyu/sn; bundan yavaşsa "asılı" sayılır
    "asili_oran_esik": 0.35,       # asılı geçen sürenin oranı bunu aşarsa İHA kanıtı
    "kanat_std_esik": 0.10,        # en/boy oranındaki hızlı salınım (log) bunu aşarsa kuş kanıtı
    "kanat_frekans_min": 2.0,      # Hz, kanat çırpma bandı
    "kanat_frekans_max": 15.0,
    "kanat_periyot_esik": 0.35,    # bant içi tepe gücünün toplam güce oranı
    "donus_hiz": 1.0,              # yön dönüşü sayılması için gereken hız (gövde boyu/sn)
    "donus_aci": 120.0,            # derece; bundan keskin dönüş "ani geri dönüş"
    "dikey_oran_esik": 0.80,       # hareketin bu kadarı dikeyse (yerinde iniş-çıkış) İHA kanıtı
    "agirlik_asili": 1.6,
    "agirlik_kanat": 2.0,
    "agirlik_katilik": 0.8,
    "agirlik_donus": 1.0,
    "agirlik_dikey": 0.7,
    "hareket_logit_sinir": 3.0,    # hareket kanıtının toplam etkisi en fazla bu kadar
}


def ayar_yukle(yol: str | Path | None) -> dict:
    ayar = dict(VARSAYILAN_AYAR)
    if yol and Path(yol).exists():
        ayar.update(json.loads(Path(yol).read_text(encoding="utf-8")))
    return ayar


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (aa[:, None] + ab[None, :] - kes + 1e-9)


@dataclass
class Iz:
    kimlik: int
    gecmis: deque  # (t, cx, cy, w, h, p_drone, skor)
    son_t: float
    vx: float = 0.0
    vy: float = 0.0
    goruldu: int = 1
    ozellik: dict = field(default_factory=dict)
    p_dedektor: float = 0.5
    p_son: float = 0.5
    nedenler: list = field(default_factory=list)

    @property
    def kutu(self) -> np.ndarray:
        _, cx, cy, w, h, _, _ = self.gecmis[-1]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    def tahmin(self, t: float) -> np.ndarray:
        """Sabit hız varsayımıyla t anındaki kutu."""
        _, cx, cy, w, h, _, _ = self.gecmis[-1]
        dt = t - self.son_t
        cx, cy = cx + self.vx * dt, cy + self.vy * dt
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    @property
    def sinif(self) -> int:
        return 0 if self.p_son >= 0.5 else 1  # 0: drone, 1: bird


class Takipci:
    """IoU + merkez yakınlığı ile açgözlü eşleştirme yapan basit, hızlı izleyici."""

    def __init__(self, ayar: dict | None = None, drone_sinif: int = 0):
        self.a = dict(VARSAYILAN_AYAR, **(ayar or {}))
        self.drone = drone_sinif
        self.izler: list[Iz] = []
        self.sonraki = 1
        self.biten: list[Iz] = []  # silinen izler (CSV dökümü için)

    def guncelle(self, tespitler, t: float) -> list[Iz]:
        a = self.a
        if self.izler and tespitler:
            tahmin = np.stack([iz.tahmin(t) for iz in self.izler])
            dk = np.array([[d.x1, d.y1, d.x2, d.y2] for d in tespitler], dtype=np.float32)
            iou = _iou(tahmin, dk)
            tm = (tahmin[:, :2] + tahmin[:, 2:]) / 2; dm = (dk[:, :2] + dk[:, 2:]) / 2
            kosegen = np.hypot(tahmin[:, 2] - tahmin[:, 0], tahmin[:, 3] - tahmin[:, 1])[:, None]
            mesafe = np.linalg.norm(tm[:, None] - dm[None], axis=2)
            # küçük ve hızlı hedeflerde ardışık karelerde IoU 0 olabilir: yakınlık puanı ekle
            puan = iou + 0.5 * np.clip(1 - mesafe / (2.5 * kosegen + 1e-6), 0, 1)
        else:
            puan = np.zeros((len(self.izler), len(tespitler)))

        eslesen_iz, eslesen_d = set(), set()
        for i, j in sorted(np.ndindex(puan.shape), key=lambda ij: -puan[ij]):
            if puan[i, j] < a["eslesme_min_puan"]:
                break
            if i in eslesen_iz or j in eslesen_d:
                continue
            eslesen_iz.add(i); eslesen_d.add(j)
            self._ekle(self.izler[i], tespitler[j], t)

        for j, d in enumerate(tespitler):
            if j not in eslesen_d:
                g = deque(maxlen=512)
                iz = Iz(self.sonraki, g, t)
                self.sonraki += 1
                self._kayit(iz, d, t)
                self.izler.append(iz)

        kalan = []
        for iz in self.izler:
            if t - iz.son_t > a["kayip_sn"]:
                self.biten.append(iz)
            else:
                kalan.append(iz)
        self.izler = kalan
        for iz in self.izler:
            if iz.son_t == t:
                self._analiz(iz)
        return [iz for iz in self.izler if iz.goruldu >= a["onay_kare"] and iz.son_t == t]

    def _kayit(self, iz: Iz, d, t: float):
        p = d.olasiliklar[self.drone] if d.olasiliklar else (d.skor if d.sinif == self.drone else 1 - d.skor)
        cx, cy, w, h = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, d.x2 - d.x1, d.y2 - d.y1
        iz.gecmis.append((t, cx, cy, w, h, float(p), float(d.skor)))
        while iz.gecmis and t - iz.gecmis[0][0] > self.a["gecmis_sn"]:
            iz.gecmis.popleft()
        iz.son_t = t

    def _ekle(self, iz: Iz, d, t: float):
        _, ocx, ocy, *_ = iz.gecmis[-1]
        dt = max(t - iz.son_t, 1e-3)
        cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
        iz.vx = 0.6 * iz.vx + 0.4 * (cx - ocx) / dt
        iz.vy = 0.6 * iz.vy + 0.4 * (cy - ocy) / dt
        iz.goruldu += 1
        self._kayit(iz, d, t)

    # ------------------------------------------------------------------ hareket analizi
    def _analiz(self, iz: Iz):
        a = self.a
        g = np.array(iz.gecmis, dtype=np.float64)
        t, cx, cy, w, h, pd, sk = g.T
        # dedektör olasılığı: skorla ağırlıklı ortalama (tek karelik hataları bastırır)
        iz.p_dedektor = float(np.average(pd, weights=np.maximum(sk, 0.05)))
        oz = {"kare": len(g), "sure_sn": float(t[-1] - t[0]) if len(g) > 1 else 0.0}
        kanit, nedenler = 0.0, []

        if len(g) >= a["min_analiz_kare"] and oz["sure_sn"] > 0.4:
            govde = float(np.median(np.sqrt(np.maximum(w * h, 1.0))))
            # merkezleri 3 karelik ortalamayla yumuşat (kutu titremesini azaltır)
            k = np.ones(3) / 3
            sx = np.convolve(cx, k, mode="valid"); sy = np.convolve(cy, k, mode="valid")
            st = t[1:-1]
            dt = np.diff(st); dt[dt <= 0] = 1e-3
            vx = np.diff(sx) / dt / govde; vy = np.diff(sy) / dt / govde  # gövde boyu / sn
            hiz = np.hypot(vx, vy)

            # 1) havada asılı kalma
            oz["hiz_medyan"] = float(np.median(hiz))
            oz["asili_oran"] = float(np.average(hiz < a["asili_hiz"], weights=dt))

            # 2) kanat çırpma: en/boy oranının yavaş eğilimden arındırılmış salınımı
            ar = np.log(np.maximum(w, 1) / np.maximum(h, 1))
            pencere = max(3, min(9, len(ar) // 3) | 1)
            egilim = np.convolve(np.pad(ar, pencere // 2, mode="edge"), np.ones(pencere) / pencere, mode="valid")
            salinim = ar - egilim
            oz["kanat_std"] = float(np.std(salinim))
            fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
            oz["fps"] = float(fps)
            frek, periyot = self._baskin_frekans(t, salinim, fps)
            oz["kanat_frekans_hz"] = frek
            oz["kanat_periyot"] = periyot

            # 3) ani geri dönüşler (İHA sağa-sola / ileri-geri kayıp aniden döner)
            # Hız vektörü 0,6 sn içinde ters yöne dönüyorsa (arada yavaşlasa bile) bir dönüş say.
            hizli = hiz > a["donus_hiz"]
            esik_cos = math.cos(math.radians(a["donus_aci"]))
            donus, son_donus = 0, -1e9
            for i in range(len(vx)):
                if not hizli[i] or st[i] - son_donus < 0.4:
                    continue
                for j in range(i + 1, len(vx)):
                    if st[j] - st[i] > 0.6:
                        break
                    if hizli[j] and (vx[i] * vx[j] + vy[i] * vy[j]) / (hiz[i] * hiz[j] + 1e-9) < esik_cos:
                        donus += 1
                        son_donus = st[j]
                        break
            oz["donus_sn"] = donus / max(oz["sure_sn"], 1e-6)

            # 4) dikey hareket oranı (yerinde iniş-çıkış)
            yol_x = float(np.sum(np.abs(np.diff(sx)))); yol_y = float(np.sum(np.abs(np.diff(sy))))
            oz["dikey_oran"] = yol_y / max(yol_x + yol_y, 1e-6)
            oz["yol_govde"] = (yol_x + yol_y) / govde

            # --- kanıtları birleştir (+ İHA yönünde, − kuş yönünde) ---
            if oz["asili_oran"] >= a["asili_oran_esik"]:
                fazla = (oz["asili_oran"] - a["asili_oran_esik"]) / max(1 - a["asili_oran_esik"], 1e-6)
                kanit += a["agirlik_asili"] * min(1.0, 0.5 + fazla)
                nedenler.append("havada asili")
            kanat_var = oz["kanat_std"] >= a["kanat_std_esik"]
            periyodik = (frek is not None and a["kanat_frekans_min"] <= frek <= a["kanat_frekans_max"]
                         and periyot >= a["kanat_periyot_esik"])
            if kanat_var and periyodik:
                kanit -= a["agirlik_kanat"]
                nedenler.append(f"kanat {frek:.0f}Hz")
            elif kanat_var:
                kanit -= 0.5 * a["agirlik_kanat"]
                nedenler.append("sekil degisiyor")
            elif oz["kanat_std"] < 0.5 * a["kanat_std_esik"]:
                kanit += a["agirlik_katilik"]
                nedenler.append("kati govde")
            if oz["donus_sn"] >= 0.5:
                kanit += a["agirlik_donus"]
                nedenler.append("ani donus")
            if oz["dikey_oran"] >= a["dikey_oran_esik"] and oz["yol_govde"] > 1.0:
                kanit += a["agirlik_dikey"]
                nedenler.append("dikey hareket")

        sinir = a["hareket_logit_sinir"]
        kanit = max(-sinir, min(sinir, kanit))
        oz["hareket_kaniti"] = kanit
        iz.ozellik = oz
        iz.nedenler = nedenler
        iz.p_son = _sigmoid(_logit(iz.p_dedektor) + kanit)

    @staticmethod
    def _baskin_frekans(t: np.ndarray, x: np.ndarray, fps: float):
        """Düzensiz örneklenmiş seriyi düzgün ızgaraya taşıyıp en güçlü frekansı bulur."""
        if len(x) < 12 or fps < 6:
            return None, 0.0
        tt = np.linspace(t[0], t[-1], len(t))
        xx = np.interp(tt, t, x)
        xx = (xx - xx.mean()) * np.hanning(len(xx))
        guc = np.abs(np.fft.rfft(xx)) ** 2
        f = np.fft.rfftfreq(len(xx), d=(tt[-1] - tt[0]) / (len(tt) - 1))
        guc[0] = 0
        if guc.sum() <= 0:
            return None, 0.0
        i = int(np.argmax(guc))
        tepe = guc[max(i - 1, 0):i + 2].sum()
        return float(f[i]), float(tepe / guc.sum())

    def tum_izler(self) -> list[Iz]:
        return self.biten + self.izler


def csv_yaz(yol: str | Path, izler: list[Iz], siniflar: list[str]) -> None:
    alanlar = ["kare", "sure_sn", "fps", "hiz_medyan", "asili_oran", "kanat_std", "kanat_frekans_hz",
               "kanat_periyot", "donus_sn", "dikey_oran", "yol_govde", "hareket_kaniti"]
    satirlar = ["iz,dedektor_p_drone,son_p_drone,son_sinif,nedenler," + ",".join(alanlar)]
    for iz in izler:
        if iz.goruldu < 3:
            continue
        deger = []
        for k in alanlar:
            v = iz.ozellik.get(k)
            deger.append("" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v)))
        satirlar.append(f"{iz.kimlik},{iz.p_dedektor:.4f},{iz.p_son:.4f},{siniflar[iz.sinif]},"
                        f"{'|'.join(iz.nedenler)}," + ",".join(deger))
    Path(yol).write_text("\n".join(satirlar) + "\n", encoding="utf-8")
