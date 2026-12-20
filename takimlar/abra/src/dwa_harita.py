"""2B Yerel Kusbakisi Maliyet Haritasi (BEV Costmap) + DWA Rota Planlayici (hizli surum).

Ilk surumdeki DWA ile ayni algoritma ve ayni kararlar; fark yalnizca hesaplama biciminde:
  - DWA aday yaylari (v, omega) icin kare basina ~125 turluk Python dongusu kaldirildi; kesme noktasi,
    aciklik, maliyet, gorunurluk ve skor tum yaylar icin tek seferde numpy ile hesaplaniyor.
  - Goreli derinlik normalizasyonu tum 512x320 goruntu yerine yalnizca haritanin ornekledigi
    piksellerde yapiliyor (sonuc ayni, ~25 kat daha az islem).
  - Sinif haritasi int64'e tum goruntude degil, orneklenen piksellerde ceviriliyor.
  - Aday yaylar DwaKarar.yaylar icinde dizi olarak tutuluyor; eski kodun bekledigi
    DwaKarar.adaylar listesi yalnizca istenirse (tembel) uretiliyor.

Koordinat sistemi (REP-103):
  +X : ileri (metre)
  +Y : sol   (metre)
  +omega / +direksiyon : sola donus
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from gemstone_karar import ASILAMAZ, Ayarlar, Eylem, KACINILACAK, MALIYET, SINIFLAR, egim_hiz_limiti


@dataclass
class DwaAyarlar:
    # --- 2B yerel harita geometrisi (metre)
    x_min: float = 1.00          # kameranin gordugu en yakin zemin mesafesi
    x_max: float = 7.00          # ileri goruntu menzili
    y_yarim: float = 3.50        # sag-sol yarim genislik [-y_yarim, +y_yarim]
    hucre: float = 0.08          # 8 cm/hucre -> 75 x 88 izgarasi

    # --- kamera geometrisi (yaklasik; kalibrasyon yapildiginda guncellenir)
    kamera_yukseklik: float = 0.90   # metre
    kamera_pitch_baz: float = -7.0   # derece (- = hafif asagi bakis)
    yatay_fov_deg: float = 78.0      # derece

    # --- zamansal yumusatma (kisa sureli yerel harita)
    harita_alfa: float = 0.62        # yeni karenin agirligi (gorunur hucrelerde)
    gorunmez_sonum: float = 0.85     # gorunmeyen hucrelerdeki eski bilginin sonumu
    engel_esigi: float = 0.45        # birlesik isgal olasiligi > esik => engel

    # --- robot boyutu ve guvenlik tamponu (metre)
    robot_yaricap: float = 0.28      # sert carpisma yaricapi
    yumusak_tampon: float = 0.72     # engelden uzak durma (repulsion) mesafesi

    # --- DWA kinematik & dinamik pencere
    v_max: float = 1.00              # m/s
    v_min: float = 0.22              # m/s (ileri surus alt siniri)
    omega_max: float = 1.15          # rad/s
    acc_v: float = 1.50              # m/s^2
    acc_w: float = 2.40              # rad/s^2
    fren_ivmesi: float = 1.20        # m/s^2 (guvenli durma mesafesi icin)
    ufuk_s: float = 3.40             # yay simulasyon suresi (sn)
    adim_s: float = 0.10             # simulasyon adim suresi (sn)
    n_v: int = 4                     # hiz ornek sayisi
    n_w: int = 25                    # acisal hiz ornek sayisi (tek sayi -> 0 dahil)
    min_guvenli_yol: float = 0.90    # en az bu kadar carpmadan gidebilmeli (m)
    min_gorunur_oran: float = 0.45   # secilen yayin en az bu kadari gorunur haritada olmali

    # --- DWA skor agirliklari
    w_ilerleme: float = 1.25         # ileri mesafe / hiz kazanci
    w_aciklik: float = 0.90          # engellerden uzaklik (clearance)
    w_zemin: float = 0.75            # yaya zemini tercihi, su/camur cezasi
    w_hedef: float = 0.65            # hedef yone uyum
    w_yumusaklik: float = 0.35       # onceki acisal hiza yakinlik (titreme onleme)
    w_bilinmeyen: float = 0.50       # gorus disi hucre cezasi

    # --- su/camur yavaslatma ve egim guvenligi
    kacinma_esigi: float = 0.08
    kacinma_carpani: float = 0.60
    yerinde_donebilir: bool = True
    egim_ayarlari: Ayarlar = field(default_factory=Ayarlar)


@dataclass
class AdayYay:
    v: float
    omega: float
    noktalar: np.ndarray        # [K, 2] (x, y) metre
    gecerli: bool
    carpisma: bool
    skor: float
    min_aciklik: float
    yol_uzunlugu: float
    ort_maliyet: float


@dataclass
class YayKumesi:
    """Tum DWA aday yaylari, dizi halinde (satir i = aday i; satir sirasi = (v, omega) meshgrid 'ij')."""
    v: np.ndarray               # [N] float32
    omega: np.ndarray           # [N] float32
    traj_x: np.ndarray          # [N, K] float32
    traj_y: np.ndarray          # [N, K] float32
    son: np.ndarray             # [N] int  (yayin carpismadan/kesilmeden gidebildigi adim sayisi)
    gecerli: np.ndarray         # [N] bool
    carpisma: np.ndarray        # [N] bool
    skor: np.ndarray            # [N] float64 (gecersizde -99)
    min_aciklik: np.ndarray     # [N] float64
    yol_uzunlugu: np.ndarray    # [N] float64
    ort_maliyet: np.ndarray     # [N] float64
    n_v: int                    # farkli hiz sayisi (satirlar n_v x n_w seklinde dizilir)
    n_w: int

    def noktalar(self, i: int) -> np.ndarray:
        s = int(self.son[i])
        return np.stack([self.traj_x[i, :s], self.traj_y[i, :s]], axis=1)

    def aday(self, i: int) -> AdayYay:
        return AdayYay(float(self.v[i]), float(self.omega[i]), self.noktalar(i), bool(self.gecerli[i]),
                       bool(self.carpisma[i]), float(self.skor[i]), float(self.min_aciklik[i]),
                       float(self.yol_uzunlugu[i]), float(self.ort_maliyet[i]))

    def temsilciler(self) -> np.ndarray:
        """Her omega icin cizilecek tek yay: gecerliler arasinda en yuksek skorlu, yoksa en uzun yol."""
        g = self.gecerli.reshape(self.n_v, self.n_w)
        sk = np.where(g, self.skor.reshape(self.n_v, self.n_w), -np.inf)
        yol = self.yol_uzunlugu.reshape(self.n_v, self.n_w)
        satir = np.where(g.any(axis=0), sk.argmax(axis=0), yol.argmax(axis=0))
        return satir * self.n_w + np.arange(self.n_w)


@dataclass
class DwaKarar:
    eylem: Eylem
    hiz: float
    omega: float
    direksiyon: float           # -1..+1 (+ sol, - sag)
    dugum: str
    sebep: str
    egim: float
    v_egim: float
    min_aciklik: float
    yol_uzunlugu: float
    gecerli_yay_sayisi: int
    toplam_yay_sayisi: int
    secilen_rota: np.ndarray    # [M, 2] (x, y) metre
    yaylar: YayKumesi | None
    bev_sinif: np.ndarray       # [nx, ny] int8 (-1 = gorunmez)
    bev_engel: np.ndarray       # [nx, ny] bool
    bev_isgal: np.ndarray       # [nx, ny] float32 [0..1]
    bev_maliyet: np.ndarray     # [nx, ny] float32 [0..1]
    bev_mesafe: np.ndarray      # [nx, ny] float32 (metre)
    bev_gorunur: np.ndarray     # [nx, ny] bool
    sure_ms: float = 0.0

    @property
    def adaylar(self) -> list[AdayYay]:
        """Eski API uyumlulugu: AdayYay listesi (yalnizca istenirse uretilir)."""
        if self.yaylar is None:
            return []
        return [self.yaylar.aday(i) for i in range(self.yaylar.v.shape[0])]


class DwaYerelPlanlayici:
    """2B BEV Maliyet Haritasi + Dynamic Window Approach (DWA) rota planlayici."""

    def __init__(self, ayarlar: DwaAyarlar | None = None):
        self.ay = ayarlar or DwaAyarlar()
        ay = self.ay
        self.nx = int(round((ay.x_max - ay.x_min) / ay.hucre))
        self.ny = int(round((2.0 * ay.y_yarim) / ay.hucre))

        # Izgara merkez koordinatlari:
        # satir r = 0 -> en uzak (x_max), satir r = nx-1 -> en yakin (x_min)
        # sutun c = 0 -> en sol (+y_yarim), sutun c = ny-1 -> en sag (-y_yarim)
        self.xs = ay.x_max - (np.arange(self.nx, dtype=np.float32) + 0.5) * ay.hucre
        self.ys = ay.y_yarim - (np.arange(self.ny, dtype=np.float32) + 0.5) * ay.hucre
        self.grid_x, self.grid_y = np.meshgrid(self.xs, self.ys, indexing="ij")

        self._lut_cache: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.sifirla()

    def sifirla(self):
        self.prev_v: float = 0.0
        self.prev_w: float = 0.0
        self._isgal: np.ndarray | None = None
        self._zemin_mal: np.ndarray | None = None
        self._kacinma: np.ndarray | None = None
        self._son_donus_yonu: float = 1.0

    # ------------------------------------------------------------ kamera <-> 2B harita
    def _kamera_ic_parametreleri(self, H: int, W: int) -> tuple[float, float, float, float]:
        fx = (W * 0.5) / math.tan(math.radians(self.ay.yatay_fov_deg * 0.5))
        fy = fx
        cx = W * 0.5
        cy = H * 0.5
        return fx, fy, cx, cy

    def _ipm_lut(self, H: int, W: int, egim_deg: float):
        """Her 2B harita hucresi icin goruntudeki (u, v) piksel indekslerini onbellege alir."""
        pitch_q = round((self.ay.kamera_pitch_baz + egim_deg) * 2.0) / 2.0
        key = (H, W, pitch_q)
        cached = self._lut_cache.get(key)
        if cached is not None:
            return cached

        fx, fy, cx, cy = self._kamera_ic_parametreleri(H, W)
        th = math.radians(pitch_q)
        c, s = math.cos(th), math.sin(th)
        h_cam = self.ay.kamera_yukseklik

        X = self.grid_x
        Y = self.grid_y
        # Zemin noktasi (X, Y, -h_cam) -> kamera eksenleri (x_sag, y_asagi, z_ileri)
        # +pitch = burun yukari
        z_c = X * c - h_cam * s
        y_down = X * s + h_cam * c
        x_right = -Y

        gecerli = z_c > 0.15
        inv_z = np.where(gecerli, 1.0 / np.maximum(z_c, 0.15), 0.0)
        u = np.round(cx + fx * x_right * inv_z).astype(np.int32)
        v = np.round(cy + fy * y_down * inv_z).astype(np.int32)

        v_min = int(H * 0.35)
        gecerli &= (u >= 0) & (u < W) & (v >= v_min) & (v < H)
        u_clip = np.clip(u, 0, W - 1)
        v_clip = np.clip(v, 0, H - 1)

        res = (u_clip, v_clip, gecerli)
        if len(self._lut_cache) > 64:
            self._lut_cache.clear()
        self._lut_cache[key] = res
        return res

    def dunyadan_goruntuye(self, noktalar_xy: np.ndarray, H: int, W: int, egim_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """2B yer noktalarini (x, y) kamera goruntu piksellerine (u, v) izdusurur."""
        if noktalar_xy.size == 0:
            return np.empty((0, 2), np.float32), np.empty((0,), bool)
        fx, fy, cx, cy = self._kamera_ic_parametreleri(H, W)
        pitch = math.radians(self.ay.kamera_pitch_baz + egim_deg)
        c, s = math.cos(pitch), math.sin(pitch)
        h_cam = self.ay.kamera_yukseklik

        X = noktalar_xy[:, 0]
        Y = noktalar_xy[:, 1]
        z_c = X * c - h_cam * s
        y_down = X * s + h_cam * c
        x_right = -Y

        ok = z_c > 0.15
        inv_z = np.where(ok, 1.0 / np.maximum(z_c, 0.15), 0.0)
        u = cx + fx * x_right * inv_z
        v = cy + fy * y_down * inv_z
        ok &= (u >= -W * 0.25) & (u <= W * 1.25) & (v >= 0) & (v <= H * 1.15)
        return np.stack([u, v], axis=1).astype(np.float32), ok

    def dunyadan_izgaraya(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x, y) metre -> (satir, sutun, sinir_ici_maske)."""
        ay = self.ay
        r = np.floor((ay.x_max - x) / ay.hucre).astype(np.int32)
        c = np.floor((ay.y_yarim - y) / ay.hucre).astype(np.int32)
        ok = (r >= 0) & (r < self.nx) & (c >= 0) & (c < self.ny)
        return np.clip(r, 0, self.nx - 1), np.clip(c, 0, self.ny - 1), ok

    # ------------------------------------------------------------ 2B harita guncelleme
    def _harita_otele(self, arr: np.ndarray, v: float, yaw_rate: float, dt: float, fill: float) -> np.ndarray:
        """Onceki 2B haritayi robotun tahmini ilerleme ve donusu kadar kaydirir."""
        if dt <= 0.0 or (abs(v) < 1e-3 and abs(yaw_rate) < 1e-3):
            return arr
        # Robot ileri dx = v*dt gittiginde dunya haritada asagi (+satir) kayar.
        # Robot sola dtheta = yaw_rate*dt dondugunde dunya saat yonunde (-dtheta) doner.
        ay = self.ay
        dx_px = (v * dt) / ay.hucre
        dtheta_deg = -math.degrees(yaw_rate * dt)
        # Robot konumu (x=0, y=0) izgarada:
        cx_px = ay.y_yarim / ay.hucre
        cy_px = ay.x_max / ay.hucre
        M = cv2.getRotationMatrix2D((cx_px, cy_px), dtheta_deg, 1.0)
        M[1, 2] += dx_px
        return cv2.warpAffine(arr, M, (self.ny, self.nx), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

    def _harita_olustur(self, sinif: np.ndarray, ters_derinlik: np.ndarray,
                        egim_deg: float, yaw_rate: float, dt: float):
        s_img = np.asarray(sinif).squeeze()
        d = np.asarray(ters_derinlik, np.float32).squeeze()
        H, W = s_img.shape

        u, v, gorunur = self._ipm_lut(H, W, egim_deg)
        # Yalnizca haritanin ornekledigi pikseller (nx*ny ~ 6.6k) donusturulur; sonuc tum goruntuyu
        # donusturup sonra orneklemekle birebir aynidir.
        s_ornek = np.clip(s_img[v, u].astype(np.int64), 0, len(SINIFLAR) - 1)
        bev_s = np.where(gorunur, s_ornek, -1).astype(np.int8)

        # Goreli ters derinlikten yakin engel takviyesi (cok yakin engel hucreleri kesin isgal)
        lo, hi = np.percentile(d[::4, ::4], [5, 95])
        d_ornek = d[v, u]
        dn = np.clip((d_ornek - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0)
        bev_dn = np.where(gorunur, dn, 0.0).astype(np.float32)

        s_pos = np.maximum(bev_s, 0)
        anlik_engel = np.where(gorunur, ASILAMAZ[s_pos].astype(np.float32), 0.0)
        # Cok yakin bolgede (alt %18 goruntu) engel varsa guveni artir
        yakin_takviye = (anlik_engel > 0.5) & (bev_dn > 0.72)
        anlik_isgal = np.where(yakin_takviye, 1.0, anlik_engel * 0.92).astype(np.float32)

        anlik_mal = np.where(gorunur, MALIYET[s_pos], 0.55).astype(np.float32)
        anlik_kac = np.where(gorunur, KACINILACAK[s_pos].astype(np.float32), 0.0)

        if self._isgal is None:
            self._isgal = np.where(gorunur, anlik_isgal, 0.25).astype(np.float32)
            self._zemin_mal = anlik_mal.copy()
            self._kacinma = anlik_kac.copy()
        else:
            prev_isgal = self._harita_otele(self._isgal, self.prev_v * 0.6, yaw_rate, dt, 0.25)
            prev_mal = self._harita_otele(self._zemin_mal, self.prev_v * 0.6, yaw_rate, dt, 0.55)
            prev_kac = self._harita_otele(self._kacinma, self.prev_v * 0.6, yaw_rate, dt, 0.0)

            a = self.ay.harita_alfa
            dec = self.ay.gorunmez_sonum
            # Yakin engeller gecikmeden hemen yansisin (guvenlik icin hizli yukselis)
            hizli_isgal = np.maximum(a * anlik_isgal + (1.0 - a) * prev_isgal,
                                     np.where(yakin_takviye, 0.90, 0.0))
            self._isgal = np.where(gorunur, hizli_isgal, prev_isgal * dec).astype(np.float32)
            self._zemin_mal = np.where(gorunur, a * anlik_mal + (1.0 - a) * prev_mal, prev_mal).astype(np.float32)
            self._kacinma = np.where(gorunur, a * anlik_kac + (1.0 - a) * prev_kac, prev_kac * dec).astype(np.float32)

        bev_engel = self._isgal >= self.ay.engel_esigi

        # Distance transform: her hucrenin en yakin engele metre cinsinden uzakligi
        serbest_u8 = (~bev_engel).astype(np.uint8)
        if serbest_u8.all():
            bev_mesafe = np.full((self.nx, self.ny), 5.0, np.float32)
        else:
            bev_mesafe = cv2.distanceTransform(serbest_u8, cv2.DIST_L2, 5) * self.ay.hucre

        # Toplam maliyet haritasi (engel sisirme + zemin maliyeti)
        r_hard = self.ay.robot_yaricap
        r_soft = self.ay.yumusak_tampon
        sisirme = np.clip((r_soft - bev_mesafe) / max(r_soft - r_hard, 1e-3), 0.0, 1.0) ** 2
        bev_maliyet = np.clip(np.maximum(sisirme, self._zemin_mal * 0.85), 0.0, 1.0).astype(np.float32)
        bev_maliyet = np.where(bev_mesafe < r_hard, 1.0, bev_maliyet)

        return bev_s, bev_engel, self._isgal.copy(), bev_maliyet, bev_mesafe, self._kacinma.copy(), gorunur

    # ------------------------------------------------------------ DWA planlama
    def _eylem_sinifla(self, v: float, omega: float) -> Eylem:
        if v <= 0.02:
            if abs(omega) < 0.05:
                return Eylem.DUR
            return Eylem.DON_SOL if omega > 0 else Eylem.DON_SAG
        if abs(omega) < 0.14:
            return Eylem.DUZ
        if omega > 0:
            return Eylem.HAFIF_SOL if omega < 0.48 else Eylem.SOL
        return Eylem.HAFIF_SAG if omega > -0.48 else Eylem.SAG

    def planla(self, sinif: np.ndarray, ters_derinlik: np.ndarray,
               egim: float = 0.0, hedef_yon: float = 0.0,
               yaw_rate: float = 0.0, dt: float = 0.1) -> DwaKarar:
        """Tek karede 2B maliyet haritasini gunceller ve DWA ile en iyi rotayi hesaplar."""
        t0 = time.perf_counter()
        ay = self.ay
        hedef_yon = float(np.clip(hedef_yon, -1.0, 1.0))
        v_egim = egim_hiz_limiti(egim, ay.egim_ayarlari)

        bev_s, bev_engel, bev_isgal, bev_maliyet, bev_mesafe, bev_kac, gorunur = self._harita_olustur(
            sinif, ters_derinlik, egim, yaw_rate, dt
        )

        # D2: Egim guvenlik siniri
        if v_egim <= 0.0:
            self.prev_v, self.prev_w = 0.0, 0.0
            return DwaKarar(
                Eylem.DUR, 0.0, 0.0, 0.0, "D2_EGIM",
                f"egim cok dik ({egim:.1f} deg)", egim, v_egim,
                0.0, 0.0, 0, 0, np.empty((0, 2), np.float32), None,
                bev_s, bev_engel, bev_isgal, bev_maliyet, bev_mesafe, gorunur,
                (time.perf_counter() - t0) * 1000.0,
            )

        v_ust = min(ay.v_max, v_egim)
        # Dinamik pencere (yumusak ivmelenme, ama yavaslama/durma her zaman acik)
        v_hi_dyn = min(v_ust, max(ay.v_min + 0.15, self.prev_v + ay.acc_v * max(dt, 0.15)))
        v_lo_dyn = min(ay.v_min, v_hi_dyn)
        vs = np.unique(np.round(np.linspace(v_lo_dyn, v_hi_dyn, ay.n_v), 3))
        if v_ust > v_hi_dyn + 0.05:
            vs = np.unique(np.append(vs, round(v_ust, 3)))

        ws = np.linspace(-ay.omega_max, ay.omega_max, ay.n_w, dtype=np.float32)

        # Tum (v, omega) ciftlerini tek seferde vektorize simule et
        K = max(4, int(round(ay.ufuk_s / ay.adim_s)))
        ts = (np.arange(1, K + 1, dtype=np.float32) * ay.adim_s)[None, :]  # [1, K]

        vv, ww = np.meshgrid(vs.astype(np.float32), ws, indexing="ij")
        v_flat = vv.ravel()[:, None]   # [N, 1]
        w_flat = ww.ravel()[:, None]   # [N, 1]
        N = v_flat.shape[0]

        # Robot (0, 0, psi=0) noktasindan baslayarak kapali-form unicycle yayi:
        # w ~ 0 ise x = v*t, y = 0; degilse x = (v/w)*sin(w*t), y = (v/w)*(1 - cos(w*t))
        duz = np.abs(w_flat) < 1e-4
        w_safe = np.where(duz, 1.0, w_flat)
        wt = w_flat * ts
        traj_x = np.where(duz, v_flat * ts, (v_flat / w_safe) * np.sin(wt))
        traj_y = np.where(duz, 0.0, (v_flat / w_safe) * (1.0 - np.cos(wt)))

        # Izgara indeksleri ve harita sorgulari
        rr, cc, iceride = self.dunyadan_izgaraya(traj_x, traj_y)
        # Robot ile en yakin gorunur zemin arasindaki kor bolge (v >= H) giris kabul edilir
        gor_satirlar = np.where(gorunur.any(axis=1))[0]
        x_kor_sinir = float(self.xs[gor_satirlar[-1]]) if gor_satirlar.size else ay.x_min
        yakin_giris = (traj_x <= max(ay.x_min, x_kor_sinir)) & (np.abs(traj_y) < ay.y_yarim)

        harita_ici = iceride & (~yakin_giris)
        dist_val = np.where(harita_ici, bev_mesafe[rr, cc], np.where(yakin_giris, ay.yumusak_tampon, 0.0))
        cost_val = np.where(harita_ici, bev_maliyet[rr, cc], np.where(yakin_giris, 0.12, 0.70))
        kac_val = np.where(harita_ici, bev_kac[rr, cc], 0.0)
        vis_val = np.where(iceride, gorunur[rr, cc] | yakin_giris, yakin_giris)

        # Carpisma: harita icinde robot_yaricap'tan yakin engel
        carpisma_adim = harita_ici & (dist_val < ay.robot_yaricap)
        # Harita yan/ust sinirindan cikma (x_max gecilmesi iyidir, yan sinir veya geriye donme keser)
        disari_yan = (~iceride) & (~yakin_giris) & (traj_x < ay.x_max)
        kesme = carpisma_adim | disari_yan

        # ---- Tum yaylar icin tek seferde (eski kodda yay basina Python dongusu vardi)
        satir = np.arange(N)
        kesildi = kesme.any(axis=1)
        ilk_kesme = kesme.argmax(axis=1)
        son = np.where(kesildi, ilk_kesme, K)
        carpti = kesildi & carpisma_adim[satir, ilk_kesme]

        v64 = v_flat[:, 0].astype(np.float64)
        w64 = w_flat[:, 0].astype(np.float64)
        yol_uzun = v64 * (son * ay.adim_s)
        fren_mes = (v64 * v64) / (2.0 * ay.fren_ivmesi) + 0.45
        gereken_yol = np.maximum(ay.min_guvenli_yol, fren_mes)

        onek = np.arange(K)[None, :] < son[:, None]          # yayin kesilmeden onceki adimlari
        ic = iceride & onek
        n_ic = ic.sum(axis=1)
        ic_var = n_ic > 0
        bolen = np.maximum(n_ic, 1)
        bolen32 = bolen.astype(np.float32)

        # Ortalamalar eski koddaki np.mean gibi float32'de alinir (karar esitligi icin)
        min_ac = np.where(ic_var, np.where(ic, dist_val, np.inf).min(axis=1), 0.0).astype(np.float64)
        ort_mal = np.where(ic_var, np.where(ic, cost_val, 0.0).sum(axis=1, dtype=np.float32) / bolen32,
                           1.0).astype(np.float64)
        ort_kac = np.where(ic_var, np.where(ic, kac_val, 0.0).sum(axis=1, dtype=np.float32) / bolen32,
                           0.0).astype(np.float64)
        vis_oran = np.where(ic_var, (vis_val & ic).sum(axis=1) / bolen, 0.0)

        son_idx = np.maximum(son - 1, 0)
        son_x = np.where(son > 0, traj_x[satir, son_idx], 0.0).astype(np.float64)
        son_y = np.where(son > 0, traj_y[satir, son_idx], 0.0).astype(np.float64)

        gecerli = (yol_uzun >= gereken_yol) & (vis_oran >= ay.min_gorunur_oran)
        gecerli_sayisi = int(gecerli.sum())

        # Skor (eski koddaki formulle ayni sira ve agirliklar)
        hedef_aci = hedef_yon * math.radians(45.0)
        ilerleme_n = np.minimum(son_x / (ay.v_max * ay.ufuk_s), 1.0)
        aciklik_n = np.minimum(min_ac / 1.5, 1.0)
        son_aci = np.arctan2(son_y, np.maximum(son_x, 0.1))
        hedef_hata = np.abs(son_aci - hedef_aci) / math.pi
        w_degisim = np.abs(w64 - self.prev_w) / max(ay.omega_max * 2.0, 1e-3)
        bilinmeyen = 1.0 - vis_oran
        skor_ham = (
            ay.w_ilerleme * ilerleme_n
            + ay.w_aciklik * aciklik_n
            - ay.w_zemin * ort_mal
            - ay.w_hedef * hedef_hata
            - ay.w_yumusaklik * w_degisim
            - ay.w_bilinmeyen * bilinmeyen
        )
        skor = np.where(gecerli, skor_ham, -99.0)

        yaylar = YayKumesi(
            v_flat[:, 0], w_flat[:, 0], traj_x, traj_y, son, gecerli, carpti, skor,
            min_ac, yol_uzun, ort_mal, len(vs), len(ws),
        )

        # Kazanan yay varsa ileri rota; yoksa 2B haritadan sol/sag bosluga gore DON veya DUR
        if gecerli_sayisi > 0:
            i = int(np.argmax(np.where(gecerli, skor, -np.inf)))   # esitlikte ilk aday (eski kodla ayni)
            hiz = float(v64[i])
            if float(ort_kac[i]) > ay.kacinma_esigi:
                hiz *= ay.kacinma_carpani
            hiz = min(hiz, v_egim)
            omega = float(w64[i])
            self.prev_v = hiz
            self.prev_w = omega
            if abs(omega) > 0.15:
                self._son_donus_yonu = 1.0 if omega > 0 else -1.0
            direksiyon = float(np.clip(omega / ay.omega_max, -1.0, 1.0))
            eylem = self._eylem_sinifla(hiz, omega)
            sebep = (f"DWA rota: aciklik {min_ac[i]:.2f}m, yol {yol_uzun[i]:.1f}m, "
                     f"mal {ort_mal[i]:.2f}")
            return DwaKarar(
                eylem, hiz, omega, direksiyon, "DWA_ROTA", sebep,
                egim, v_egim, float(min_ac[i]), float(yol_uzun[i]),
                gecerli_sayisi, N, yaylar.noktalar(i), yaylar,
                bev_s, bev_engel, bev_isgal, bev_maliyet, bev_mesafe, gorunur,
                (time.perf_counter() - t0) * 1000.0,
            )

        # Hicbir ileri yay guvenli degil: haritanin sol vs sag acikligina bak
        self.prev_v = 0.0
        yakin_satir = slice(self.nx // 2, self.nx)
        orta_c = self.ny // 2
        sol_serbest = float((gorunur[yakin_satir, :orta_c] & (~bev_engel[yakin_satir, :orta_c])).mean())
        sag_serbest = float((gorunur[yakin_satir, orta_c:] & (~bev_engel[yakin_satir, orta_c:])).mean())

        if ay.yerinde_donebilir and max(sol_serbest, sag_serbest) > 0.08:
            # Kararsizligi onlemek icin kucuk farklarda onceki donus yonunu koru
            if abs(sol_serbest - sag_serbest) < 0.04:
                yon = self._son_donus_yonu
            else:
                yon = 1.0 if sol_serbest > sag_serbest else -1.0
            self._son_donus_yonu = yon
            omega = yon * ay.omega_max * 0.75
            self.prev_w = omega
            eylem = Eylem.DON_SOL if yon > 0 else Eylem.DON_SAG
            sebep = f"ileri rota kapali, yerinde donus (sol %{sol_serbest*100:.0f} / sag %{sag_serbest*100:.0f})"
            return DwaKarar(
                eylem, 0.0, omega, float(yon), "D3_DONUS", sebep,
                egim, v_egim, 0.0, 0.0, 0, N, np.empty((0, 2), np.float32), yaylar,
                bev_s, bev_engel, bev_isgal, bev_maliyet, bev_mesafe, gorunur,
                (time.perf_counter() - t0) * 1000.0,
            )

        self.prev_w = 0.0
        return DwaKarar(
            Eylem.DUR, 0.0, 0.0, 0.0, "D4_DUR",
            "2B haritada guvenli rota ve kacis boslugu yok",
            egim, v_egim, 0.0, 0.0, 0, N, np.empty((0, 2), np.float32), yaylar,
            bev_s, bev_engel, bev_isgal, bev_maliyet, bev_mesafe, gorunur,
            (time.perf_counter() - t0) * 1000.0,
        )
