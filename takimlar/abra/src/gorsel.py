"""ABRA gosterge cizimi (hizli surum): tek gorunum (model ciktisi + yon) ve 4 panelli pano.

Ilk surumdeki PC goruntuleyicileri ve canli paneldeki panellerin aynisi; farklar:
  - Paneller dogrudan hedef cozunurlukte cizilir (KOMPAKT = 960x656). Eskiden 1280x870 cizilip
    INTER_AREA ile 960x652'ye kucultuluyordu; bu kucultme tek basina her panelden pahaliydi.
  - Kamera paneli 960x600 -> 480x300 tam 2:1 kucultulur (OpenCV'nin hizli yolu, ~20 kat ucuz).
  - Sinif renklendirme cv2.LUT ile (numpy fancy-index'ten ~5 kat hizli).
  - BEV panelindeki yaylar nokta nokta Python dongusuyle degil, tek numpy donusumuyle cizilir.
  - AR serit saydamligi tum goruntu yerine yalnizca seridin kapsadigi dikdortgende harmanlanir.
Gorunum ayni kalir; GENIS yerlesimi (1280x870) eski boyutu ister.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# ------------------------------------------------------------------ ortak sabitler
TR_MAP = str.maketrans({
    "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O", "ş": "s", "Ş": "S", "ü": "u", "Ü": "U",
    "°": " deg", "·": "-", "—": "-", "–": "-", "→": "->", "−": "-",
})

ACTION_COLORS = {
    "DUZ": (60, 200, 80),
    "HAFIF_SOL": (190, 200, 50),
    "HAFIF_SAG": (190, 200, 50),
    "SOL": (40, 165, 255),
    "SAG": (40, 165, 255),
    "DON_SOL": (0, 120, 255),
    "DON_SAG": (0, 120, 255),
    "DUR": (50, 50, 235),
}

# Kart paketiyle ayni renkler (RGB)
PALETTE = [(190, 190, 190), (80, 60, 120), (60, 180, 75), (0, 130, 200), (255, 225, 25), (230, 25, 75),
           (245, 130, 48), (135, 206, 235), (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60)]
DEPTH_STOPS = [(0, (18, 24, 66)), (0.35, (88, 42, 130)), (0.65, (214, 84, 72)), (0.85, (250, 164, 40)), (1, (252, 236, 90))]
CLASS_LABELS = {'yaya_zemini': 'Yaya zemini', 'arac_yolu': 'Araç yolu', 'dogal_zemin': 'Doğal zemin', 'su_camur': 'Su / çamur',
                'kaldirim_kenari_basamak': 'Kaldırım kenarı / basamak', 'cukur': 'Çukur', 'engel': 'Engel', 'gokyuzu_diger': 'Gökyüzü / diğer'}

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
ARKA = (15, 17, 22)


def tr(text: str) -> str:
    return str(text).translate(TR_MAP)


def _depth_lut_bgr() -> np.ndarray:
    xs = np.linspace(0, 1, 256)
    lut = np.zeros((256, 3), np.float32)
    for (a, ca), (b, cb) in zip(DEPTH_STOPS, DEPTH_STOPS[1:]):
        m = (xs >= a) & (xs <= b)
        t = ((xs[m] - a) / (b - a))[:, None]
        lut[m] = np.array(ca) * (1 - t) + np.array(cb) * t
    return np.ascontiguousarray(lut.astype(np.uint8)[:, ::-1]).reshape(256, 1, 3)


DEPTH_LUT_BGR = _depth_lut_bgr()


def renkler(meta: dict, n: int) -> list[list[int]]:
    c = meta.get('renkler')
    if isinstance(c, list) and len(c) >= n and all(isinstance(x, list) and len(x) == 3 for x in c[:n]):
        return [[int(v) for v in x] for x in c[:n]]
    return [list(PALETTE[i % len(PALETTE)]) for i in range(n)]


def sinif_paylari(cls: np.ndarray, n: int) -> list[float]:
    return (np.bincount(cls.ravel(), minlength=n)[:n] / cls.size).round(4).tolist()


def derinlik_norm(depth: np.ndarray) -> np.ndarray:
    sub = depth[::4, ::4]
    lo, hi = np.percentile(sub, 2), np.percentile(sub, 98)
    return ((depth - lo) / max(hi - lo, 1e-6)).clip(0, 1)


def sinif_renkle(cls: np.ndarray, lut_bgr: np.ndarray) -> np.ndarray:
    """uint8 sinif haritasi -> BGR renkli goruntu (lut_bgr[cls] ile ayni sonuc, ~5 kat hizli)."""
    c = np.ascontiguousarray(cls, dtype=np.uint8)
    return cv2.LUT(cv2.merge((c, c, c)), lut_bgr.reshape(256, 1, 3))


# ------------------------------------------------------------------ yerlesim
@dataclass(frozen=True)
class Yerlesim:
    pw: int      # panel genisligi
    ph: int      # panel yuksekligi
    ust: int     # ust bilgi seridi
    alt: int     # alt bilgi seridi

    @property
    def S(self) -> float:
        return self.pw / 640.0

    @property
    def W(self) -> int:
        return self.pw * 2

    @property
    def H(self) -> int:
        return self.ust + 2 * self.ph + self.alt


# 960x656: kamera 960x600 -> 480x300 tam 2:1; yukseklik 16'nin kati (donanim kodlayicilari icin uygun)
KOMPAKT = Yerlesim(480, 300, 30, 26)
GENIS = Yerlesim(640, 396, 42, 36)          # eski 1280x870 gorunum
YERLESIMLER = {"kompakt": KOMPAKT, "genis": GENIS}


class _Olcek:
    """640x396 panel icin yazilmis koordinat/yazi boyutlarini hedef panele olcekler."""

    def __init__(self, S: float):
        self.S = S

    def p(self, x: float) -> int:
        return int(round(x * self.S))

    def f(self, s: float) -> float:
        return s * self.S


def draw_panel_title(img: np.ndarray, title: str, S: float = 1.0):
    o = _Olcek(S)
    cv2.rectangle(img, (0, 0), (img.shape[1], o.p(26)), (20, 22, 28), -1)
    cv2.putText(img, tr(title), (o.p(10), o.p(18)), FONT, o.f(0.52), (235, 240, 248), 1, AA)


# ------------------------------------------------------------------ panel 1: kamera + AR rota
def ar_serit_ciz(img: np.ndarray, karar, planlayici, egim: float, S: float, dolgu: float = 0.34) -> bool:
    """DWA'nin sectigi 2B rotayi goruntuye (yerinde) perspektif surus seridi olarak cizer. Cizdiyse True."""
    o = _Olcek(S)
    ph, pw = img.shape[:2]
    ay = planlayici.ay
    acol = ACTION_COLORS.get(karar.eylem.value, (60, 220, 120))
    rota = karar.secilen_rota
    if rota.shape[0] < 2:
        return False
    r_half = ay.robot_yaricap
    dx = np.gradient(rota[:, 0])
    dy = np.gradient(rota[:, 1])
    norm = np.hypot(dx, dy) + 1e-6
    nx_v = -dy / norm
    ny_v = dx / norm

    sol_xy = np.stack([rota[:, 0] + nx_v * r_half, rota[:, 1] + ny_v * r_half], axis=1)
    sag_xy = np.stack([rota[:, 0] - nx_v * r_half, rota[:, 1] - ny_v * r_half], axis=1)

    merkez_uv, ok_m = planlayici.dunyadan_goruntuye(rota, ph, pw, egim)
    sol_uv, ok_l = planlayici.dunyadan_goruntuye(sol_xy, ph, pw, egim)
    sag_uv, ok_r = planlayici.dunyadan_goruntuye(sag_xy, ph, pw, egim)

    gec = ok_m & ok_l & ok_r & (rota[:, 0] >= ay.x_min * 0.85)
    if gec.sum() >= 2:
        poly = np.vstack([sol_uv[gec], sag_uv[gec][::-1]]).astype(np.int32)
        # Saydam dolgu yalnizca seridin dikdortgeninde (tum goruntuyle ayni sonuc)
        x, y, w, h = cv2.boundingRect(poly)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, pw), min(y + h, ph)
        if x1 > x0 and y1 > y0:
            roi = img[y0:y1, x0:x1]
            ov = roi.copy()
            cv2.fillPoly(ov, [poly - np.array([x0, y0], np.int32)], acol)
            cv2.addWeighted(ov, dolgu, roi, 1.0 - dolgu, 0, roi)

        t2 = max(1, o.p(2))
        cv2.polylines(img, [sol_uv[gec].astype(np.int32)], False, acol, t2, AA)
        cv2.polylines(img, [sag_uv[gec].astype(np.int32)], False, acol, t2, AA)
        cv2.polylines(img, [merkez_uv[gec].astype(np.int32)], False, (255, 255, 255), t2, AA)

        for dist_m in (1.0, 2.0, 3.0):
            idx = int(np.argmin(np.abs(rota[:, 0] - dist_m)))
            if gec[idx] and abs(rota[idx, 0] - dist_m) < 0.25:
                pt = tuple(merkez_uv[idx].astype(int))
                cv2.circle(img, pt, max(2, o.p(4)), (0, 0, 0), -1, AA)
                cv2.circle(img, pt, max(1, o.p(3)), (0, 255, 255), -1, AA)
                org = (pt[0] + o.p(6), pt[1] + o.p(4))
                cv2.putText(img, f"{dist_m:.0f}m", org, FONT, o.f(0.42), (0, 0, 0), 3, AA)
                cv2.putText(img, f"{dist_m:.0f}m", org, FONT, o.f(0.42), (255, 255, 255), 1, AA)
        return True
    return False


def draw_camera_ar_panel(bgr: np.ndarray, karar, planlayici, egim: float, pw: int, ph: int) -> np.ndarray:
    """Kamera goruntusu uzerine DWA secilen 2B rotayi perspektif surus seridi olarak cizer."""
    o = _Olcek(pw / 640.0)
    h0, w0 = bgr.shape[:2]
    if w0 == 2 * pw and h0 == 2 * ph:
        img = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)       # tam 2:1, hizli yol
    else:
        img = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_LINEAR)
    act = karar.eylem.value
    acol = ACTION_COLORS.get(act, (60, 220, 120))

    if karar.secilen_rota.shape[0] >= 2:
        ar_serit_ciz(img, karar, planlayici, egim, o.S)
    else:
        cx, cy = pw // 2, ph - o.p(52)
        if act == "DUR":
            r, d = o.p(28), o.p(15)
            cv2.circle(img, (cx, cy), r, (40, 40, 235), 3, AA)
            cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), (40, 40, 235), 3, AA)
            cv2.line(img, (cx + d, cy - d), (cx - d, cy + d), (40, 40, 235), 3, AA)
        elif act in ("DON_SOL", "DON_SAG"):
            sgn = -1 if act == "DON_SOL" else 1
            cv2.arrowedLine(img, (cx, cy), (cx + sgn * o.p(95), cy), acol, max(2, o.p(5)), AA, tipLength=0.35)

    badge = f"{act} | v={karar.hiz:.2f} m/s | w={karar.omega:+.2f} rad/s"
    cv2.rectangle(img, (o.p(8), ph - o.p(30)), (o.p(340), ph - o.p(6)), (18, 20, 26), -1)
    cv2.putText(img, badge, (o.p(14), ph - o.p(13)), FONT, o.f(0.48), acol, 1, AA)

    draw_panel_title(img, "1. KAMERA + YERE IZDUSUMLU DWA SURUS SERIDI (AR ROTA)", o.S)
    return img


# ------------------------------------------------------------------ panel 2: segmentasyon / derinlik
def draw_seg_or_depth_panel(bgr_small: np.ndarray, cls: np.ndarray, depth: np.ndarray,
                            lut_bgr: np.ndarray, alpha: float, show_depth: bool,
                            pw: int, ph: int) -> np.ndarray:
    S = pw / 640.0
    if show_depth:
        d_norm = (derinlik_norm(depth) * 255.0).astype(np.uint8)
        vis = cv2.LUT(cv2.merge((d_norm, d_norm, d_norm)), DEPTH_LUT_BGR)
        img = cv2.resize(vis, (pw, ph), interpolation=cv2.INTER_LINEAR)
        draw_panel_title(img, "2. GORELI TERS DERINLIK (G: Segmentasyona gec)", S)
        return img

    if alpha <= 0.01:
        vis = bgr_small
    else:
        seg = sinif_renkle(cls, lut_bgr)
        vis = seg if alpha >= 0.99 else cv2.addWeighted(bgr_small, 1.0 - alpha, seg, alpha, 0)
    img = cv2.resize(vis, (pw, ph), interpolation=cv2.INTER_NEAREST)
    draw_panel_title(img, f"2. SEGMENTASYON (Opaklik %{int(alpha * 100)} | G: Derinlik)", S)
    return img


# ------------------------------------------------------------------ panel 3: 2B harita + DWA yaylari
def draw_bev_dwa_panel(karar, planlayici, lut_bgr: np.ndarray, hedef_yon: float, pw: int, ph: int) -> np.ndarray:
    """2B kusbakisi yerel maliyet haritasi + tum DWA aday yaylari + kazanan rota."""
    o = _Olcek(pw / 640.0)
    img = np.full((ph, pw, 3), (18, 21, 28), np.uint8)
    ay = planlayici.ay

    top_pad, bot_pad = o.p(32), o.p(34)
    avail_h = ph - top_pad - bot_pad
    avail_w = pw - o.p(40)

    px_per_m = min(avail_h / ay.x_max, avail_w / (2.0 * ay.y_yarim))
    map_w = int(round(2.0 * ay.y_yarim * px_per_m))
    map_h = int(round(ay.x_max * px_per_m))
    ox = (pw - map_w) // 2
    oy = top_pad + (avail_h - map_h) // 2

    def xy_to_px(x_m: float, y_m: float) -> tuple[int, int]:
        u = int(round(ox + (ay.y_yarim - y_m) * px_per_m))
        v = int(round(oy + (ay.x_max - x_m) * px_per_m))
        return u, v

    def xy_to_px_dizi(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # xy_to_px ile ayni (float64 + yarida-cifte yuvarlama, Python round() gibi)
        u = np.rint(ox + (ay.y_yarim - y.astype(np.float64)) * px_per_m)
        v = np.rint(oy + (ay.x_max - x.astype(np.float64)) * px_per_m)
        return np.stack([u, v], axis=-1).astype(np.int32)

    nx, ny = planlayici.nx, planlayici.ny
    bev_rgb = np.full((nx, ny, 3), (26, 30, 38), np.uint8)

    gor = karar.bev_gorunur
    cls_pos = np.maximum(karar.bev_sinif, 0)
    sinif_renk = (lut_bgr[cls_pos].astype(np.float32) * 0.45 + 22.0).astype(np.uint8)
    bev_rgb = np.where(gor[..., None], sinif_renk, bev_rgb)

    soft_zone = (~karar.bev_engel) & (karar.bev_mesafe < ay.yumusak_tampon)
    soft_int = np.clip((ay.yumusak_tampon - karar.bev_mesafe) / max(ay.yumusak_tampon - ay.robot_yaricap, 1e-3), 0.0, 1.0)
    soft_col = np.zeros((nx, ny, 3), np.uint8)
    soft_col[..., 2] = (soft_int * 210).astype(np.uint8)
    soft_col[..., 1] = (soft_int * 110).astype(np.uint8)
    soft_col[..., 0] = (soft_int * 20).astype(np.uint8)
    bev_rgb = np.where(soft_zone[..., None], np.clip(bev_rgb * 0.45 + soft_col * 0.75, 0, 255).astype(np.uint8), bev_rgb)

    hard_zone = (~karar.bev_engel) & (karar.bev_mesafe < ay.robot_yaricap)
    bev_rgb[hard_zone] = (35, 55, 165)
    bev_rgb[karar.bev_engel] = (45, 50, 235)

    x_grid_h = int(round((ay.x_max - ay.x_min) * px_per_m))
    bev_resized = cv2.resize(bev_rgb, (map_w, max(1, x_grid_h)), interpolation=cv2.INTER_NEAREST)
    map_box = np.full((map_h, map_w, 3), (20, 23, 30), np.uint8)
    map_box[0:x_grid_h, 0:map_w] = bev_resized

    rx_b = map_w // 2
    ry_b = map_h
    for r_m in range(1, int(ay.x_max) + 1):
        rad = int(round(r_m * px_per_m))
        cv2.ellipse(map_box, (rx_b, ry_b), (rad, rad), 0, 180, 360, (62, 72, 88), 1, AA)
        ly_b = ry_b - rad
        if o.p(12) < ly_b < map_h - o.p(6):
            cv2.putText(map_box, f"{r_m}m", (rx_b + o.p(4), ly_b + o.p(4)), FONT, o.f(0.36), (165, 178, 198), 1, AA)

    img[oy: oy + map_h, ox: ox + map_w] = map_box
    cv2.rectangle(img, (ox, oy), (ox + map_w, oy + map_h), (75, 86, 104), 1)
    rx, ry = xy_to_px(0.0, 0.0)

    hedef_aci = hedef_yon * math.radians(45.0)
    gx, gy = xy_to_px(1.6 * math.cos(hedef_aci), 1.6 * math.sin(hedef_aci))
    cv2.arrowedLine(img, (rx, ry), (gx, gy), (220, 120, 255), 1, AA, tipLength=0.18)

    # DWA aday yaylari: her omega icin tek temsilci (gecerli -> en yuksek skor, yoksa en uzun yol)
    yk = karar.yaylar
    if yk is not None:
        uygun, kapali = [], []
        for i in yk.temsilciler():
            s = int(yk.son[i])
            if s < 2:
                continue
            pts = xy_to_px_dizi(yk.traj_x[i, :s], yk.traj_y[i, :s])
            (uygun if yk.gecerli[i] else kapali).append(pts)
        if kapali:
            cv2.polylines(img, kapali, False, (55, 55, 130), 1, AA)
        if uygun:
            cv2.polylines(img, uygun, False, (140, 175, 70), 1, AA)

    rota = karar.secilen_rota
    if rota.shape[0] >= 2:
        pts = xy_to_px_dizi(rota[:, 0], rota[:, 1])
        act_col = ACTION_COLORS.get(karar.eylem.value, (60, 235, 130))
        rad_px = max(2, int(round(ay.robot_yaricap * px_per_m)))
        for p in pts[::5]:
            cv2.circle(img, (int(p[0]), int(p[1])), rad_px, (60, 135, 95), 1, AA)
        cv2.polylines(img, [pts], False, (0, 0, 0), max(3, o.p(5)), AA)
        cv2.polylines(img, [pts], False, act_col, max(2, o.p(3)), AA)
        cv2.circle(img, (int(pts[-1][0]), int(pts[-1][1])), max(3, o.p(5)), (0, 255, 255), -1, AA)

    r_px = max(4, int(round(ay.robot_yaricap * px_per_m)))
    cv2.circle(img, (rx, ry), r_px, (240, 245, 255), 2, AA)
    tri = np.array([[rx, ry - r_px - 4], [rx - 6, ry + 4], [rx + 6, ry + 4]], np.int32)
    cv2.fillConvexPoly(img, tri, (0, 235, 255))

    leg = "Kirmizi: Engel | Turuncu: Tampon | Yesil yay: Uygun | Kalin: Secilen DWA | Mor: Hedef"
    cv2.putText(img, leg, (o.p(12), ph - o.p(10)), FONT, o.f(0.38), (175, 185, 200), 1, AA)
    draw_panel_title(img, f"3. 2B KUSBAKISI YEREL HARITA (0-{ay.x_max:.0f}m) + DWA YAYLARI", o.S)
    return img


# ------------------------------------------------------------------ panel 4: telemetri + IMU + sinif dagilimi
def draw_hud_panel(karar, model, cls: np.ndarray, imu: dict | None, egim: float, yaw_rate: float,
                   hedef_yon: float, ay, pw: int, ph: int, imu_yok_yazisi: str | None = None) -> np.ndarray:
    """kart_dwa_canli.draw_live_hud_panel ile ayni icerik (olceklenebilir)."""
    o = _Olcek(pw / 640.0)
    p, f = o.p, o.f
    img = np.full((ph, pw, 3), (24, 27, 34), np.uint8)
    draw_panel_title(img, "4. DWA ROTA + GERCEK ICM-20948 IMU + SINIF DAGILIMI", o.S)

    act = karar.eylem.value
    acol = ACTION_COLORS.get(act, (220, 220, 220))

    cv2.rectangle(img, (p(12), p(34)), (p(212), p(96)), acol, -1)
    cv2.rectangle(img, (p(12), p(34)), (p(212), p(96)), (245, 245, 245), 1)
    cv2.putText(img, act, (p(22), p(76)), FONT, f(0.92), (15, 15, 18), 2, AA)

    cv2.putText(img, f"Durum: {karar.dugum}   Uygun Yay: {karar.gecerli_yay_sayisi}/{karar.toplam_yay_sayisi}",
                (p(224), p(54)), FONT, f(0.52), (240, 244, 250), 1, AA)
    sebep = tr(karar.sebep)
    cv2.putText(img, sebep[:48], (p(224), p(76)), FONT, f(0.43), (185, 200, 220), 1, AA)
    if len(sebep) > 48:
        cv2.putText(img, sebep[48:96], (p(224), p(93)), FONT, f(0.43), (185, 200, 220), 1, AA)

    y = 116
    v_ratio = min(max(karar.hiz / max(ay.v_max, 1e-3), 0.0), 1.0)
    cv2.putText(img, f"Hiz v: {karar.hiz:.2f} m/s  (egim limiti: {karar.v_egim:.2f} m/s)",
                (p(12), p(y)), FONT, f(0.46), (225, 232, 240), 1, AA)
    cv2.rectangle(img, (p(12), p(y + 6)), (p(310), p(y + 20)), (48, 52, 64), -1)
    cv2.rectangle(img, (p(12), p(y + 6)), (p(12 + 298 * v_ratio), p(y + 20)), acol, -1)

    dx0, dx1 = p(330), pw - p(14)
    dmid = (dx0 + dx1) // 2
    cv2.putText(img, f"Acisal w: {karar.omega:+.2f} rad/s  (+SOL / -SAG)",
                (dx0, p(y)), FONT, f(0.45), (225, 232, 240), 1, AA)
    cv2.rectangle(img, (dx0, p(y + 6)), (dx1, p(y + 20)), (48, 52, 64), -1)
    cv2.line(img, (dmid, p(y + 4)), (dmid, p(y + 22)), (220, 220, 220), 1)
    dlen = int((dx1 - dx0) * 0.5 * karar.direksiyon)
    if dlen > 0:
        cv2.rectangle(img, (dmid - dlen, p(y + 6)), (dmid, p(y + 20)), (255, 200, 60), -1)
    elif dlen < 0:
        cv2.rectangle(img, (dmid, p(y + 6)), (dmid - dlen, p(y + 20)), (60, 180, 255), -1)

    y = 156
    cv2.line(img, (p(12), p(y - 14)), (pw - p(12), p(y - 14)), (55, 62, 76), 1)
    cv2.putText(img, f"Aciklik: {karar.min_aciklik:.2f}m  |  Rota: {karar.yol_uzunlugu:.2f}m  |  Hedef: {hedef_yon*45:+.0f} deg",
                (p(12), p(y)), FONT, f(0.45), (215, 230, 245), 1, AA)

    y = 182
    egim_col = (55, 70, 255) if abs(egim) >= ay.egim_ayarlari.egim_dur else (
        (45, 195, 255) if abs(egim) > ay.egim_ayarlari.egim_yavaslama_baslangic else (120, 225, 145)
    )
    if imu is not None:
        iv = imu.get("ivme", [0, 0, 0])
        jr = imu.get("jiro", [0, 0, 0])
        fark = imu.get("fark_ms", 0.0)
        cv2.putText(img, f"GERCEK IMU | Egim: {egim:+5.1f} deg | Yaw: {yaw_rate:+.2f} rad/s | Fark: {fark:.1f} ms",
                    (p(12), p(y)), FONT, f(0.43), egim_col, 1, AA)
        cv2.putText(img, f"Ivme (m/s2): [{iv[0]:+.2f}, {iv[1]:+.2f}, {iv[2]:+.2f}]  Jiro: [{jr[0]:+.2f}, {jr[1]:+.2f}, {jr[2]:+.2f}]",
                    (p(12), p(y + 20)), FONT, f(0.41), (185, 200, 220), 1, AA)
    else:
        satir1 = imu_yok_yazisi or "IMU okunamadi (egim=0.0 deg varsayildi)"
        cv2.putText(img, f"{satir1} | Egim: {egim:+5.1f} deg",
                    (p(12), p(y)), FONT, f(0.42), (80, 180, 255), 1, AA)
        cv2.putText(img, "Not: IMU icin gemstone-panel.service ya da /dev/spidev0.3 gerekli.",
                    (p(12), p(y + 20)), FONT, f(0.40), (150, 165, 185), 1, AA)

    gor_say = int(karar.bev_gorunur.sum())
    gor_oran = gor_say / max(karar.bev_gorunur.size, 1) * 100.0
    eng_oran = float((karar.bev_gorunur & karar.bev_engel).sum()) / max(gor_say, 1) * 100.0
    cv2.putText(img, f"2B Harita Gorunur: %{gor_oran:.0f}   |   Gorunur Alanda Engel: %{eng_oran:.0f}",
                (p(12), p(y + 44)), FONT, f(0.43), (175, 190, 210), 1, AA)

    y = 282
    cv2.line(img, (p(12), p(y - 14)), (pw - p(12), p(y - 14)), (55, 62, 76), 1)
    sh = sinif_paylari(cls, model.n_cls)
    for idx in range(model.n_cls):
        col_i = idx // 4
        row_i = idx % 4
        x0 = 12 + col_i * 314
        ry = y + row_i * 26
        c_bgr = tuple(int(v) for v in model.lut_bgr[idx])
        cv2.rectangle(img, (p(x0), p(ry - 10)), (p(x0 + 13), p(ry + 3)), c_bgr, -1)
        cv2.rectangle(img, (p(x0), p(ry - 10)), (p(x0 + 13), p(ry + 3)), (200, 200, 200), 1)
        lbl = model.labels[idx][:18]
        cv2.putText(img, f"{lbl:<18s} {sh[idx] * 100.0:4.1f}%", (p(x0 + 19), p(ry + 1)),
                    FONT, f(0.40), (220, 226, 236), 1, AA)
        bx, bw = x0 + 206, 94
        cv2.rectangle(img, (p(bx), p(ry - 8)), (p(bx + bw), p(ry + 1)), (45, 50, 62), -1)
        cv2.rectangle(img, (p(bx), p(ry - 8)), (p(bx + bw * min(sh[idx], 1.0)), p(ry + 1)), c_bgr, -1)
    return img


# ------------------------------------------------------------------ tum pano
def sicaklik_rengi(t_c: float) -> tuple[int, int, int]:
    return (60, 80, 255) if t_c >= 75.0 else ((60, 210, 255) if t_c >= 60.0 else (150, 235, 170))


def pano_ciz(yer: Yerlesim, bgr, small, cls, depth, karar, planlayici, model,
             egim: float, imu: dict | None, yaw_rate: float, hedef_yon: float,
             ust_yazi: str, alt_yazi: str, alt_renk=(150, 235, 170),
             alpha: float = 0.55, show_depth: bool = False,
             ilerleme: float | None = None, kayit_isareti: bool = False,
             imu_yok_yazisi: str | None = None) -> np.ndarray:
    """4 paneli tek tuvalde birlestirir. Donen goruntu yer.W x yer.H boyutundadir."""
    pw, ph = yer.pw, yer.ph
    W, H = yer.W, yer.H
    o = _Olcek(yer.S)
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:yer.ust] = ARKA
    canvas[yer.ust + 2 * ph:] = ARKA

    top = yer.ust
    canvas[top: top + ph, 0:pw] = draw_camera_ar_panel(bgr, karar, planlayici, egim, pw, ph)
    canvas[top: top + ph, pw:W] = draw_seg_or_depth_panel(small, cls, depth, model.lut_bgr, alpha, show_depth, pw, ph)
    canvas[top + ph: top + 2 * ph, 0:pw] = draw_bev_dwa_panel(karar, planlayici, model.lut_bgr, hedef_yon, pw, ph)
    canvas[top + ph: top + 2 * ph, pw:W] = draw_hud_panel(karar, model, cls, imu, egim, yaw_rate, hedef_yon,
                                                         planlayici.ay, pw, ph, imu_yok_yazisi)

    cv2.line(canvas, (pw, top), (pw, top + 2 * ph), (70, 78, 92), 2)
    cv2.line(canvas, (0, top + ph), (W, top + ph), (70, 78, 92), 2)

    cv2.putText(canvas, tr(ust_yazi), (o.p(12), int(yer.ust * 0.66)), FONT, o.f(0.52), (235, 242, 252), 1, AA)
    if kayit_isareti:
        cv2.circle(canvas, (W - o.p(22), yer.ust // 2), max(4, o.p(8)), (40, 40, 245), -1, AA)

    by = top + 2 * ph
    if ilerleme is not None:
        prog = min(max(ilerleme, 0.0), 1.0)
        cv2.rectangle(canvas, (0, by), (W, by + o.p(6)), (40, 44, 54), -1)
        cv2.rectangle(canvas, (0, by), (int(W * prog), by + o.p(6)), (40, 220, 140), -1)
    cv2.putText(canvas, tr(alt_yazi), (o.p(12), by + int(yer.alt * 0.75)), FONT, o.f(0.46), alt_renk, 1, AA)
    return canvas


# ------------------------------------------------------------------ tek gorunum: model ciktisi + yon bilgisi
# Kanit videosu icin: kamera karesi ile ayni boyutta (960x600) tek goruntu. Ham kayitla yan yana konur.
EYLEM_YAZI = {"DUZ": "DUZ", "HAFIF_SOL": "HAFIF SOL", "SOL": "SOL", "HAFIF_SAG": "HAFIF SAG", "SAG": "SAG",
              "DON_SOL": "YERINDE SOL", "DON_SAG": "YERINDE SAG", "DUR": "DUR"}


def _saydam_kutu(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, renk=(12, 14, 18), a: float = 0.62):
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(roi, renk), a, roi, 1.0 - a, 0, roi)


def _cerceveli_yazi(img, text, org, olcek, renk, kalin=1):
    cv2.putText(img, text, org, FONT, olcek, (0, 0, 0), kalin + 3, AA)
    cv2.putText(img, text, org, FONT, olcek, renk, kalin, AA)


def _yon_ikonu(img: np.ndarray, cx: int, cy: int, r: int, eylem: str, direksiyon: float, renk):
    """r yaricapli alana yon oku (+direksiyon = sol) ya da DUR isareti cizer."""
    if eylem == "DUR":
        aci = np.deg2rad(np.arange(8) * 45.0 + 22.5)
        okt = np.stack([cx + r * np.cos(aci), cy + r * np.sin(aci)], axis=1).astype(np.int32)
        cv2.fillConvexPoly(img, okt, (40, 40, 220), AA)
        cv2.polylines(img, [okt], True, (245, 245, 245), max(2, r // 14), AA)
        cv2.rectangle(img, (cx - int(r * 0.6), cy - int(r * 0.16)), (cx + int(r * 0.6), cy + int(r * 0.16)),
                      (245, 245, 245), -1)
        return
    # Asagidan yukari egrilen ok; tam direksiyonda ~110 derece doner
    boy = 1.75 * r
    toplam = math.radians(110.0) * float(np.clip(direksiyon, -1.0, 1.0))
    n = 20
    ds = boy / n
    x, y = float(cx), cy + 0.85 * r
    pts = [(x, y)]
    for i in range(n):
        th = toplam * (i + 0.5) / n
        x -= math.sin(th) * ds
        y -= math.cos(th) * ds
        pts.append((x, y))
    pts = np.array(pts)
    # Egri kutunun ortasina gelsin
    pts[:, 0] += cx - 0.5 * (pts[:, 0].min() + pts[:, 0].max())
    pts[:, 1] += cy - 0.5 * (pts[:, 1].min() + pts[:, 1].max())
    kal = max(3, r // 5)
    gov = pts[: n - 1]
    cv2.polylines(img, [gov.astype(np.int32)], False, (0, 0, 0), kal + 4, AA)
    cv2.polylines(img, [gov.astype(np.int32)], False, renk, kal, AA)
    # Ok basi: son noktaya dogru ucgen
    uc = pts[-1]
    th = toplam
    ileri = np.array([-math.sin(th), -math.cos(th)])
    yan = np.array([ileri[1], -ileri[0]])
    taban = uc - ileri * (0.62 * r)
    bas = np.array([uc, taban + yan * (0.42 * r), taban - yan * (0.42 * r)]).astype(np.int32)
    cv2.polylines(img, [bas], True, (0, 0, 0), 4, AA)
    cv2.fillConvexPoly(img, bas, renk, AA)


def model_gorunumu_ciz(bgr: np.ndarray, cls: np.ndarray, karar, planlayici, model, egim: float,
                       alpha: float = 0.45, bilgi: str | None = None, sag_bilgi: str | None = None,
                       lejant: bool = True, kayit_isareti: bool = False) -> np.ndarray:
    """Kamera karesi + segmentasyon renkleri + yere izdusumlu DWA seridi + yon gostergesi.

    Donen goruntu bgr ile ayni boyuttadir; bgr degistirilmez (ham kayit ayni kareyi kullanir).
    """
    H, W = bgr.shape[:2]
    k = W / 960.0
    p = lambda v: int(round(v * k))  # noqa: E731

    # 1) Model ciktisi: sinif renkleri kamera karesinin uzerine
    if alpha > 0.01:
        seg = sinif_renkle(cls, model.lut_bgr)
        if seg.shape[:2] != (H, W):
            seg = cv2.resize(seg, (W, H), interpolation=cv2.INTER_NEAREST)
        img = cv2.addWeighted(bgr, 1.0 - alpha, seg, alpha, 0)
    else:
        img = bgr.copy()

    # 2) DWA'nin sectigi rota, yere izdusumlu serit
    ar_serit_ciz(img, karar, planlayici, egim, W / 640.0, dolgu=0.30)

    # 3) Yon gostergesi (alt orta)
    act = karar.eylem.value
    acol = ACTION_COLORS.get(act, (220, 220, 220))
    bw, bh = p(430), p(112)
    bx0 = (W - bw) // 2
    by0 = H - bh - p(12)
    _saydam_kutu(img, bx0, by0, bx0 + bw, by0 + bh, a=0.66)
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), acol, max(2, p(2)), AA)
    r = p(38)
    _yon_ikonu(img, bx0 + p(12) + r, by0 + bh // 2, r, act, karar.direksiyon, acol)

    tx = bx0 + p(108)
    _cerceveli_yazi(img, EYLEM_YAZI.get(act, act), (tx, by0 + p(42)), 1.15 * k, acol, max(2, p(3)))
    cv2.putText(img, f"v {karar.hiz:.2f} m/s   w {karar.omega:+.2f} rad/s", (tx, by0 + p(66)),
                FONT, 0.56 * k, (235, 240, 248), 1, AA)
    # Direksiyon cubugu (+ sol)
    cx0, cx1 = tx, bx0 + bw - p(16)
    cy = by0 + p(96)
    cm = (cx0 + cx1) // 2
    cv2.rectangle(img, (cx0, cy - p(5)), (cx1, cy + p(5)), (60, 64, 76), -1)
    d = int((cx1 - cx0) * 0.5 * float(np.clip(karar.direksiyon, -1.0, 1.0)))
    if d > 0:
        cv2.rectangle(img, (cm - d, cy - p(5)), (cm, cy + p(5)), acol, -1)
    elif d < 0:
        cv2.rectangle(img, (cm, cy - p(5)), (cm - d, cy + p(5)), acol, -1)
    cv2.line(img, (cm, cy - p(9)), (cm, cy + p(9)), (240, 240, 240), max(1, p(2)))
    cv2.putText(img, "SOL", (cx0, cy - p(9)), FONT, 0.38 * k, (200, 208, 220), 1, AA)
    cv2.putText(img, "SAG", (cx1 - p(26), cy - p(9)), FONT, 0.38 * k, (200, 208, 220), 1, AA)

    # 4) Sinif lejanti (alt sol)
    if lejant:
        n = model.n_cls
        satir = (n + 1) // 2
        lw, lh = p(250), p(14) + satir * p(21)
        lx0, ly0 = p(10), H - lh - p(12)
        _saydam_kutu(img, lx0, ly0, lx0 + lw, ly0 + lh, a=0.58)
        for i in range(n):
            x = lx0 + p(8) + (i // satir) * p(120)
            y = ly0 + p(10) + (i % satir) * p(21)
            c = tuple(int(v) for v in model.lut_bgr[i])
            cv2.rectangle(img, (x, y), (x + p(12), y + p(12)), c, -1)
            cv2.putText(img, tr(model.labels[i])[:15], (x + p(17), y + p(11)), FONT, 0.40 * k, (232, 236, 244), 1, AA)

    # 5) Ust bilgi seridi
    if bilgi or sag_bilgi or kayit_isareti:
        _saydam_kutu(img, 0, 0, W, p(30), a=0.55)
        if bilgi:
            cv2.putText(img, tr(bilgi), (p(10), p(20)), FONT, 0.50 * k, (235, 242, 252), 1, AA)
        x_sag = W - p(10)
        if kayit_isareti:
            cv2.circle(img, (x_sag - p(8), p(15)), p(7), (40, 40, 245), -1, AA)
            x_sag -= p(24)
        if sag_bilgi:
            (tw, _), _ = cv2.getTextSize(tr(sag_bilgi), FONT, 0.50 * k, 1)
            cv2.putText(img, tr(sag_bilgi), (x_sag - tw, p(20)), FONT, 0.50 * k, (235, 242, 252), 1, AA)
    return img
