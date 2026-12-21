"""OxiGuard öznitelik çıkarımı: eğitimde, test setinde ve kartta canlı çalışmada aynı kod.

Girdi, 10 Hz'e (GNSS hızına) indirgenmiş bir sensör penceresidir (PENCERE satır):

    t_s                      zaman, s
    gnss_n_m gnss_e_m gnss_d_m       GNSS konumu, yerel NED, m (kalkış noktasına göre)
    gnss_vn gnss_ve gnss_vd          GNSS hızı, NED, m/s
    gnss_hacc gnss_sacc gnss_uydu    yatay doğruluk (m), hız doğruluğu (m/s), uydu sayısı
    imu_ax imu_ay imu_az             ivmeölçer (özgül kuvvet), gövde ekseni FRD, m/s², 100 ms ortalaması
    imu_gx imu_gy imu_gz             jiroskop, gövde ekseni, rad/s, 100 ms ortalaması
    qw qx qy qz                      gövde→NED tutum dördeyi (jiroskop+ivmeölçer, GNSS kullanmadan)
    baro_irtifa_m                    barometrik irtifa, m

Fikir: sahte (spoof) bir GNSS sinyali konumu ve hızı kendi içinde tutarlı biçimde
kaydırabilir; ama araç gerçekte o ivmeyle hareket etmediği için IMU'nun ölçtüğü ivme ve
barometrenin ölçtüğü irtifa ile çelişir. Öznitelikler bu çelişkiyi pencere boyunca biriktirir.
"""

from __future__ import annotations

import numpy as np

PENCERE = 64          # 6,4 s @ 10 Hz
DT = 0.1
G = 9.80665
SUTUNLAR = [
    "t_s",
    "gnss_n_m", "gnss_e_m", "gnss_d_m",
    "gnss_vn", "gnss_ve", "gnss_vd",
    "gnss_hacc", "gnss_sacc", "gnss_uydu",
    "imu_ax", "imu_ay", "imu_az",
    "imu_gx", "imu_gy", "imu_gz",
    "qw", "qx", "qy", "qz",
    "baro_irtifa_m",
]
S = {ad: i for i, ad in enumerate(SUTUNLAR)}
OZNITELIK_SAYISI = 18


def _dordey_dondur(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Gövde ekseni vektörlerini (N,3) NED eksenine döndürür; q (N,4) = (w,x,y,z)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-9)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)
    return np.einsum("nij,nj->ni", r, v)


def oznitelikler(p: np.ndarray) -> np.ndarray:
    """(PENCERE, len(SUTUNLAR)) ham pencere → (OZNITELIK_SAYISI, PENCERE) float32."""
    p = np.asarray(p, dtype=np.float64)
    pos = p[:, [S["gnss_n_m"], S["gnss_e_m"], S["gnss_d_m"]]]
    vel = p[:, [S["gnss_vn"], S["gnss_ve"], S["gnss_vd"]]]
    f_govde = p[:, [S["imu_ax"], S["imu_ay"], S["imu_az"]]]
    q = p[:, [S["qw"], S["qx"], S["qy"], S["qz"]]]
    baro = p[:, S["baro_irtifa_m"]]

    # IMU'dan NED ivmesi: özgül kuvvet NED'e döndürülür, yerçekimi eklenir (D ekseni aşağı).
    a_ins = _dordey_dondur(q, f_govde)
    a_ins[:, 2] += G

    # GNSS hızının türevi (ilk satır ikinciye eşitlenir).
    a_gnss = np.diff(vel, axis=0, prepend=vel[:1]) / DT
    a_gnss[0] = a_gnss[1]

    # 1) Hız kalıntısı: GNSS hız değişimi − IMU ivmesinin integrali (yavaş sürüklemeyi biriktirir).
    dv_ins = np.cumsum(a_ins, axis=0) * DT
    dv_ins -= dv_ins[0]
    v_kalinti = (vel - vel[0]) - dv_ins

    # 2) Konum/hız öz-tutarlılığı: GNSS konum değişimi − GNSS hızının integrali (sıçramalar).
    dp_vel = np.cumsum((vel[1:] + vel[:-1]) * 0.5, axis=0) * DT
    dp_vel = np.vstack([np.zeros((1, 3)), dp_vel])
    p_kalinti = (pos - pos[0]) - dp_vel

    # 3) Barometre ile GNSS irtifa değişimi farkı (D aşağı → irtifa = −d).
    irtifa_kalinti = (baro - baro[0]) - (-(pos[:, 2] - pos[0, 2]))

    # 4) İvme farkı (anlık).
    a_fark = a_gnss - a_ins

    hacc = p[:, S["gnss_hacc"]]
    sacc = p[:, S["gnss_sacc"]]
    uydu = p[:, S["gnss_uydu"]]
    hiz = np.linalg.norm(vel[:, :2], axis=1)

    o = np.column_stack([
        v_kalinti / 2.0,                          # 0-2
        np.sign(p_kalinti) * np.log1p(np.abs(p_kalinti)) / 3.0,   # 3-5 (büyük sıçramalar için log ölçek)
        irtifa_kalinti / 5.0,                     # 6
        a_fark / 3.0,                             # 7-9
        a_ins / 3.0,                              # 10-12 (hareket bağlamı)
        np.sign(a_gnss) * np.log1p(np.abs(a_gnss)) / 2.0,  # 13-15
        hiz / 10.0,                               # 16
        (np.log1p(hacc) + np.log1p(sacc) - (uydu - 10.0) / 10.0) / 3.0,  # 17 alıcı kalitesi
    ])
    return np.clip(o, -10, 10).T.astype(np.float32)


def model_girdisi(pencereler: list[np.ndarray]) -> np.ndarray:
    """Pencere listesi → (N, OZNITELIK_SAYISI, PENCERE, 1) NCHW tensörü (TIDL dostu 2B evrişim)."""
    return np.stack([oznitelikler(p) for p in pencereler])[..., None]
