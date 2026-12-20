"""XFeat'in ag DISINDA kalan kismi, yalniz numpy ile (kartta torch yok; bu kod kartin islemcisinde calisir).

Ag (hizlandiricida) 3 ham cikti verir:
  tanimlar    (1,64,H/8,W/8) : her 8x8 hucre icin 64 sayilik "parmak izi"
  nokta_logit (1,65,H/8,W/8) : hucredeki 64 pikselden hangisinin nokta oldugu (+1 kanal "nokta yok")
  guven       (1,1,H/8,W/8)  : o bolgenin eslestirmeye ne kadar elverisli oldugu (0..1)
Bu dosya bunlardan nokta listesi + nokta basina 64 sayilik tanim cikarir. Ozgun kodla
(harici/accelerated_features/modules/xfeat.py, detectAndCompute) ayni matematik; esdegerlik
deney/xfeat_np_dogrula.py ile olculur.
"""
import numpy as np

A_KUBIK = -0.75  # PyTorch bicubic katsayisi


def on_isle(gri, maske=None):
    """Agdan cikarilan InstanceNorm: ortalamayi cikar, standart sapmaya bol. Maske varsa yalniz
    gecerli pikseller sayilir, gecersizler 0 (= ortalama) yapilir. Cikti (1,1,H,W) float32."""
    x = gri.astype(np.float32)
    s = x if maske is None else x[maske > 0]
    y = (x - s.mean()) / np.sqrt(s.var() + 1e-5)
    if maske is not None:
        y[maske == 0] = 0.0
    return y[None, None].astype(np.float32)


def nokta_haritasi(logit):
    """(1,65,h,w) -> (8h,8w): softmax, 'nokta yok' kanalini at, hucreleri piksele ac."""
    l = logit[0].astype(np.float32)
    e = np.exp(l - l.max(0, keepdims=True))
    p = e[:64] / e.sum(0, keepdims=True)
    h, w = p.shape[1:]
    return p.reshape(8, 8, h, w).transpose(2, 0, 3, 1).reshape(h * 8, w * 8)


def _max_suz(x, k=5):
    """k x k kayan pencerede en buyuk deger (MaxPool2d stride 1, kenar -sonsuz). Ayrilabilir: once satir, sonra sutun."""
    p = k // 2
    H, W = x.shape
    xp = np.pad(x, p, constant_values=-np.inf)
    a = xp[:, 0:W].copy()
    for d in range(1, k):
        np.maximum(a, xp[:, d:d + W], out=a)
    b = a[0:H].copy()
    for d in range(1, k):
        np.maximum(b, a[d:d + H], out=b)
    return b


def nms(hm, esik=0.05, k=5):
    """Yerel tepe bastirma: 5x5 komsulugunun en buyugu olan ve esigi gecen pikseller. (x, y) tamsayi."""
    tepe = (hm == _max_suz(hm, k)) & (hm > esik)
    ys, xs = np.nonzero(tepe)
    return np.stack([xs, ys], 1)


def _izgara(pos, H, W, hf, wf):
    """grid_sample(align_corners=False) koordinati: tam cozunurlukteki (x,y) -> ozellik haritasi pikseli."""
    ix = pos[:, 0].astype(np.float64) * wf / (W - 1) - 0.5
    iy = pos[:, 1].astype(np.float64) * hf / (H - 1) - 0.5
    return ix, iy


def _al(f, yi, xi):
    """f (C,h,w) icinden (yi,xi) noktalarini al; disari tasan 0 (padding_mode='zeros'). -> (N,C)"""
    C, h, w = f.shape
    ic = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
    v = f[:, np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].T
    return v * ic[:, None]


def ornekle(f, pos, H, W, kip):
    """f (C,hf,wf) ozellik haritasini tam cozunurlukteki pos (N,2) noktalarinda oku. -> (N,C)"""
    C, hf, wf = f.shape
    ix, iy = _izgara(pos, H, W, hf, wf)
    if kip == "nearest":
        return _al(f, np.rint(iy).astype(int), np.rint(ix).astype(int))
    x0, y0 = np.floor(ix).astype(int), np.floor(iy).astype(int)
    tx, ty = (ix - x0)[:, None], (iy - y0)[:, None]
    if kip == "bilinear":
        return (_al(f, y0, x0) * (1 - tx) * (1 - ty) + _al(f, y0, x0 + 1) * tx * (1 - ty)
                + _al(f, y0 + 1, x0) * (1 - tx) * ty + _al(f, y0 + 1, x0 + 1) * tx * ty)
    # bicubic: 4x4 komsu, PyTorch'un kubik evrisim katsayilari
    def kat(t):
        A = A_KUBIK
        c1 = lambda x: ((A + 2) * x - (A + 3)) * x * x + 1
        c2 = lambda x: ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
        return [c2(t + 1), c1(t), c1(1 - t), c2(2 - t)]
    kx, ky = kat(tx), kat(ty)
    out = 0.0
    for j in range(4):
        satir = 0.0
        for i in range(4):
            satir = satir + _al(f, y0 - 1 + j, x0 - 1 + i) * kx[i]
        out = out + satir * ky[j]
    return out


def _birim(v, eksen):
    return v / np.maximum(np.linalg.norm(v, axis=eksen, keepdims=True), 1e-12)


def nokta_ve_tanim(tanimlar, nokta_logit, guven, top_k=4096, esik=0.05):
    """Agin 3 ham ciktisi -> (noktalar (N,2) float32 x,y; tanimlar (N,64) float32 birim; puanlar (N,))."""
    M = _birim(tanimlar[0].astype(np.float32), 0)          # her hucrenin parmak izi birim uzunlukta
    hm = nokta_haritasi(nokta_logit)
    H, W = hm.shape
    pos = nms(hm, esik)
    if len(pos) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), np.zeros(0, np.float32)
    puan = ornekle(hm[None], pos, H, W, "nearest")[:, 0] * ornekle(guven[0], pos, H, W, "bilinear")[:, 0]
    puan[(pos[:, 0] == 0) & (pos[:, 1] == 0)] = -1
    sira = np.argsort(-puan, kind="stable")[:top_k]
    pos, puan = pos[sira], puan[sira]
    d = _birim(ornekle(M, pos, H, W, "bicubic"), 1)
    gec = puan > 0
    return pos[gec].astype(np.float32), d[gec].astype(np.float32), puan[gec].astype(np.float32)
