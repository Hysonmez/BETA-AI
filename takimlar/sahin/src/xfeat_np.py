"""XFeat'in ag DISINDA kalan kismi, yalniz numpy ile (kartta torch yok; bu kod kartin islemcisinde calisir).

Ag (hizlandiricida) 3 ham cikti verir:
  tanimlar    (1,64,H/8,W/8) : her 8x8 hucre icin 64 sayilik "parmak izi"
  nokta_logit (1,65,H/8,W/8) : hucredeki 64 pikselden hangisinin nokta oldugu (+1 kanal "nokta yok")
  guven       (1,1,H/8,W/8)  : o bolgenin eslestirmeye ne kadar elverisli oldugu (0..1)
Bu dosya bunlardan nokta listesi + nokta basina 64 sayilik tanim cikarir. Ozgun kodla
(harici/accelerated_features/modules/xfeat.py, detectAndCompute) ayni matematik; esdegerlik
deney/xfeat_np_dogrula.py ile olculur.
"""
import ctypes
import pathlib
import sys
import cv2
import numpy as np

A_KUBIK = -0.75  # PyTorch bicubic katsayisi


def _hizli_yukle():
    """Derlenmis C++/NEON kutuphanesini (src/_hizli.so) yukle; yoksa ya da mimari uymazsa None doner."""
    yol = pathlib.Path(__file__).resolve().parent / "_hizli.so"
    if not yol.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(yol))
    except OSError as e:
        print(f"UYARI: {yol.name} yuklenemedi ({e}); numpy yedegi kullanilacak", file=sys.stderr, flush=True)
        return None
    f32p = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i8p = ctypes.POINTER(ctypes.c_int8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.sahin_on_isle.argtypes = [u8p, u8p, ctypes.c_int, f32p]
    lib.sahin_on_isle.restype = None
    lib.sahin_xfeat_son_islem.argtypes = [
        f32p, f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, f32p, f32p, f32p
    ]
    lib.sahin_xfeat_son_islem.restype = ctypes.c_int
    lib.sahin_nicemle_i8.argtypes = [f32p, ctypes.c_int, ctypes.c_float, i8p]
    lib.sahin_nicemle_i8.restype = None
    lib.sahin_mnn_yerel_i8.argtypes = [
        f32p, i8p, ctypes.c_int, i8p, ctypes.c_int, i32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        i32p,
    ]
    lib.sahin_mnn_yerel_i8.restype = ctypes.c_int
    lib.sahin_mnn_genis_i8.argtypes = [i8p, ctypes.c_int, i8p, ctypes.c_int, i32p]
    lib.sahin_mnn_genis_i8.restype = ctypes.c_int
    return lib


HIZLI = _hizli_yukle()
INT8_OLCEK = 176.0     # _hizli.cpp'deki 16 bit toplam bunu varsayar: 176'dan BUYUK yapma (tasma)


def nicemle_i8(v, olcek=INT8_OLCEK):
    """(N, 64) float32 birim tanimlari sabit olcekle int8'e cevir (p100<=0.59, olcek 176 -> %0 kirpma)."""
    vc = np.ascontiguousarray(v, dtype=np.float32)
    out = np.empty(vc.shape, dtype=np.int8)
    if HIZLI is not None:
        HIZLI.sahin_nicemle_i8(
            vc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vc.shape[0], float(olcek),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
    else:
        np.clip(np.rint(vc * olcek), -127, 127, out=out, casting="unsafe")
    return out


def _on_isle_np(gri, maske=None):
    """Agdan cikarilan InstanceNorm: ortalamayi cikar, standart sapmaya bol. Maske varsa yalniz
    gecerli pikseller sayilir, gecersizler 0 (= ortalama) yapilir. Cikti (1,1,H,W) float32."""
    x = gri.astype(np.float32)
    s = x if maske is None else x[maske > 0]
    y = (x - s.mean()) / np.sqrt(s.var() + 1e-5)
    if maske is not None:
        y[maske == 0] = 0.0
    return y[None, None].astype(np.float32)


def on_isle(gri, maske=None):
    if HIZLI is not None and gri.dtype == np.uint8:
        g = np.ascontiguousarray(gri)
        out = np.empty((1, 1, g.shape[0], g.shape[1]), dtype=np.float32)
        if maske is None:
            mp = ctypes.POINTER(ctypes.c_uint8)()
        else:
            m = np.ascontiguousarray(maske, dtype=np.uint8)
            mp = m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        HIZLI.sahin_on_isle(
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            mp, g.size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out
    return _on_isle_np(gri, maske)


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


def _max_suz_cv(x, k=5):
    """_max_suz ile ayni sonuc, OpenCV ile (hizli). dilate'in varsayilan kenar degeri -sonsuz gibi davranir
    (kenar disi hesaba katilmaz); en buyugu secmek yuvarlama icermez -> bit bit ayni (deney/s5_xfeat_hiz.py)."""
    return cv2.dilate(np.ascontiguousarray(x, np.float32), np.ones((k, k), np.uint8))


def nms(hm, esik=0.05, k=5):
    """Yerel tepe bastirma: 5x5 komsulugunun en buyugu olan ve esigi gecen pikseller. (x, y) tamsayi."""
    tepe = (hm == _max_suz_cv(hm, k)) & (hm > esik)
    ys, xs = np.nonzero(tepe)
    return np.stack([xs, ys], 1)


def _izgara(pos, H, W, hf, wf):
    """grid_sample(align_corners=False) koordinati: tam cozunurlukteki (x,y) -> ozellik haritasi pikseli."""
    ix = pos[:, 0].astype(np.float64) * wf / (W - 1) - 0.5
    iy = pos[:, 1].astype(np.float64) * hf / (H - 1) - 0.5
    return ix, iy


def _al(fT, yi, xi):
    """fT (h,w,C) icinden (yi,xi) noktalarini al; disari tasan 0 (padding_mode='zeros'). -> (N,C)
    Tanimlar bellekte (h,w,C) dizili oldugu icin her nokta tek parca okunur (eski (C,h,w) okumadan ~10 kat hizli).
    Donus dizilimi eskisiyle ayni (Fortran sirali) tutulur: sonraki toplamalar ayni sirada yapilir, sonuc bit bit ayni."""
    h, w, C = fT.shape
    ic = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
    v = np.asfortranarray(fT[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)])
    return v * ic[:, None]


def ornekle(f, pos, H, W, kip):
    """f (C,hf,wf) ozellik haritasini tam cozunurlukteki pos (N,2) noktalarinda oku. -> (N,C)"""
    C, hf, wf = f.shape
    ix, iy = _izgara(pos, H, W, hf, wf)
    f = np.ascontiguousarray(f.transpose(1, 2, 0))       # (C,h,w) -> (h,w,C), bir kez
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


def _nokta_ve_tanim_np(tanimlar, nokta_logit, guven, top_k=4096, esik=0.05):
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


def nokta_ve_tanim(tanimlar, nokta_logit, guven, top_k=4096, esik=0.05):
    """Agin 3 ham ciktisi -> (noktalar (N,2) float32 x,y; tanimlar (N,64) float32 birim; puanlar (N,)).
    C++/NEON kutuphanesi yukluyse onu kullanir; yoksa numpy yedegine duser."""
    if HIZLI is None:
        return _nokta_ve_tanim_np(tanimlar, nokta_logit, guven, top_k=top_k, esik=esik)
    t = np.ascontiguousarray(tanimlar[0], dtype=np.float32)
    l = np.ascontiguousarray(nokta_logit[0], dtype=np.float32)
    g = np.ascontiguousarray(guven[0, 0], dtype=np.float32)
    _, hf, wf = t.shape
    out_kp = np.empty((top_k, 2), dtype=np.float32)
    out_desc = np.empty((top_k, 64), dtype=np.float32)
    out_puan = np.empty((top_k,), dtype=np.float32)
    f32p = ctypes.POINTER(ctypes.c_float)
    n = HIZLI.sahin_xfeat_son_islem(
        t.ctypes.data_as(f32p),
        l.ctypes.data_as(f32p),
        g.ctypes.data_as(f32p),
        hf, wf, int(top_k), float(esik),
        out_kp.ctypes.data_as(f32p),
        out_desc.ctypes.data_as(f32p),
        out_puan.ctypes.data_as(f32p),
    )
    return out_kp[:n], out_desc[:n], out_puan[:n]
