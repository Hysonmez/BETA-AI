"""Referans görüntüyü hedefe hizalar.

Pul ve segman referans noktası değildir. Güvenilir dönüş yoksa
çağıran UNKNOWN bırakır. Hata kodu yazılmaz.
"""

import cv2 as cv
import numpy as np


def hizala(referans, hedef, disla_referans=None, onsel=None, ust_kes=None, govde_noktalari=None):
    """Gövde özellikleriyle affine veya homography döndürür."""
    bos = {
        "guvenilir": False,
        "yontem": None,
        "matris": None,
        "iceride": 0,
        "hata_px": None,
        "olcek": None,
        "gerekce": "Hizalama baslamadi.",
    }
    if referans is None or hedef is None or getattr(referans, "size", 0) == 0 or getattr(hedef, "size", 0) == 0:
        bos["gerekce"] = "Referans veya hedef goruntu yok."
        return bos
    gri_r = _gri(referans)
    gri_h = _gri(hedef)
    maske_r = _maske(gri_r.shape, disla_referans, ust_kes)
    hedef_daire = _aktar_daire(disla_referans, onsel) if onsel is not None else disla_referans
    maske_h = _maske(gri_h.shape, hedef_daire, ust_kes)
    algilayici = cv.ORB_create(nfeatures=2000, fastThreshold=8)
    k1, d1 = algilayici.detectAndCompute(gri_r, maske_r)
    k2, d2 = algilayici.detectAndCompute(gri_h, maske_h)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        bos["gerekce"] = "Govde ozelligi yetersiz. Pul ve segman kullanilmadi."
        return bos
    eslesme = cv.BFMatcher(cv.NORM_HAMMING)
    try:
        ciftler = eslesme.knnMatch(d1, d2, k=2)
    except cv.error:
        bos["gerekce"] = "Ozellik eslestirme basarisiz."
        return bos
    iyi = []
    for cift in ciftler:
        if len(cift) < 2:
            continue
        yakin, uzak = cift
        if yakin.distance < 0.75 * uzak.distance:
            iyi.append(yakin)
    if len(iyi) < 8:
        bos["gerekce"] = "Govde eslesmesi yetersiz ({0}).".format(len(iyi))
        bos["iceride"] = len(iyi)
        return bos
    kaynak = np.float32([k1[m.queryIdx].pt for m in iyi])
    hedef_nokta = np.float32([k2[m.trainIdx].pt for m in iyi])
    adaylar = []
    homografi, ic_h = cv.findHomography(kaynak, hedef_nokta, cv.RANSAC, 3.0)
    if homografi is not None and ic_h is not None:
        adaylar.append(("homography", homografi, ic_h.ravel().astype(bool), kaynak, hedef_nokta))
    afin, ic_a = cv.estimateAffinePartial2D(kaynak, hedef_nokta, method=cv.RANSAC, ransacReprojThreshold=3.0)
    if afin is not None and ic_a is not None:
        matris = np.eye(3, dtype=np.float64)
        matris[:2, :] = afin
        adaylar.append(("affine", matris, ic_a.ravel().astype(bool), kaynak, hedef_nokta))
    secilen = None
    for yontem, matris, icinde, src, dst in adaylar:
        sayi = int(icinde.sum())
        if sayi < 8:
            continue
        hata = _yeniden_hata(matris, src[icinde], dst[icinde])
        olcek = _olcek(matris)
        if hata is None or olcek is None or not 0.7 <= olcek <= 1.4:
            continue
        if yontem == "homography" and sayi >= 12 and hata <= 2.5:
            secilen = (yontem, matris, sayi, hata, olcek)
            break
        if secilen is None and sayi >= 8 and hata <= 3.0:
            secilen = (yontem, matris, sayi, hata, olcek)
    if secilen is None:
        bos["iceride"] = len(iyi)
        bos["gerekce"] = "Olcek veya yeniden izdusum hizalamayi guvenilir kilmiyor."
        return bos
    yontem, matris, sayi, hata, olcek = secilen
    if onsel is not None and not _onsel_uyumu(matris, np.asarray(onsel, dtype=np.float64), referans.shape, govde_noktalari):
        bos["iceride"] = sayi
        bos["hata_px"] = round(hata, 3)
        bos["olcek"] = round(olcek, 3)
        bos["gerekce"] = "Ozellik hizasi kamera geometrisiyle uyusmuyor."
        return bos
    return {
        "guvenilir": True,
        "yontem": yontem,
        "matris": matris,
        "iceride": sayi,
        "hata_px": round(float(hata), 3),
        "olcek": round(float(olcek), 3),
        "gerekce": "Govde ozellikleri hizalandi.",
    }


def aktar(matris, x, y):
    nokta = np.asarray(matris, dtype=np.float64) @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(nokta[2]) < 1e-8:
        return None
    return float(nokta[0] / nokta[2]), float(nokta[1] / nokta[2])


def referansi_burk(referans, matris, hedef_sekil):
    yukseklik, genislik = hedef_sekil[:2]
    return cv.warpPerspective(referans, np.asarray(matris, dtype=np.float64), (genislik, yukseklik))


def _gri(goruntu):
    return cv.cvtColor(goruntu, cv.COLOR_BGR2GRAY) if goruntu.ndim == 3 else goruntu


def _maske(sekil, daireler, ust_kes=None):
    maske = np.full(sekil[:2], 255, np.uint8)
    if ust_kes is not None:
        maske[: int(sekil[0] * float(ust_kes)), :] = 0
    for daire in daireler or []:
        if len(daire) != 3:
            continue
        cx, cy, yaricap = daire
        if yaricap <= 1:
            continue
        cv.circle(maske, (int(round(cx)), int(round(cy))), int(round(yaricap)), 0, -1)
    return maske


def _aktar_daire(daireler, matris):
    sonuc = []
    for daire in daireler or []:
        yer = aktar(matris, daire[0], daire[1])
        if yer is None:
            continue
        sonuc.append((yer[0], yer[1], daire[2] * _olcek(matris)))
    return sonuc


def _yeniden_hata(matris, kaynak, hedef):
    if len(kaynak) == 0:
        return None
    fark = []
    for (x, y), (hx, hy) in zip(kaynak, hedef):
        yer = aktar(matris, float(x), float(y))
        if yer is None:
            return None
        fark.append(float(np.hypot(yer[0] - hx, yer[1] - hy)))
    return float(np.median(fark))


def _olcek(matris):
    dogrusal = np.asarray(matris, dtype=np.float64)[:2, :2]
    try:
        deger = np.linalg.svd(dogrusal, compute_uv=False)
    except np.linalg.LinAlgError:
        return None
    if deger[0] <= 1e-6:
        return None
    return float(np.mean(deger))


def aydinlat(kaynak, hedef, maske):
    """Gövde piksellerinden kazanç. Yuva pikselleri kazanca katılmaz."""
    if maske is None or int((maske > 0).sum()) < 800:
        return None
    gri_k = _gri(kaynak).astype(np.float64)
    gri_h = _gri(hedef).astype(np.float64)
    secim = maske > 0
    ks = gri_k[secim]
    hs = gri_h[secim]
    matris = np.stack([ks, np.ones_like(ks)], 1)
    cozum, *_ = np.linalg.lstsq(matris, hs, rcond=None)
    kazanc, ofset = float(cozum[0]), float(cozum[1])
    if not 0.55 <= kazanc <= 1.8:
        return None
    return np.clip(kaynak.astype(np.float64) * kazanc + ofset, 0, 255).astype(np.uint8)


def _onsel_uyumu(matris, onsel, sekil, govde_noktalari=None):
    if govde_noktalari:
        noktalar = [(float(p[0]), float(p[1])) for p in govde_noktalari]
        sinir = 6.0
    else:
        yukseklik, genislik = sekil[:2]
        noktalar = ((0, 0), (genislik - 1, 0), (0, yukseklik - 1), (genislik - 1, yukseklik - 1))
        sinir = 4.0
    fark = []
    for x, y in noktalar:
        a = aktar(matris, x, y)
        b = aktar(onsel, x, y)
        if a is None or b is None:
            return False
        fark.append(float(np.hypot(a[0] - b[0], a[1] - b[1])))
    return bool(fark) and float(np.median(fark)) <= sinir
