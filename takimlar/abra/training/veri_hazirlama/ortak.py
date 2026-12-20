"""Çıktı veri setine yazma yardımcıları (tüm kaynaklar aynı biçimde yazılır)."""
import json
import os

import cv2
import numpy as np

from siniflar import histogram

HEDEF_GENISLIK = 960  # kaydedilen görüntü genişliği (16:9 için 960x540)
# Derinlik PNG biçimi (KITTI standardı): uint16, değer = metre * 256, 0 = geçersiz.
# 16 bit milimetre 65,5 m'de kırpıyordu; SANPO derinliği 80 m'ye kadar gidiyor.
DERINLIK_OLCEK = 256.0


def boyutla(w, h, hedef_w=HEDEF_GENISLIK):
    if w <= hedef_w:
        return w, h
    s = hedef_w / w
    return hedef_w, int(round(h * s / 2) * 2)


def keskinlik(rgb):
    """Laplace varyansı (gri, 640 px genişliğe ölçekli): düşük = bulanık."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if g.shape[1] != 640:
        g = cv2.resize(g, (640, int(round(g.shape[0] * 640 / g.shape[1]))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def yaz(cikti, bolum, ad, rgb, maske, derinlik_m=None, kaynak_maske=None, kalite=92):
    """rgb: HxWx3 uint8 RGB; maske: HxW uint8 (0-6, 255); kaynak_maske: HxW uint8 orijinal
    etiket kimlikleri (maske ile aynı boyut); derinlik_m: HxW float (metre) ya da None."""
    h, w = maske.shape
    if kaynak_maske is not None and kaynak_maske.shape != maske.shape:
        raise ValueError(f"{ad}: kaynak maske boyutu farklı")
    W, H = boyutla(w, h)
    if (W, H) != (w, h):
        maske = cv2.resize(maske, (W, H), interpolation=cv2.INTER_NEAREST)
        if kaynak_maske is not None:
            kaynak_maske = cv2.resize(kaynak_maske, (W, H), interpolation=cv2.INTER_NEAREST)
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    for d in ("images", "masks") + (("masks_kaynak",) if kaynak_maske is not None else ()):
        os.makedirs(f"{cikti}/{d}/{bolum}", exist_ok=True)
    cv2.imwrite(f"{cikti}/images/{bolum}/{ad}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, kalite])
    if kaynak_maske is not None:
        cv2.imwrite(f"{cikti}/masks_kaynak/{bolum}/{ad}.png", kaynak_maske)
    if derinlik_m is not None:
        os.makedirs(f"{cikti}/depth/{bolum}", exist_ok=True)
        d = cv2.resize(derinlik_m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        d[~np.isfinite(d)] = 0
        d[d < 0] = 0
        if d.max() * DERINLIK_OLCEK > 65535:
            raise ValueError(f"{ad}: derinlik {d.max():.1f} m, PNG aralığını aşıyor")
        v = np.round(d * DERINLIK_OLCEK).astype(np.uint16)
        cv2.imwrite(f"{cikti}/depth/{bolum}/{ad}.png", v)
    # maske en son yazılır: betikler "maske varsa kare bitmiş" diye kabul eder
    cv2.imwrite(f"{cikti}/masks/{bolum}/{ad}.png", maske)
    return {"ad": ad, "bolum": bolum, "genislik": W, "yukseklik": H,
            "derinlik_var": derinlik_m is not None, "kaynak_maske": kaynak_maske is not None,
            "keskinlik": round(keskinlik(rgb), 1), "hist": histogram(maske)}


def kayit_ekle(yol, kayit):
    with open(yol, "a") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
