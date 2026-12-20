"""Çatlak Radarı - kartta ve bilgisayarda ortak kullanılan yardımcılar.

Ön işleme eğitimdekiyle BİREBİR aynıdır: BGR → RGB, 768x432'ye INTER_AREA ile küçültme,
0-255 float, NCHW. Normalizasyon ((x-128)/64) modelin içindedir.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

GIRIS_H, GIRIS_W = 432, 768


def onisleme(bgr: np.ndarray, hizli: bool = False) -> np.ndarray:
    """BGR görüntü → 1x3xHxW float32 RGB (0-255). hizli=True: canlı demo için tek adımlı C yolu
    (bilineer küçültme; kart CPU'sunda ~4 kat hızlı). Değerlendirmede eğitimle aynı INTER_AREA kullanılır."""
    if hizli:
        try:
            return cv2.dnn.blobFromImage(bgr, 1.0, (GIRIS_W, GIRIS_H), swapRB=True, crop=False)
        except Exception:
            bgr = cv2.resize(bgr, (GIRIS_W, GIRIS_H), interpolation=cv2.INTER_LINEAR)
    if bgr.shape[:2] != (GIRIS_H, GIRIS_W):
        bgr = cv2.resize(bgr, (GIRIS_W, GIRIS_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def c7x_hazir_mi(bekle_sn: float = 60.0) -> bool:
    """Her uzak çekirdeğin (C7x ×2, R5F) TIDL haberleşme kanalını (rpmsg_chrdev ...-1.13) açmasını bekler.
    Kart yeni açıldığında ya da bir C7x açılışta takıldığında kanal eksik kalır ve TIDL 'IPC init failed' verir."""
    import time
    kok = Path("/sys/bus/rpmsg/devices")
    if not kok.is_dir():
        return True                      # kart dışı ortam (ör. derleme bilgisayarı)
    bitis = time.time() + bekle_sn
    while True:
        adlar = [p.name for p in kok.iterdir()]
        sanal = {a.split(".")[0] for a in adlar if ".rpmsg_ctrl." in a}
        hazir = {a.split(".")[0] for a in adlar if a.endswith(".rpmsg_chrdev.-1.13")}
        if sanal and sanal <= hazir:
            return True
        if time.time() > bitis:
            print(f"UYARI: Hızlandırıcı haberleşme kanalı eksik: {sorted(sanal - hazir)}. "
                  "Kartı yeniden başlatın (sudo reboot).", file=sys.stderr)
            return False
        time.sleep(2)


def oturum_ac(model: str, artifacts: str, cekirdek: int | None = None, zorla_cpu: bool = False):
    """TIDL hızlandırıcısıyla oturum açar; olmazsa CPU'ya düşer ve bunu açıkça söyler.
    Döner: (oturum, giriş_adı, 'TIDL' | 'CPU')"""
    import onnxruntime as ort

    saglayicilar = ort.get_available_providers()
    art = Path(artifacts)
    derlenmis = art.is_dir() and any(art.glob("*_tidl_net.bin"))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = os.cpu_count() or 4
    s, neden = None, ""
    if not zorla_cpu and "TIDLExecutionProvider" in saglayicilar and derlenmis:
        if c7x_hazir_mi():
            sec = {"artifacts_folder": str(art.resolve()), "debug_level": 0}
            if cekirdek is not None:
                sec["core_number"] = int(cekirdek)
            try:
                s = ort.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                         provider_options=[sec, {}], sess_options=so)
                tur = "TIDL"
            except Exception as h:
                neden = f"TIDL oturumu açılamadı ({str(h)[:120]}); kartı yeniden başlatmak çoğunlukla çözer"
        else:
            neden = "C7x haberleşme kanalı hazır değil"
    if s is None:
        neden = neden or ("zorla_cpu" if zorla_cpu else
                          "TIDLExecutionProvider yok" if "TIDLExecutionProvider" not in saglayicilar else
                          f"derlenmiş dosya yok: {art}")
        print(f"UYARI: Hızlandırıcı KULLANILMIYOR ({neden}); CPU ile çalışılıyor.", file=sys.stderr)
        s = ort.InferenceSession(model, providers=["CPUExecutionProvider"], sess_options=so)
        tur = "CPU"
    global GIRIS_H, GIRIS_W
    boy = s.get_inputs()[0].shape
    if isinstance(boy[2], int) and isinstance(boy[3], int):
        GIRIS_H, GIRIS_W = boy[2], boy[3]          # modelin giriş boyutu (ör. 432x768 ya da 224x384)
    return s, s.get_inputs()[0].name, tur


def tahmin_al(cikti: np.ndarray, esik: float = 0.0, min_alan: int = 0) -> np.ndarray:
    """Model çıktısı → (H,W) uint8 (0/1).
    (1,2,H,W) sınıf skorları (ArgMax'sız model; TIDL'de ArgMax derlemeyi kilitlediği için böyle) ya da
    (1,1,H,W) sınıf haritası kabul edilir."""
    c = np.asarray(cikti)
    if c.ndim == 4 and c.shape[1] == 2:
        fark = c[0, 1] - c[0, 0]
        if fark.shape != (GIRIS_H, GIRIS_W):
            # Son ×4 büyütmesi modelden çıkarılmışsa (çıkış 1/4 çözünürlükte) burada yapılır.
            # Bilineer büyütme doğrusal olduğundan sonuç, modelin içinde büyütüp karşılaştırmakla aynıdır.
            fark = cv2.resize(fark, (GIRIS_W, GIRIS_H), interpolation=cv2.INTER_LINEAR)
        m = (fark > esik).astype(np.uint8)       # esik > 0: daha emin olunan pikseller
        if min_alan > 0 and m.any():                              # küçük lekeleri at (yanlış alarm azaltır)
            n, et, ist, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            kucuk = np.where(ist[:, cv2.CC_STAT_AREA] < min_alan)[0]
            kucuk = kucuk[kucuk > 0]
            if len(kucuk):
                m[np.isin(et, kucuk)] = 0
        return m
    return (c.reshape(c.shape[-2], c.shape[-1]) == 1).astype(np.uint8)


def _iskelet(maske: np.ndarray) -> np.ndarray:
    m = (maske > 0).astype(np.uint8) * 255
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning(m) > 0
    sk = np.zeros_like(m)                      # yedek: morfolojik iskelet
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(m):
        er = cv2.erode(m, el)
        sk |= cv2.subtract(m, cv2.dilate(er, el))
        m = er
    return sk > 0


def _iskelet_uzunlugu(sk: np.ndarray) -> float:
    """8-bağlı iskelette kenar uzunlukları toplamı. Yatay/dikey komşu = 1, çapraz komşu = √2;
    aralarında yatay/dikey bir yol zaten varsa çapraz bağlantı sayılmaz (çift sayımı önler)."""
    p = np.pad(sk.astype(bool), 1)
    c = p[1:-1, 1:-1]
    sag, alt = p[1:-1, 2:], p[2:, 1:-1]
    duz = (c & sag).sum() + (c & alt).sum()
    sag_alt, sol_alt = p[2:, 2:], p[2:, :-2]
    sol = p[1:-1, :-2]
    capraz = (c & sag_alt & ~sag & ~alt).sum() + (c & sol_alt & ~sol & ~alt).sum()
    return float(duz + np.sqrt(2) * capraz)


def catlak_olc(maske: np.ndarray, mm_per_px: float | None = None, en_az_uzunluk: int = 15, en_cok: int = 12):
    """Her çatlak parçası için uzunluk ve en büyük genişlik (piksel, varsa mm).
    Uzunluk: iskelet pikselleri (çapraz adımlar √2 sayılır). Genişlik: iskelet üzerindeki 2×mesafe dönüşümü.
    Hız için iskelet ve mesafe dönüşümü yalnızca her parçanın kendi kutusunda hesaplanır (kart CPU'su yavaş)."""
    m = (maske > 0).astype(np.uint8)
    if not m.any():
        return []
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    adaylar = [i for i in range(1, n) if max(ist[i, 2], ist[i, 3]) >= en_az_uzunluk * 0.5]
    adaylar = sorted(adaylar, key=lambda i: -ist[i, 4])[:en_cok]          # en büyük parçalar
    sonuc = []
    for i in adaylar:
        x, y, w, h = (int(v) for v in ist[i, :4])
        alt = np.pad((etiket[y:y + h, x:x + w] == i).astype(np.uint8), 1)
        ski = _iskelet(alt)
        if ski.sum() < 2:
            continue
        uzunluk = _iskelet_uzunlugu(ski)
        if uzunluk < en_az_uzunluk:
            continue
        mesafe = cv2.distanceTransform(alt, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        genislik = float(max(2 * mesafe[ski].max() - 1, 1))
        p = {"kutu": [x, y, w, h], "uzunluk_px": round(uzunluk, 1), "max_genislik_px": round(genislik, 1)}
        if mm_per_px:
            p["uzunluk_mm"] = round(uzunluk * mm_per_px, 1)
            p["max_genislik_mm"] = round(genislik * mm_per_px, 2)
        sonuc.append(p)
    return sorted(sonuc, key=lambda d: -d["uzunluk_px"])
