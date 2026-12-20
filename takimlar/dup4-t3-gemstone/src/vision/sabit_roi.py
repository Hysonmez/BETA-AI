"""Sabit kamera ROI. ORB bu modda çalışmaz.

Kalibrasyon geçersizse veya dolu ile boş referans ayrılmıyorsa yuva UNKNOWN kalır.
YOLO kutusu yokluğu eksiklik değildir. Çelişen kanıt FULL veya MISSING yazmaz.
Eşik bu modülde öğrenilmez; kalibrasyon kaydındaki donmuş değeri okur.
Hata kodu üretmez.
"""

from pathlib import Path

import cv2 as cv
import numpy as np

KOK = Path(__file__).resolve().parents[2]
_GORUNTU = {}

YONTEMLER = (
    "ncc_fark",
    "ssim_fark",
    "canny_fark",
    "halka",
    "elips",
    "aydinlatma_ncc",
    "benzerlik_fark",
)


def sabit_karar(goruntu, tespitler, profil, ayar, ad, roi):
    from vision.yuva import _gercek_ortulme, _kayit, _parca_var, _sinif_var

    if profil.get("dogrulanmis") is not True:
        return _kayit("yetersiz", "Sabit kamera kalibrasyonu dogrulanmadi.", roi, "gorunur", "bilinmiyor")
    govde = govde_uyumu(goruntu, profil)
    if not govde.get("guvenilir"):
        kayit = _kayit(
            "yetersiz",
            govde.get("gerekce") or "Sabit kamera kalibrasyonu bu karede gecersiz. Yuva UNKNOWN kalir.",
            roi,
            "gorunur",
            "bilinmiyor",
        )
        kayit["govde"] = govde
        kayit["yontemler"] = {}
        return kayit
    if _gercek_ortulme(goruntu, tespitler, ad, roi, ayar):
        kayit = _kayit("ortulu", "Kontrol halkasi okunmuyor. Baska bir parca bu halkayi kapatiyor.", roi, "ortulu", "bilinmiyor")
        kayit["govde"] = govde
        return kayit
    kirp = _kirp(goruntu, roi)
    bos, dolu = _referanslar(profil, ad, roi)
    ham = ham_olcum(kirp, bos, dolu)
    secim = (profil.get("parca_esik") or {}).get(ad) or {}
    yontem = secim.get("yontem")
    skor = None if yontem not in ham else ham.get(yontem)
    kanit = _kanit(skor, secim)
    kutu = _kutu_yuvada(tespitler, ad, roi)
    baska = _sinif_var(tespitler, ad) and not kutu
    kayit = _birlestir(kanit, kutu, baska, roi, _kayit)
    kayit["govde"] = govde
    kayit["yontemler"] = {ad: None if deger is None else round(float(deger), 4) for ad, deger in ham.items()}
    kayit["secilen_yontem"] = yontem
    kayit["skor"] = None if skor is None else round(float(skor), 4)
    kayit["esik"] = secim.get("esik")
    return kayit


def govde_uyumu(goruntu, profil):
    """Gövde kontrol noktaları. Yuva bölgesi bu hesaba girmez."""
    if not isinstance(profil, dict):
        return {"guvenilir": False, "gerekce": "Kalibrasyon kaydi yok."}
    for alan in ("mil_merkez", "mil_eksen", "rulman_merkez", "rulman_cap"):
        if alan not in profil:
            return {"guvenilir": False, "gerekce": "Sabit geometri kaydi eksik: {0}.".format(alan)}
    esik = profil.get("govde_esik")
    if not _sayi(esik):
        return {"guvenilir": False, "gerekce": "Govde esigi kalibrasyonda donmedi. Yuva UNKNOWN kalir."}
    referans = _oku(profil.get("govde_referans"))
    if referans is None:
        return {"guvenilir": False, "gerekce": "Govde referansi yok."}
    puan = govde_ncc(referans, goruntu, profil.get("govde_noktalari"))
    if puan is None:
        return {"guvenilir": False, "ncc": None, "gerekce": "Govde kontrol noktasi okunamadi."}
    if puan < float(esik):
        return {
            "guvenilir": False,
            "ncc": round(float(puan), 4),
            "esik": float(esik),
            "gerekce": "Govde kontrol noktasi kalibrasyonla uyusmuyor. Kamera kaydi UNKNOWN kalir.",
        }
    return {"guvenilir": True, "ncc": round(float(puan), 4), "esik": float(esik), "gerekce": "Govde kontrol noktasi sabit kamera ile uyumlu."}


def govde_ncc(referans, goruntu, noktalar):
    a = _yamalar(referans, noktalar)
    b = _yamalar(goruntu, noktalar)
    if a is None or b is None:
        return None
    return _ncc_mat(a, b)


def ham_olcum(kirp, bos, dolu):
    if kirp is None or not bos or not dolu:
        return {ad: None for ad in YONTEMLER}
    return {ad: skor(ad, kirp, bos, dolu) for ad in YONTEMLER}


def skor(yontem, kirp, bos, dolu):
    if yontem == "ncc_fark":
        return _ortalama(_ncc, kirp, bos) - _ortalama(_ncc, kirp, dolu)
    if yontem == "ssim_fark":
        return _ortalama(_ssim, kirp, bos) - _ortalama(_ssim, kirp, dolu)
    if yontem == "canny_fark":
        deger = _canny(kirp)
        return -_uzak(deger, [_canny(k) for k in bos]) + _uzak(deger, [_canny(k) for k in dolu])
    if yontem == "halka":
        deger = _halka(kirp)
        return -_uzak(deger, [_halka(k) for k in bos]) + _uzak(deger, [_halka(k) for k in dolu])
    if yontem == "elips":
        deger = _elips(kirp)
        return -_uzak(deger, [_elips(k) for k in bos]) + _uzak(deger, [_elips(k) for k in dolu])
    if yontem == "aydinlatma_ncc":
        return _ortalama(_aydinlik_ncc, kirp, bos) - _ortalama(_aydinlik_ncc, kirp, dolu)
    if yontem == "benzerlik_fark":
        return _ortalama(_ncc, kirp, bos) - _ortalama(_ncc, kirp, dolu)
    return None


def ayrim(skorlar):
    """Kalibrasyon skorları. Örtülü örnek boş tarafa düşerse ayrım yoktur."""
    bos = [float(v) for v in skorlar.get("bos") or [] if _sayi(v)]
    dolu = [float(v) for v in skorlar.get("dolu") or [] if _sayi(v)]
    ortulu = [float(v) for v in skorlar.get("ortulu") or [] if _sayi(v)]
    if len(bos) < 2 or len(dolu) < 2:
        return {"ayrim": False, "gerekce": "Kalibrasyon ornegi yetersiz.", "esik": None, "marj": None}
    alt = min(bos)
    ust = max(dolu)
    if alt <= ust:
        return {"ayrim": False, "gerekce": "Dolu ve bos referans skorlari ortusuyor.", "esik": None, "marj": round(alt - ust, 4)}
    if any(v >= alt for v in ortulu):
        return {"ayrim": False, "gerekce": "Ortulu referans bos tarafta.", "esik": None, "marj": round(alt - ust, 4)}
    return {
        "ayrim": True,
        "gerekce": "Kalibrasyon referanslari ayrildi.",
        "esik": round((alt + ust) / 2.0, 4),
        "marj": round(alt - ust, 4),
        "bos_taban": round(alt, 4),
        "dolu_tavan": round(ust, 4),
    }


def _kanit(skor_degeri, secim):
    if secim.get("ayrim") is not True or not _sayi(secim.get("esik")) or not _sayi(skor_degeri):
        return "bilinmiyor"
    if float(skor_degeri) >= float(secim["esik"]):
        return "bos"
    return "dolu"


def _birlestir(kanit, kutu, baska, roi, kayit_uretici):
    if kanit == "bos" and kutu:
        kayit = kayit_uretici("yetersiz", "YOLO kutusu ile bos ROI kaniti celisiyor. FULL veya MISSING yazilmadi.", roi, "gorunur", "bilinmiyor")
        kayit["celiski"] = "yolo_kutu_roi_bos"
        return kayit
    if kanit == "bos" and baska:
        kayit = kayit_uretici("yetersiz", "Sinif baska bir kutuda gorundu. Yuva farki eksiklik degildir.", roi, "gorunur", "bilinmiyor")
        kayit["celiski"] = "sinif_baska_kutu"
        return kayit
    if kanit == "bos":
        return kayit_uretici("bos", "Sabit ROI bos referansa daha yakin. YOLO kutusu yok.", roi, "gorunur", "bos")
    if kanit == "dolu" and not kutu:
        neden = "roi_dolu_kutu_yuvada_degil" if baska else "roi_dolu_kutu_yok"
        metin = (
            "Pul sinifi baska kutuda. Yuva icinde pozitif doluluk kaniti degil."
            if baska
            else "ROI dolu referansa yakin, YOLO kutusu yok. Kutu yoklugu eksiklik degildir."
        )
        kayit = kayit_uretici("yetersiz", metin, roi, "gorunur", "bilinmiyor")
        kayit["celiski"] = neden
        return kayit
    if kanit == "dolu" and kutu:
        return kayit_uretici("dolu", "YOLO kutusu yuvayi kapliyor ve dolu ROI kaniti uyumlu.", roi, "gorunur", "dolu")
    if kutu:
        return kayit_uretici("dolu", "Geometri ayrimi yok. YOLO kutusu yuvayi kapliyor. Eksiklik yazilmadi.", roi, "gorunur", "dolu")
    return kayit_uretici("yetersiz", "Referanslar arasinda guvenilir ayrim yok. Kutu yoklugu eksiklik degildir.", roi, "gorunur", "bilinmiyor")


def _kutu_yuvada(tespitler, ad, roi):
    """Merkez yuvadaysa veya yuva kutunun icindeyse parca yuvadadir.

    Buyuk kutu merkezi dar yuvanin disina dusebilir. Bu, kutu yoklugu degildir.
    """
    from vision.yuva import _parca_var, _xyxy

    if _parca_var(tespitler, ad, roi):
        return True
    if not isinstance(roi, (list, tuple)) or len(roi) != 4 or int(roi[2]) <= 0 or int(roi[3]) <= 0:
        return False
    for aday in tespitler or []:
        if aday.get("name") != ad or float(aday.get("confidence") or 0) < 0.5:
            continue
        kutu = _xyxy(aday.get("bbox"))
        if kutu is None or _yuva_kapsami(roi, kutu) < 0.5:
            continue
        if _roi_merkez_kutuda(roi, kutu):
            return True
    return False


def _roi_merkez_kutuda(roi, kutu):
    """Yakın parçanın kenar örtüşmesi yuva doluluğu değildir. Yuva merkezi kutunun içinde olmalıdır."""
    sol, ust, gen, yuk = [int(v) for v in roi]
    mx = sol + gen / 2.0
    my = ust + yuk / 2.0
    ksol, kust, ksag, kalt = kutu
    return ksol <= mx <= ksag and kust <= my <= kalt


def _yuva_kapsami(roi, kutu):
    sol, ust, gen, yuk = [int(v) for v in roi]
    sag, alt = sol + gen, ust + yuk
    ksol, kust, ksag, kalt = kutu
    kes_sol, kes_ust = max(sol, ksol), max(ust, kust)
    kes_sag, kes_alt = min(sag, ksag), min(alt, kalt)
    if kes_sag <= kes_sol or kes_alt <= kes_ust:
        return 0.0
    return ((kes_sag - kes_sol) * (kes_alt - kes_ust)) / float(gen * yuk)


def _referanslar(profil, ad, roi):
    kayit = ((profil.get("referanslar") or {}).get(ad) or {})
    return _kirplar(kayit.get("bos"), roi), _kirplar(kayit.get("dolu"), roi)


def _kirplar(yollar, roi):
    cikti = []
    for yol in yollar or []:
        if isinstance(yol, np.ndarray):
            cikti.append(yol)
            continue
        goruntu = _oku(yol)
        parca = _kirp(goruntu, roi)
        if parca is not None:
            cikti.append(parca)
    return cikti


def _yerel_yol(yol):
    """Göreli yolu takım köküne bağlar. Eski mutlak yol bu ağaçta yoksa yerel kopyayı arar."""
    if not isinstance(yol, str) or not yol:
        return None
    aday = Path(yol)
    if aday.is_file():
        return aday
    if not aday.is_absolute():
        yerel = KOK / yol
        if yerel.is_file():
            return yerel
    metin = yol.replace("/", "\\")
    isaret = "dup4-t3-gemstone\\"
    if isaret in metin:
        yerel = KOK / metin.split(isaret, 1)[1]
        if yerel.is_file():
            return yerel
    return None


def _oku(yol):
    if isinstance(yol, np.ndarray):
        return yol
    dosya = _yerel_yol(yol)
    if dosya is None:
        return None
    anahtar = str(dosya.resolve())
    if anahtar not in _GORUNTU:
        _GORUNTU[anahtar] = cv.imread(anahtar)
    return _GORUNTU[anahtar]


def _kirp(goruntu, roi):
    if goruntu is None or not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return None
    sol, ust, gen, yuk = [int(v) for v in roi]
    if gen < 8 or yuk < 8:
        return None
    parca = goruntu[max(0, ust):max(0, ust) + yuk, max(0, sol):max(0, sol) + gen]
    if parca.size == 0:
        return None
    return parca


def _yamalar(goruntu, noktalar):
    if goruntu is None or not isinstance(noktalar, list):
        return None
    parcalar = []
    yukseklik, genislik = goruntu.shape[:2]
    for nokta in noktalar:
        if not isinstance(nokta, (list, tuple)) or len(nokta) != 2:
            continue
        x, y = int(round(float(nokta[0]))), int(round(float(nokta[1])))
        if x < 12 or y < 12 or x >= genislik - 12 or y >= yukseklik - 12:
            continue
        yama = goruntu[y - 12:y + 12, x - 12:x + 12]
        gri = _gri(yama)
        if gri is None or gri.size != 24 * 24:
            continue
        parcalar.append(gri.astype(np.float32).reshape(-1))
    if len(parcalar) < 2:
        return None
    return np.concatenate(parcalar)


def _gri(goruntu):
    if goruntu is None or goruntu.size == 0:
        return None
    if goruntu.ndim == 2:
        return goruntu
    return cv.cvtColor(goruntu, cv.COLOR_BGR2GRAY)


def _boyut(goruntu):
    gri = _gri(goruntu)
    if gri is None:
        return None
    return cv.resize(gri, (64, 64), interpolation=cv.INTER_AREA)


def _ncc(a, b):
    return _ncc_mat(_boyut(a), _boyut(b))


def _ncc_mat(a, b):
    if a is None or b is None:
        return 0.0
    x = a.astype(np.float32).reshape(-1)
    y = b.astype(np.float32).reshape(-1)
    if x.size != y.size or x.size == 0:
        return 0.0
    x = x - float(x.mean())
    y = y - float(y.mean())
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx < 1e-6 or ny < 1e-6:
        return 0.0
    return float(np.dot(x, y) / (nx * ny))


def _ssim(a, b):
    x = _boyut(a)
    y = _boyut(b)
    if x is None or y is None:
        return 0.0
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mx, my = float(x.mean()), float(y.mean())
    vx, vy = float(x.var()), float(y.var())
    kov = float(((x - mx) * (y - my)).mean())
    payda = (mx * mx + my * my + c1) * (vx + vy + c2)
    if payda == 0:
        return 0.0
    return float(((2 * mx * my + c1) * (2 * kov + c2)) / payda)


def _canny(goruntu):
    gri = _boyut(goruntu)
    if gri is None:
        return 0.0
    kenar = cv.Canny(cv.GaussianBlur(gri, (3, 3), 0), 40, 120)
    return float(kenar.mean()) / 255.0


def _halka(goruntu):
    gri = _boyut(goruntu)
    if gri is None:
        return 0.0
    kenar = cv.Canny(cv.GaussianBlur(gri, (3, 3), 0), 40, 120)
    yy, xx = np.ogrid[:64, :64]
    uzaklik = np.sqrt((xx - 31.5) ** 2 + (yy - 31.5) ** 2)
    halka = (uzaklik >= 18) & (uzaklik <= 30)
    ic = uzaklik < 16
    if int(halka.sum()) < 8 or int(ic.sum()) < 4:
        return 0.0
    return float(kenar[halka].mean() - kenar[ic].mean()) / 255.0


def _elips(goruntu):
    gri = _boyut(goruntu)
    if gri is None:
        return 0.0
    kenar = cv.Canny(cv.GaussianBlur(gri, (5, 5), 0), 40, 120)
    konturlar, _ = cv.findContours(kenar, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return 0.0
    kontur = max(konturlar, key=cv.contourArea)
    if len(kontur) < 5 or cv.contourArea(kontur) < 8:
        return 0.0
    _merkez, eksen, _aci = cv.fitEllipse(kontur)
    kisa = float(min(eksen))
    uzun = float(max(eksen))
    if kisa < 1:
        return 0.0
    return uzun / kisa


def _aydinlik(goruntu):
    gri = _boyut(goruntu)
    if gri is None:
        return None
    deger = gri.astype(np.float32)
    return deger - cv.GaussianBlur(deger, (15, 15), 0)


def _aydinlik_ncc(a, b):
    return _ncc_mat(_aydinlik(a), _aydinlik(b))


def _ortalama(fonksiyon, kirp, digerleri):
    degerler = [fonksiyon(kirp, diger) for diger in digerleri]
    if not degerler:
        return 0.0
    return float(np.mean(degerler))


def _uzak(deger, digerleri):
    if not digerleri:
        return 0.0
    return float(np.mean([abs(float(deger) - float(diger)) for diger in digerleri]))


def _sayi(deger):
    return isinstance(deger, (int, float)) and not isinstance(deger, bool)
