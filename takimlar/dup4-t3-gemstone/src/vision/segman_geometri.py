"""Segman yuvası için OpenCV geometri analizi. Geliştirme kopyası.

Kaynak: gelistirme/v24/geometri.py. Deney klasörü silinmedi.
Mil ve rulman merkezi referanstır. Pul gövdesi segman halkasından ayrı tutulur.
YOLO kutusu yokluğu tek başına eksiklik değildir. Kanıt yetersizse UNKNOWN kalır.
Pense deliği derinliği dolu eşiğin altındaysa kırpma deliği dolu yazmaz.
Örtülü yuva boş sayılmaz. Etiket, dosya adı ve senaryo kimliği okunmaz.
Beş gözlem kuralı bu modülde yoktur.
"""

import math

import cv2 as cv
import numpy as np


# Geliştirme oturumunda dondurulan eşikler. Bağımsız ölçümden önce seçildi.
# Fiziksel ölçüm değildir. Halka kenar eşiği ve YOLO 0.5 değiştirilmez.
DELIK_DOLU = 70.0
DELIK_BOS = 58.0
BULANIK_ESIK = 18.0
# Geliştirme karelerinde seçildi. Görünürlük yetersizse boş yazılmaz.
GORUNUR_ORAN = 0.625
YABANCI_ORTU = 0.08
SEKTOR = 8

_HALKA_ACI = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
_HALKA_COS = np.cos(_HALKA_ACI)
_HALKA_SIN = np.sin(_HALKA_ACI)
_POLAR_ACI = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
_POLAR_COS = np.cos(_POLAR_ACI)
_POLAR_SIN = np.sin(_POLAR_ACI)


def analiz(goruntu, tespitler, referans=None, referans_tespit=None):
    """Tek kare segman kanıtı. Karar kodu yazmaz."""
    bos = _sonuc("bilinmiyor", "Goruntu veya referans parca yok.", None)
    if goruntu is None or getattr(goruntu, "size", 0) == 0:
        return bos
    kutular = _kutular(tespitler)
    if "shaft" not in kutular or "bearing" not in kutular:
        return _sonuc("bilinmiyor", "Mil veya rulman merkezi yok. Segman UNKNOWN kalir.", None)
    gri = cv.cvtColor(goruntu, cv.COLOR_BGR2GRAY) if goruntu.ndim == 3 else goruntu
    kalite = _kalite(gri)
    yer = _yuva(goruntu, gri, kutular)
    if yer is None:
        kayit = _sonuc("bilinmiyor", "Segman yuvasi mil ve rulman merkezinden kurulamadi.", None)
        kayit["kalite"] = kalite
        return kayit
    kirp = yer["kirp"]
    if kirp is None or kirp.size < 80:
        kayit = _sonuc("bilinmiyor", "Segman yuvasi kadrajda okunamadi.", yer["roi"])
        kayit["kalite"] = kalite
        return kayit
    oz = _ozellik(kirp, yer)
    oz["kalite"] = kalite
    oz["pul_ayrimi"] = _pul_ayrimi(kutular, yer)
    if referans is not None:
        oz["referans"] = _referans(kirp, referans, referans_tespit)
    else:
        oz["referans"] = {"var": False, "fark": None}
    oz["gorunurluk"] = _gorunurluk(gri, yer, kutular, oz.get("referans"))
    oz["kirp_delik"] = _kirp_delik(kirp)
    # Ham sırt doygunlukta kaybolursa yerel gerilim denenir. Karar eşiği değişmez.
    if oz.get("delik_derinlik") is None:
        oz["yerel_deneme"] = _yerel_delik(kirp)
    ortu = _ortulme(oz)
    if kalite["bulanik"]:
        kayit = _sonuc("bilinmiyor", "Goruntu bulanik. Segman karari yok.", yer["roi"])
        kayit.update(oz)
        return kayit
    if not oz["pul_ayrimi"]["ayrik"]:
        kayit = _sonuc("bilinmiyor", "Pul ve segman geometrisi ayrilamadi. UNKNOWN.", yer["roi"])
        kayit.update(oz)
        return kayit
    durum, gerekce = _karar(oz)
    halka = bool((oz.get("polar") or {}).get("halka"))
    cukur = oz.get("delik_derinlik")
    # Kirpma deliği tek başına dolu değildir. Derinlik dolu eşiğin altındaysa
    # eksik segman gölgesi yanlış dolu yazıyordu.
    if (
        durum != "dolu"
        and int(oz.get("kirp_delik") or 0) >= 3
        and halka
        and cukur is not None
        and float(cukur) >= DELIK_DOLU
    ):
        durum, gerekce = "dolu", "Yuva kirpmasinda kapali pense deligi okundu."
    if durum == "bos" and (ortu or _yuva_kapali(gri, yer, kutular)):
        durum, gerekce = "ortulu", "Segman yuvasi yeterince gorunmuyor. Kanit yetersiz, UNKNOWN."
    if durum == "bos" and _komsu_halka(gri, yer, kutular):
        durum, gerekce = "bilinmiyor", "Komsu bolgede C halka izi var. Bos kanit sayilmadi."
    kayit = _sonuc(durum, gerekce, yer["roi"])
    kayit.update(oz)
    kayit["merkez"] = [round(yer["cx"], 1), round(yer["cy"], 1)]
    kayit["mil_merkez"] = yer["mil_merkez"]
    kayit["rulman_merkez"] = [round(yer["bx"], 1), round(yer["by"], 1)]
    return kayit


def gozleme_uygula(satirlar, goruntu, tespitler, yuva=None):
    """Segman gözlemini geometriyle tamamlar. Dolu ve boş karar yoluna girmez.

    Bağımsız karelerde yanlış dolu ve yanlış boş kaldığı için geometri
    FULL veya MISSING üretmez. Örtülü yuva OCCLUDED kalır. Diğer belirsiz
    kareler UNKNOWN kalır.
    """
    geometri = analiz(goruntu, tespitler)
    birlesik = birlestir(tespitler, geometri)
    kayit = {
        "durum": birlesik.get("durum"),
        "kaynak": birlesik.get("kaynak"),
        "gerekce": geometri.get("gerekce") or birlesik.get("gerekce"),
        "karar_girdisi": False,
        "urun_yolu": "yalniz_ortu",
    }
    if not isinstance(satirlar, list):
        return satirlar, kayit
    yuva_durum = (((yuva or {}).get("yuvalar") or {}).get("circlip") or {}).get("durum")
    ortulu = geometri.get("durum") == "ortulu"
    if yuva_durum in ("yetersiz", "bulanik", "kadraj_disi"):
        return satirlar, kayit
    for satir in satirlar:
        if not isinstance(satir, dict) or satir.get("part_id") not in ("circlip_1", "C1"):
            continue
        if satir.get("bbox"):
            continue
        # Yuva tek basina bos yazmissa ve geometri bos demiyorsa eksiklik yazilmaz.
        if satir.get("yuva") == "bos" and geometri.get("durum") != "bos":
            satir["visibility"] = "UNKNOWN"
            satir["bbox"] = None
            satir["confidence"] = None
            satir.pop("yuva", None)
            satir["yuva_gerekce"] = "Yuva bos dedi, geometrik bos kanit yok. Segman UNKNOWN kalir."
            kayit["yuva_geri_cekildi"] = True
            continue
        if not ortulu:
            continue
        satir["visibility"] = "OCCLUDED"
        satir["bbox"] = None
        satir["confidence"] = None
        satir["yuva"] = "ortulu"
        satir["yuva_gerekce"] = kayit["gerekce"]
    return satirlar, kayit


def birlestir(tespitler, geometri):
    """V21 kutusu ile geometrik kanıt. Çelişki ve yetersiz kanıt UNKNOWN kalır.

    Dönüş yalnız segman içindir. Kutu yokluğu eksiklik yazmaz.
    """
    yolo = _yolo_segman(tespitler)
    durum = (geometri or {}).get("durum")
    if durum == "ortulu":
        durum = "bilinmiyor"
    kalite = (geometri or {}).get("kalite") or {}
    # Parlama altinda, geometri dolu demeden YOLO kutusu tek basina dolu yazmaz.
    if yolo and durum != "dolu" and float(kalite.get("doygun_oran") or 0) >= 0.35:
        yolo = None
    if yolo and durum == "bos":
        return {
            "durum": "bilinmiyor",
            "kaynak": "celiski",
            "gerekce": "YOLO segman kutusu ile bos yuva kaniti celisiyor. UNKNOWN.",
            "bbox": None,
        }
    if yolo:
        return {
            "durum": "dolu",
            "kaynak": "yolo",
            "gerekce": "V21 segman kutusu yuva ile ortusuyor.",
            "bbox": yolo,
        }
    if durum == "dolu" and (geometri or {}).get("roi"):
        return {
            "durum": "dolu",
            "kaynak": "geometri",
            "gerekce": "YOLO kutusu yok. C halka geometrisi dolu yuva gosteriyor.",
            "bbox": _roi_xyxy(geometri.get("roi")),
        }
    if durum == "bos":
        return {
            "durum": "bos",
            "kaynak": "geometri",
            "gerekce": "YOLO kutusu yok. Bos yuva icin geometrik kanit var.",
            "bbox": None,
        }
    return {
        "durum": "bilinmiyor",
        "kaynak": "yetersiz",
        "gerekce": "YOLO kutusu yok ve geometrik kanit yetersiz. UNKNOWN.",
        "bbox": None,
    }


def _karar(oz):
    cukur = oz.get("delik_derinlik")
    polar = oz.get("polar") or {}
    kontur = oz.get("kontur") or {}
    if cukur is None:
        return "bilinmiyor", "Polar sirt olculemedi. UNKNOWN."
    ic_dis = bool(kontur.get("ic_dis"))
    aciklik = polar.get("aciklik")
    halka = bool(polar.get("halka"))
    referans = oz.get("referans") or {}
    dolu_kanit = cukur >= DELIK_DOLU and ic_dis and halka and aciklik is not None and 0.08 <= aciklik <= 0.55
    if dolu_kanit:
        return "dolu", "C acikligi, ic-dis kontur ve pense deligi birlikte okundu."
    oluk_gorunur = bool(oz.get("oluk")) or float(oz.get("kenar_yogunluk") or 0) >= 0.04
    gor = oz.get("gorunurluk") or {}
    gorunur = float(gor.get("oran") or 0) >= GORUNUR_ORAN and float(gor.get("yabanci") or 0) <= YABANCI_ORTU
    # Derinlik 0, olculmus oluk cukuru degildir. Kapali veya kacirilmis yuva bos sayilmaz.
    bos_kanit = (
        0.0 < cukur <= DELIK_BOS
        and not dolu_kanit
        and oluk_gorunur
        and int(oz.get("delik_adet") or 0) <= 3
        and int(oz.get("kirp_delik") or 0) == 0
        and gorunur
    )
    if cukur <= DELIK_BOS and not gorunur:
        return "bilinmiyor", "Halka sektorleri yeterince gorunmuyor. UNKNOWN."
    if cukur <= 0.0:
        return "bilinmiyor", "Oluk cukuru olculemedi. Bos kanit yok, UNKNOWN."
    if cukur <= DELIK_BOS and int(oz.get("kirp_delik") or 0) > 0:
        return "bilinmiyor", "Kirpmada delik izi var. Bos kanit sayilmadi."
    if bos_kanit and referans.get("var"):
        if referans.get("referans_cukur") is None or referans["referans_cukur"] < DELIK_DOLU:
            return "bilinmiyor", "Referans kare dolu segman kaniti tasimiyor. UNKNOWN."
        if referans.get("fark") is None or referans["fark"] < 0.15:
            return "bilinmiyor", "Referans farki bos yuva icin yetersiz. UNKNOWN."
    if bos_kanit:
        return "bos", "Oluk gorunur, C halka deligi yok. Geometrik bos kanit."
    return "bilinmiyor", "Geometrik kanit yetersiz. Segman UNKNOWN kalir."


def _ozellik(kirp, yer):
    ham = cv.GaussianBlur(kirp, (3, 3), 0)
    kla = cv.createCLAHE(2.0, (4, 4)).apply(kirp)
    yumusak = cv.GaussianBlur(kla, (3, 3), 0)
    polar = _polar(yumusak)
    kontur = _kontur(yumusak)
    # Delik derinligi CLAHE ile olceklenmez. Gelistirme olcumu ham kirpma uzerindedir.
    delik = _delik(ham.astype(np.float32))
    kenar = cv.Canny(yumusak, 35, 110)
    return {
        "delik_derinlik": delik["derinlik"],
        "delik_adet": delik["adet"],
        "polar": polar,
        "kontur": kontur,
        "kenar_yogunluk": round(float(kenar.mean()) / 255.0, 4),
        "dairesel_profil": polar.get("profil"),
        "oluk": bool(kontur.get("oluk")),
        "kirp_boyut": [int(kirp.shape[1]), int(kirp.shape[0])],
        "yon_derece": yer.get("aci"),
    }


def _delik(g):
    h, w = g.shape
    x0 = int(w * 0.38)
    iz = []
    for y in range(h):
        satir = g[y, x0:]
        en = None
        for x in range(2, len(satir) - 2):
            if satir[x] >= satir[x - 1] and satir[x] >= satir[x + 1] and satir[x] >= satir[x - 2] + 8 and satir[x] >= satir[x + 2] + 8:
                if en is None or satir[x] > en[0]:
                    en = (float(satir[x]), x)
        if en:
            iz.append(en[0])
    if len(iz) < 8:
        return {"derinlik": None, "adet": 0}
    deger = np.array(iz, dtype=np.float32)
    adet = 0
    derinlik = 0.0
    for i in range(2, len(deger) - 2):
        cukur = 0.5 * (deger[i - 2] + deger[i + 2]) - deger[i]
        if cukur > 18:
            adet += 1
            derinlik = max(derinlik, float(cukur))
    if adet == 0:
        return {"derinlik": 0.0, "adet": 0}
    return {"derinlik": round(derinlik, 2), "adet": adet}


def _polar(g):
    h, w = g.shape
    cx, cy = w * 0.58, h * 0.50
    rmax = int(min(h, w) * 0.46)
    yaricap = np.arange(max(rmax, 8), dtype=np.float32)
    xs = np.rint(cx + yaricap[None, :] * _POLAR_COS[:, None] * 0.72).astype(np.int32)
    ys = np.rint(cy + yaricap[None, :] * _POLAR_SIN[:, None]).astype(np.int32)
    gecer = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    tablo = np.zeros(xs.shape, dtype=np.float32)
    tablo[gecer] = g[ys[gecer], xs[gecer]]
    profil = [round(float(v), 1) for v in tablo.mean(0)[::2]]
    # Halka bandi: dis yaricap cevresi
    if tablo.shape[1] < 10:
        return {"halka": False, "aciklik": None, "profil": profil, "kenar": None}
    bant = tablo[:, int(tablo.shape[1] * 0.45): int(tablo.shape[1] * 0.85)]
    acisal = bant.max(1)
    esik = float(np.median(acisal))
    dolu = acisal >= esik
    oran = float(dolu.mean())
    bos = ~dolu
    en = cur = 0
    for deger in list(bos) + list(bos):
        cur = cur + 1 if deger else 0
        en = max(en, cur)
    en = min(en, len(bos))
    aciklik = round(en / float(len(bos)), 3)
    # Ic ve dis kenar: radyal turev tepeleri
    turev = np.abs(np.diff(tablo.mean(0)))
    tepeler = int(np.sum(turev > max(4.0, float(np.median(turev)) + 2.0)))
    return {
        "halka": 0.35 <= oran <= 0.92 and tepeler >= 2,
        "aciklik": aciklik,
        "doluluk": round(oran, 3),
        "profil": profil,
        "kenar_tepe": tepeler,
        "donusum": "kutupsal",
    }


def _kontur(g):
    kenar = cv.Canny(g, 35, 110)
    konturlar, _ = cv.findContours(kenar, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    h, w = g.shape
    uzun = []
    for kontur in konturlar:
        if len(kontur) < 12:
            continue
        x, y, ww, hh = cv.boundingRect(kontur)
        if hh < 0.28 * h:
            continue
        uzun.append((hh, ww, x))
    uzun.sort(reverse=True)
    ic_dis = False
    if len(uzun) >= 2:
        # Iki ayri yay, yatayda yakin ama ayni cizgi degil.
        ic_dis = abs(uzun[0][2] - uzun[1][2]) >= 2 and uzun[1][0] >= 0.28 * h
    oluk = bool(uzun) and not ic_dis
    return {
        "ic_dis": ic_dis,
        "oluk": oluk or (len(uzun) >= 1 and not ic_dis),
        "yay": len(uzun),
        "ornek": [{"yuk": int(a), "en": int(b), "x": int(c)} for a, b, c in uzun[:3]],
    }


def _referans(kirp, referans, tespitler):
    if referans is None or getattr(referans, "size", 0) == 0:
        return {"var": False, "fark": None}
    if not tespitler:
        return {"var": True, "fark": None, "referans_cukur": None}
    gri = cv.cvtColor(referans, cv.COLOR_BGR2GRAY) if referans.ndim == 3 else referans
    kutular = _kutular(tespitler)
    yer = _yuva(referans, gri, kutular) if "shaft" in kutular and "bearing" in kutular else None
    if yer is None or yer["kirp"] is None:
        return {"var": True, "fark": None, "referans_cukur": None}
    a = cv.resize(kirp, (48, 64)).astype(np.float32)
    b = cv.resize(yer["kirp"], (48, 64)).astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-3)
    b = (b - b.mean()) / (b.std() + 1e-3)
    fark = float(np.mean(np.abs(a[:, 18:] - b[:, 18:])))
    ref_oz = _delik(cv.GaussianBlur(yer["kirp"], (3, 3), 0).astype(np.float32))
    return {
        "var": True,
        "fark": round(fark, 3),
        "referans_cukur": ref_oz["derinlik"],
    }


def _kalite(gri):
    lap = float(cv.Laplacian(gri, cv.CV_64F).var())
    doygun = float(np.mean(gri >= 250))
    return {
        "laplasyen": round(lap, 2),
        "bulanik": lap < BULANIK_ESIK,
        "doygun_oran": round(doygun, 4),
    }


def _kirp_delik(kirp):
    """Kirpma icinde kapali kucuk cukur. Uzun golge sayilmaz."""
    h, w = kirp.shape
    x0 = int(w * 0.35)
    adet = 0
    for y in range(3, h - 3):
        for x in range(x0, w - 3):
            merkez = int(kirp[y, x])
            if merkez > 90:
                continue
            if min(int(kirp[y, x - 2]), int(kirp[y, x + 2]), int(kirp[y - 2, x]), int(kirp[y + 2, x])) < merkez + 30:
                continue
            sag = 0
            while x + sag + 1 < w and int(kirp[y, x + sag + 1]) <= merkez + 16 and sag < 10:
                sag += 1
            alt = 0
            while y + alt + 1 < h and int(kirp[y + alt + 1, x]) <= merkez + 16 and alt < 10:
                alt += 1
            if sag <= 6 and alt <= 6:
                adet += 1
    return adet


def _komsu_halka(gri, yer, kutular):
    """Bos demeden once yuva komsulugunda kapali pense deligi arar.

    Uzun golge seridi delik sayilmaz. Bulunursa bos kanit geri cekilir.
    """
    rul = kutular.get("bearing")
    if rul is None:
        return False
    br = 0.25 * ((rul[2] - rul[0]) + (rul[3] - rul[1]))
    cx, cy = yer["cx"], yer["cy"]
    h, w = gri.shape
    yaricap = int(0.95 * br)
    x0 = max(2, int(cx - yaricap))
    y0 = max(2, int(cy - yaricap))
    x1 = min(w - 2, int(cx + yaricap))
    y1 = min(h - 2, int(cy + yaricap))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    pul = kutular.get("washer")
    adim = max(3, int(0.06 * br))
    for y in range(y0, y1, adim):
        for x in range(x0, x1, adim):
            if pul is not None and pul[0] <= x <= pul[2] and pul[1] <= y <= pul[3]:
                continue
            merkez = int(gri[y, x])
            if merkez > 120:
                continue
            sol = int(gri[y, x - 2])
            sag = int(gri[y, x + 2])
            ust = int(gri[y - 2, x])
            alt = int(gri[y + 2, x])
            if min(sol, sag, ust, alt) < merkez + 28:
                continue
            # Kapali cukur: iki eksende de kisa. Uzun oluk elenir.
            genislik = 0
            while x + genislik + 1 < w and int(gri[y, x + genislik + 1]) <= merkez + 18 and genislik < 14:
                genislik += 1
            yukseklik = 0
            while y + yukseklik + 1 < h and int(gri[y + yukseklik + 1, x]) <= merkez + 18 and yukseklik < 14:
                yukseklik += 1
            if 1 <= genislik <= 8 and 1 <= yukseklik <= 8:
                return True
    return False


def _ortulme(oz):
    """Kapak kutusuna bakmaz. Sektor, yabanci duz bolge ve kenar surekliligi."""
    gor = oz.get("gorunurluk") or {}
    if float(gor.get("yabanci") or 0) > YABANCI_ORTU:
        return True
    if float(gor.get("oran") or 0) < GORUNUR_ORAN:
        return True
    if float(gor.get("sureklilik") or 0) < 0.35:
        return True
    return False


def _yuva_kapali(gri, yer, kutular):
    """Segman yuvasina tasan duz yabanci disk. Pul kutusu bu kontrolu silmez.

    Ortulu karede bos kanit UNKNOWN kalir. Esik ogrenilmez.
    """
    if gri is None or not isinstance(yer, dict):
        return False
    cx, cy = yer.get("cx"), yer.get("cy")
    rul = (kutular or {}).get("bearing")
    if cx is None or cy is None or rul is None:
        return False
    br = 0.25 * ((rul[2] - rul[0]) + (rul[3] - rul[1]))
    if br < 12:
        return False
    mu = cv.blur(gri.astype(np.float32), (7, 7))
    var = cv.blur(gri.astype(np.float32) ** 2, (7, 7)) - mu * mu
    std = np.sqrt(np.clip(var, 0, None))
    mask = ((std < 12.0) & (gri > 70) & (gri < 170)).astype(np.uint8) * 255
    mask[rul[1]:rul[3], rul[0]:rul[2]] = 0
    adet, _etiket, istat, merkezler = cv.connectedComponentsWithStats(mask, 8)
    yuva_r = 0.48 * br
    for i in range(1, adet):
        alan = int(istat[i, cv.CC_STAT_AREA])
        if alan < 800:
            continue
        bx, by = float(merkezler[i][0]), float(merkezler[i][1])
        uzak = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
        if uzak > br:
            continue
        x, y, w, h = [int(istat[i, k]) for k in range(4)]
        # Disk yuvaya degmiyorsa ortu sayilmaz.
        en_yakin_x = min(max(cx, x), x + w)
        en_yakin_y = min(max(cy, y), y + h)
        if ((en_yakin_x - cx) ** 2 + (en_yakin_y - cy) ** 2) ** 0.5 <= yuva_r:
            return True
    return False


def _yerel_delik(kirp):
    """Aydinlatma denemesi. Dolu karari uretmez; yalniz olcum kaydidir."""
    f = kirp.astype(np.float32)
    lo, hi = np.percentile(f, [5, 95])
    gerilmis = np.clip((f - lo) * 255.0 / max(float(hi - lo), 1.0), 0, 255).astype(np.uint8)
    satir = f - f.mean(axis=1, keepdims=True)
    olcek = np.clip(128.0 + 32.0 * satir / (f.std(axis=1, keepdims=True) + 1e-3), 0, 255).astype(np.uint8)
    return {
        "yuzde": _delik(cv.GaussianBlur(gerilmis, (3, 3), 0).astype(np.float32))["derinlik"],
        "satir": _delik(cv.GaussianBlur(olcek, (3, 3), 0).astype(np.float32))["derinlik"],
    }


def _gorunurluk(gri, yer, kutular, referans):
    kirp = yer["kirp"]
    h, w = kirp.shape
    cx, cy = w * 0.58, h * 0.50
    r0 = max(2, int(min(h, w) * 0.20))
    r1 = max(r0 + 2, int(min(h, w) * 0.42))
    kenar = cv.Canny(kirp, 35, 110)
    oranlar = []
    kenarlar = []
    ortalar = []
    for k in range(SEKTOR):
        aci = (k + 0.5) * 2.0 * math.pi / SEKTOR
        deger = []
        ken = []
        for r in range(r0, r1 + 1):
            x = int(round(cx + r * math.cos(aci) * 0.72))
            y = int(round(cy + r * math.sin(aci)))
            if 0 <= x < w and 0 <= y < h:
                deger.append(float(kirp[y, x]))
                ken.append(1.0 if kenar[y, x] else 0.0)
        if len(deger) < 3:
            oranlar.append(0.0)
            kenarlar.append(0.0)
            ortalar.append(0.0)
            continue
        dizi = np.array(deger, dtype=np.float32)
        ortalar.append(float(dizi.mean()))
        kenarlar.append(float(np.mean(ken)))
        oranlar.append(1.0 if float(dizi.std()) >= 7.0 and float(np.mean(ken)) >= 0.02 else 0.0)
    ortalar = np.array(ortalar, dtype=np.float32)
    sicrama = float(np.max(np.abs(np.diff(np.r_[ortalar, ortalar[0]])))) if len(ortalar) else 0.0
    medyan = float(np.median(ortalar)) if len(ortalar) else 0.0
    # Ani parlaklik ve dusuk doku birlikteyse sektor gorunmez sayilir.
    duzeltilmis = []
    for i, oran in enumerate(oranlar):
        if abs(float(ortalar[i]) - medyan) > 48 and kenarlar[i] < 0.04:
            duzeltilmis.append(0.0)
        else:
            duzeltilmis.append(oran)
    yabanci = _yabanci(gri, yer, kutular)
    ref_fark = None
    if referans and referans.get("fark") is not None:
        ref_fark = referans.get("fark")
    return {
        "oran": round(float(np.mean(duzeltilmis)), 3),
        "sureklilik": round(float(np.mean(np.array(kenarlar) >= 0.02)), 3),
        "sicrama": round(sicrama, 2),
        "yabanci": yabanci,
        "referans_fark": ref_fark,
        "sektor": SEKTOR,
    }


def _yabanci(gri, yer, kutular):
    """Beklenen rulman ve pul disinda, yuva bandini orten duz bolge."""
    rul = kutular.get("bearing")
    if rul is None or yer.get("roi") is None:
        return 0.0
    br = 0.25 * ((rul[2] - rul[0]) + (rul[3] - rul[1]))
    cx, cy = yer["cx"], yer["cy"]
    h, w = gri.shape
    x0 = max(0, int(cx - 1.4 * br))
    y0 = max(0, int(cy - 1.4 * br))
    x1 = min(w, int(cx + 1.4 * br))
    y1 = min(h, int(cy + 1.4 * br))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return 0.0
    par = gri[y0:y1, x0:x1].astype(np.float32)
    mu = cv.blur(par, (9, 9))
    var = cv.blur(par * par, (9, 9)) - mu * mu
    std = np.sqrt(np.clip(var, 0, None))
    duz = (std < 8.0) & (mu > 70.0) & (mu < 190.0)
    for ad in ("bearing", "washer"):
        kutu = kutular.get(ad)
        if not kutu:
            continue
        xa = max(0, kutu[0] - x0)
        ya = max(0, kutu[1] - y0)
        xb = min(par.shape[1], kutu[2] - x0)
        yb = min(par.shape[0], kutu[3] - y0)
        if xb > xa and yb > ya:
            duz[ya:yb, xa:xb] = False
    yy, xx = np.ogrid[0:par.shape[0], 0:par.shape[1]]
    rr = (xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2
    band = (rr >= (0.12 * br) ** 2) & (rr <= (0.62 * br) ** 2)
    if not np.any(band):
        return 0.0
    return round(float(duz[band].mean()), 3)


def _pul_ayrimi(kutular, yer):
    pul = kutular.get("washer")
    roi = yer["roi"]
    if roi is None:
        return {"ayrik": False, "pul": pul is not None}
    if pul is None:
        return {"ayrik": True, "pul": False, "not": "Pul kutusu yok. Segman bandi mil uzerinde arandi."}
    # Pul merkezi segman merkezinin mil yonunde gerisinde kalmali.
    px = (pul[0] + pul[2]) / 2.0
    py = (pul[1] + pul[3]) / 2.0
    ileri = (yer["cx"] - px) * yer["dx"] + (yer["cy"] - py) * yer["dy"]
    return {
        "ayrik": ileri > -8.0,
        "pul": True,
        "ileri_px": round(float(ileri), 2),
        "not": "Pul daha kalin disk, segman daha ince C halka.",
    }


def _yuva(goruntu, gri, kutular):
    mil = kutular["shaft"]
    rul = kutular["bearing"]
    bx = (rul[0] + rul[2]) / 2.0
    by = (rul[1] + rul[3]) / 2.0
    br = 0.25 * ((rul[2] - rul[0]) + (rul[3] - rul[1]))
    if br < 12:
        return None
    eksen = _eksen(gri, mil)
    if eksen is None:
        return None
    kenar = cv.Canny(cv.GaussianBlur(gri, (3, 3), 0), 30, 100)
    dx, dy = _yon(kutular, kenar, bx, by, br, eksen, 0, 0)
    en = None
    for t in range(int(br * 0.60), int(br * 1.15)):
        cx = bx + t * dx
        cy = by + t * dy
        skor = _halka_kenar(kenar, cx, cy, int(br * 0.16), int(br * 0.38))
        if en is None or skor > en[0]:
            en = (skor, cx, cy)
    if en is None:
        return None
    _, cx, cy = en
    aci = math.degrees(math.atan2(dy, dx))
    mat = cv.getRotationMatrix2D((cx, cy), aci, 1.0)
    don = cv.warpAffine(gri, mat, (gri.shape[1], gri.shape[0]))
    y0 = int(cy - 0.42 * br)
    y1 = int(cy + 0.42 * br)
    x0 = int(cx - 0.34 * br)
    x1 = int(cx + 0.34 * br)
    if x0 < 0 or y0 < 0 or x1 > gri.shape[1] or y1 > gri.shape[0] or x1 - x0 < 12 or y1 - y0 < 12:
        kirp = None
    else:
        kirp = don[y0:y1, x0:x1]
    roi = [max(0, int(cx - 0.34 * br)), max(0, int(cy - 0.42 * br)), int(0.68 * br), int(0.84 * br)]
    mx = (mil[0] + mil[2]) / 2.0
    my = (mil[1] + mil[3]) / 2.0
    return {
        "cx": cx,
        "cy": cy,
        "bx": bx,
        "by": by,
        "dx": dx,
        "dy": dy,
        "aci": round(aci, 2),
        "kirp": kirp,
        "roi": roi,
        "mil_merkez": [round(mx, 1), round(my, 1)],
    }


def _eksen(gri, mil):
    l, t, r, b = mil
    parca = gri[t:b, l:r]
    if parca.size < 40:
        return None
    kenar = cv.Canny(cv.GaussianBlur(parca, (5, 5), 0), 40, 120)
    pts = cv.findNonZero(kenar)
    if pts is None or len(pts) < 20:
        return None
    _, vec, _ = cv.PCACompute2(pts.reshape(-1, 2).astype("float32"), mean=None)
    return float(vec[0, 0]), float(vec[0, 1])


def _serbest(kenar, bx, by, br, eksen):
    vx, vy = eksen
    sec = (vx, vy)
    en = None
    for isaret in (1.0, -1.0):
        dx, dy = isaret * vx, isaret * vy
        t = int(br * 1.6)
        x = bx + t * dx
        y = by + t * dy
        nx, ny = -dy, dx
        kes = [_ornek(kenar, x + u * nx, y + u * ny) for u in range(-int(br), int(br) + 1)]
        idx = [i for i, v in enumerate(kes) if v > 0]
        gen = (idx[-1] - idx[0]) if len(idx) >= 2 else 999
        if en is None or gen < en:
            en = gen
            sec = (dx, dy)
    return sec


def _yon(kutular, kenar, bx, by, br, eksen, ox, oy):
    vx, vy = eksen
    n = math.hypot(vx, vy) or 1.0
    vx, vy = vx / n, vy / n
    pul = kutular.get("washer")
    if pul is not None:
        px = (pul[0] + pul[2]) / 2.0
        py = (pul[1] + pul[3]) / 2.0
        if (px - bx) * vx + (py - by) * vy < 0:
            vx, vy = -vx, -vy
        return vx, vy
    return _serbest(kenar, bx - ox, by - oy, br, (vx, vy))


def _kirp(gri, cx, cy, br, aci):
    h, w = gri.shape
    yarim = int(0.62 * br) + 3
    x0 = int(cx - yarim)
    y0 = int(cy - yarim)
    x1 = int(cx + yarim)
    y1 = int(cy + yarim)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h or x1 - x0 < 16:
        return None
    parca = gri[y0:y1, x0:x1]
    mat = cv.getRotationMatrix2D((cx - x0, cy - y0), aci, 1.0)
    don = cv.warpAffine(parca, mat, (parca.shape[1], parca.shape[0]), flags=cv.INTER_LINEAR)
    yy0 = int((cy - y0) - 0.42 * br)
    yy1 = int((cy - y0) + 0.42 * br)
    xx0 = int((cx - x0) - 0.34 * br)
    xx1 = int((cx - x0) + 0.34 * br)
    if xx0 < 0 or yy0 < 0 or xx1 > don.shape[1] or yy1 > don.shape[0] or xx1 - xx0 < 12 or yy1 - yy0 < 12:
        return None
    return don[yy0:yy1, xx0:xx1]


def _halka_kenar(kenar, cx, cy, r0, r1):
    h, w = kenar.shape
    yaricap = np.arange(max(1, r0), max(r0 + 1, r1) + 1, dtype=np.float32)
    xs = np.rint(cx + yaricap[None, :] * _HALKA_COS[:, None]).astype(np.int32)
    ys = np.rint(cy + yaricap[None, :] * _HALKA_SIN[:, None]).astype(np.int32)
    gecer = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    deger = np.zeros(xs.shape, dtype=np.uint8)
    deger[gecer] = kenar[ys[gecer], xs[gecer]]
    return float(deger.max(axis=1).mean())


def _kutular(tespitler):
    bulunan = {}
    for aday in tespitler or []:
        if not isinstance(aday, dict):
            continue
        ad = aday.get("name")
        kutu = aday.get("bbox")
        guven = aday.get("confidence")
        if ad not in ("shaft", "bearing", "washer", "circlip", "cover"):
            continue
        if not isinstance(kutu, (list, tuple)) or len(kutu) != 4:
            continue
        if type(guven) not in (int, float) or isinstance(guven, bool) or guven < 0.5:
            continue
        if ad not in bulunan or guven > bulunan[ad][4]:
            bulunan[ad] = [int(kutu[0]), int(kutu[1]), int(kutu[2]), int(kutu[3]), float(guven)]
    return {ad: deger[:4] for ad, deger in bulunan.items()}


def _yolo_segman(tespitler):
    for aday in tespitler or []:
        if aday.get("name") != "circlip":
            continue
        guven = aday.get("confidence")
        kutu = aday.get("bbox")
        if type(guven) not in (int, float) or isinstance(guven, bool) or guven < 0.5:
            continue
        if isinstance(kutu, (list, tuple)) and len(kutu) == 4:
            return [int(kutu[0]), int(kutu[1]), int(kutu[2]), int(kutu[3])]
    return None


def _ortusur(kutu, roi):
    x, y, w, h = roi
    return not (kutu[2] < x or kutu[0] > x + w or kutu[3] < y or kutu[1] > y + h)


def _roi_xyxy(roi):
    if not roi or len(roi) != 4:
        return None
    x, y, w, h = roi
    return [int(x), int(y), int(x + w), int(y + h)]


def _ornek(g, x, y):
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < g.shape[1] and 0 <= yi < g.shape[0]:
        return int(g[yi, xi])
    return 0


def _sonuc(durum, gerekce, roi):
    return {"durum": durum, "gerekce": gerekce, "roi": roi, "sentetik_esik": True}
