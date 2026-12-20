"""Pul ve segman yuvası. YOLO kutusu yokluğu eksiklik değildir.

Boş yuva yalnız doğrulanmış profil ve görünen halka kanıtıyla,
ya da bu görüntüden bağımsız bir referans kareyle yazılır.
referans_fark_bos varsayılanı 15'tir. Bu değer fiziksel ölçüm değildir.
Hata kodu bu modülde üretilmez.
"""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from vision.hizalama import aktar, aydinlat, hizala, referansi_burk


KOK = Path(__file__).resolve().parents[2]
VARSAYILAN = KOK / "configs" / "yuva_kalibrasyon.json"
PARCALAR = ("washer", "circlip")


def _profil_goruntu(yol):
    """Profildeki referans görüntüyü takım kökünden okur. Karar üretmez."""
    if not isinstance(yol, str) or not yol:
        return None
    aday = Path(yol)
    if not aday.is_file() and not aday.is_absolute():
        aday = KOK / yol
    if not aday.is_file():
        metin = yol.replace("/", "\\")
        isaret = "dup4-t3-gemstone\\"
        if isaret in metin:
            aday = KOK / metin.split(isaret, 1)[1]
    if not aday.is_file():
        return None
    try:
        return cv.imread(str(aday))
    except cv.error:
        return None


def profil_yukle(yol=None):
    kaynak = _profil_yolu(yol)
    if kaynak is None or not kaynak.is_file():
        return _bos_profil()
    try:
        kayit = json.loads(kaynak.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _bos_profil()
    if not isinstance(kayit, dict):
        return _bos_profil()
    return kayit


def _profil_yolu(yol):
    if yol is None or yol == "":
        return VARSAYILAN
    aday = Path(yol)
    if aday.is_file():
        return aday
    ad = str(yol).strip()
    if not ad or "/" in ad or "\\" in ad or ".." in ad:
        return None
    for kaynak in (KOK / "configs" / ad, KOK / "configs" / ("yuva_" + ad + ".json"), KOK / "configs" / (ad + ".json")):
        if kaynak.is_file():
            return kaynak
    return None


def degerlendir(goruntu, tespitler, profil):
    """Her yuva için görünürlük ve doluluk. Karar kodu yazmaz."""
    profil = profil if isinstance(profil, dict) else _bos_profil()
    tespitler = list(tespitler or [])
    rapor = {
        "profil": profil.get("profil") or "yok",
        "dogrulanmis": profil.get("dogrulanmis") is True,
        "fiziksel_olcum": profil.get("fiziksel_olcum") is True,
        "sentetik": profil.get("sentetik") is True,
        "referans": None,
        "yuvalar": {},
    }
    if goruntu is None or getattr(goruntu, "size", 0) == 0:
        for ad in PARCALAR:
            rapor["yuvalar"][ad] = _kayit("yetersiz", "Goruntu yok.", None)
        return rapor
    yukseklik, genislik = goruntu.shape[:2]
    bulanik = _bulaniklik(goruntu) < float(profil.get("bulaniklik_esigi", 12.0))
    varsayilan_referans = profil.get("referans") or "bearing"
    rapor["referans"] = None
    for ad in _parca_adlari(profil):
        ayar = _komsu_diski((profil.get("yuvalar") or {}).get(ad) or {}, profil, ad)
        referans_adi = ayar.get("referans") or varsayilan_referans
        referans = _kutu(tespitler, referans_adi)
        if rapor["referans"] is None and referans is not None:
            rapor["referans"] = {"sinif": referans_adi, "kutu": referans}
        rapor["yuvalar"][ad] = _yuva(
            goruntu,
            tespitler,
            profil,
            ayar,
            ad,
            referans,
            bulanik,
            genislik,
            yukseklik,
        )
    return rapor


def uygula(satirlar, rapor):
    """Doğrulanmış boş yuva VISIBLE ve kutusu boş kalır. Diğer durumlar UNKNOWN veya OCCLUDED."""
    if not isinstance(satirlar, list) or not isinstance(rapor, dict):
        return satirlar
    es = {
        "W1": "washer",
        "washer_1": "washer",
        "C1": "circlip",
        "circlip_1": "circlip",
        "K1": "cover",
        "cover_1": "cover",
    }
    for satir in satirlar:
        if not isinstance(satir, dict):
            continue
        ad = es.get(satir.get("part_id"))
        bilgi = (rapor.get("yuvalar") or {}).get(ad)
        if not bilgi:
            continue
        durum = bilgi.get("durum")
        if durum == "dolu":
            continue
        if durum == "bos":
            satir["visibility"] = "VISIBLE"
            satir["bbox"] = None
            satir["confidence"] = None
            satir["yuva"] = "bos"
        elif durum == "ortulu" and not satir.get("bbox"):
            satir["visibility"] = "OCCLUDED"
            satir["bbox"] = None
            satir["confidence"] = None
            satir["yuva"] = "ortulu"
        elif durum in ("yetersiz", "bulanik", "kadraj_disi"):
            # Yuva okunamıyorsa kutu tek başına FULL kanıtı değildir.
            satir["visibility"] = "UNKNOWN"
            satir["bbox"] = None
            satir["confidence"] = None
            satir.pop("yuva", None)
        else:
            satir.pop("yuva", None)
        satir["yuva_gerekce"] = bilgi.get("gerekce")
    return satirlar


def _yuva(goruntu, tespitler, profil, ayar, ad, referans, bulanik, genislik, yukseklik):
    roi = _roi(ayar, referans, genislik, yukseklik)
    if bulanik:
        return _kayit("bulanik", "Goruntu bulanik. Yuva karari yok.", roi, "bulanik", "bilinmiyor")
    if roi is None and referans is None and not _manuel(ayar):
        return _kayit("referans_yok", "Referans parca bulunamadi.", None, "referans_yok", "bilinmiyor")
    if roi is None:
        return _kayit("yetersiz", "Kalibre edilmis yuva geometrisi yok.", None, "yetersiz", "bilinmiyor")
    if not _icerde(roi, genislik, yukseklik):
        return _kayit("kadraj_disi", "Yuva kadraj disinda.", roi, "kadraj_disi", "bilinmiyor")
    if profil.get("mod") == "fixed_calibrated_roi":
        from vision.sabit_roi import sabit_karar

        return sabit_karar(goruntu, tespitler, profil, ayar, ad, roi)
    if _gercek_ortulme(goruntu, tespitler, ad, roi, ayar):
        return _kayit(
            "ortulu",
            "Kontrol halkasi okunmuyor. Baska bir parca bu halkayi kapatiyor.",
            roi,
            "ortulu",
            "bilinmiyor",
        )
    if _parca_var(tespitler, ad, roi):
        return _kayit("dolu", "Yuva gorunur ve parca kutusu var.", roi, "gorunur", "dolu")
    if _sinif_var(tespitler, ad):
        return _kayit("yetersiz", "Sinif baska bir kutuda gorundu. Yuva farki eksiklik degildir.", roi, "gorunur", "bilinmiyor")
    if profil.get("dogrulanmis") is not True:
        return _kayit("yetersiz", "Yuva kalibrasyonu dogrulanmadi. Kutu yoklugu eksiklik degildir.", roi, "gorunur", "bilinmiyor")
    kayit_hiza = None
    referans_uygulanir = True
    if profil.get("hizalama") is True:
        ayar, profil, bilgi = _hizali(goruntu, ayar, profil)
        kayit_hiza = bilgi
        if not bilgi.get("guvenilir"):
            referans_uygulanir = False
        else:
            roi = _roi(ayar, referans, genislik, yukseklik)
            if roi is None or not _icerde(roi, genislik, yukseklik):
                kayit = _kayit("yetersiz", "Hizalanan yuva kadrajda degil.", roi, "yetersiz", "bilinmiyor")
                kayit["hizalama"] = bilgi
                return kayit
            if _gercek_ortulme(goruntu, tespitler, ad, roi, ayar):
                kayit = _kayit(
                    "ortulu",
                    "Kontrol halkasi okunmuyor. Baska bir parca bu halkayi kapatiyor.",
                    roi,
                    "ortulu",
                    "bilinmiyor",
                )
                kayit["hizalama"] = bilgi
                return kayit
    kontrol_kadraj_disi = False
    if referans_uygulanir:
        kontrol_kadraj_disi = _kontrol_kadraj_disi(goruntu, profil)
        if kontrol_kadraj_disi:
            # Kalibre nokta durur. Kadraj disi disk govde uyusmazligi degildir ve sinira cekilmez.
            profil = dict(profil)
            profil["_kazanc"] = 1.0
            profil["_kontrol_kadraj_disi"] = True
            kontrol = None
        else:
            kazanc = _kontrol_kazanc(goruntu, profil) if profil.get("kontrol_kazanc") is True else 1.0
            if kazanc is None:
                referans_uygulanir = False
            else:
                profil = dict(profil)
                profil["_kazanc"] = kazanc
            kontrol = _kontrol_farki(goruntu, profil) if referans_uygulanir else None
            if not referans_uygulanir or kontrol is None or kontrol >= float(profil.get("referans_fark_bos", 15.0)):
                if _halka_var(goruntu, roi, ayar, profil):
                    kayit = _kayit("bos", "Yuva gorunur ve halka bos. Dogrulanmis geometrik kontrol.", roi, "gorunur", "bos")
                    if kayit_hiza is not None:
                        kayit["hizalama"] = kayit_hiza
                        kayit["fark"] = None if kontrol is None else round(float(kontrol), 3)
                    return kayit
                kayit = _kayit(
                    "yetersiz",
                    "Referans govdesi hedef goruntuyle eslesmiyor. Yuva UNKNOWN kalir.",
                    roi,
                    "gorunur",
                    "bilinmiyor",
                )
                if kayit_hiza is not None:
                    kayit["hizalama"] = kayit_hiza
                    kayit["fark"] = None if kontrol is None else round(float(kontrol), 3)
                return kayit
        fark = _referans_farki(goruntu, ayar, profil)
        if fark is not None:
            if fark >= float(profil.get("referans_fark_bos", 15.0)) and _bos_referans_uyumu(goruntu, ayar, profil, ad, fark):
                gerekce = "Yuva, dogrulanmis referans goruntuden farkli ve parca kutusu yok."
                if kontrol_kadraj_disi:
                    gerekce = "Kontrol bolgesi kadraj disinda. " + gerekce
                kayit = _kayit("bos", gerekce, roi, "gorunur", "bos")
            elif fark >= float(profil.get("referans_fark_bos", 15.0)):
                gerekce = "Referans farki bos yuva kaniti degil. Komsu parca veya ortu ayni farki uretebilir."
                if kontrol_kadraj_disi:
                    gerekce = "Kontrol bolgesi kadraj disinda. " + gerekce
                kayit = _kayit("yetersiz", gerekce, roi, "gorunur", "bilinmiyor")
            else:
                gerekce = "Referans goruntuyle fark bosluk icin yetersiz. Kutu yoklugu eksiklik degildir."
                if kontrol_kadraj_disi:
                    gerekce = "Kontrol bolgesi kadraj disinda. " + gerekce
                kayit = _kayit("yetersiz", gerekce, roi, "gorunur", "bilinmiyor")
            if kayit_hiza is not None:
                kayit["hizalama"] = kayit_hiza
                kayit["fark"] = round(float(fark), 3)
            if kontrol_kadraj_disi:
                kayit["kontrol_kadraj_disi"] = True
            return kayit
    if _halka_var(goruntu, roi, ayar, profil):
        kayit = _kayit("bos", "Yuva gorunur ve halka bos. Dogrulanmis geometrik kontrol.", roi, "gorunur", "bos")
        if kayit_hiza is not None:
            kayit["hizalama"] = kayit_hiza
        return kayit
    if not referans_uygulanir:
        kayit = _kayit(
            "yetersiz",
            (kayit_hiza or {}).get("gerekce") or "Hizalama guvenilir degil. Yuva UNKNOWN kalir.",
            roi,
            "gorunur",
            "bilinmiyor",
        )
        kayit["hizalama"] = kayit_hiza
        return kayit
    return _kayit("yetersiz", "Yuva geometrisi dogru olsa da bosluk kaniti yetersiz.", roi, "gorunur", "bilinmiyor")


def _hizali(goruntu, ayar, profil):
    kaynak = profil.get("referans_piksel")
    if kaynak is None and isinstance(profil.get("referans_goruntu"), str):
        try:
            kaynak = _profil_goruntu(profil["referans_goruntu"])
        except cv.error:
            kaynak = None
    daireler = []
    for ad in _parca_adlari(profil):
        yuva = (profil.get("yuvalar") or {}).get(ad) or {}
        merkez = _nokta(yuva.get("merkez"))
        yaricap = yuva.get("yaricap")
        if merkez is not None and _sayi(yaricap):
            daireler.append((merkez[0], merkez[1], float(yaricap) * 2.2))
    for daire in profil.get("govde_disi") or []:
        if isinstance(daire, (list, tuple)) and len(daire) == 3 and all(_sayi(oge) for oge in daire):
            daireler.append((float(daire[0]), float(daire[1]), float(daire[2])))
    bilgi = hizala(
        kaynak,
        goruntu,
        daireler,
        profil.get("onsel_homografi"),
        profil.get("ust_kes"),
        profil.get("govde_noktalari"),
    )
    if not bilgi.get("guvenilir") or bilgi.get("matris") is None:
        return ayar, profil, bilgi
    yeni_ayar = dict(ayar)
    merkez = _nokta(ayar.get("merkez"))
    if merkez is not None:
        yer = aktar(bilgi["matris"], merkez[0], merkez[1])
        if yer is None:
            bilgi = dict(bilgi)
            bilgi["guvenilir"] = False
            bilgi["gerekce"] = "Yuva merkezi hedef goruntuye aktarilamadi."
            return ayar, profil, {anahtar: deger for anahtar, deger in bilgi.items() if anahtar != "matris"}
        yeni_ayar["merkez"] = [yer[0], yer[1]]
        olcek = float(bilgi.get("olcek") or 1.0)
        if _sayi(ayar.get("yaricap")):
            yeni_ayar["yaricap"] = float(ayar["yaricap"]) * olcek
        if _sayi(ayar.get("ic_yaricap")):
            yeni_ayar["ic_yaricap"] = float(ayar["ic_yaricap"]) * olcek
        komsu = _nokta(ayar.get("komsu_merkez"))
        if komsu is not None:
            komsu_yer = aktar(bilgi["matris"], komsu[0], komsu[1])
            if komsu_yer is not None:
                yeni_ayar["komsu_merkez"] = [komsu_yer[0], komsu_yer[1]]
        yaricap = float(yeni_ayar.get("yaricap") or 0)
        yeni_ayar["manuel"] = [
            int(round(yer[0] - yaricap)),
            int(round(yer[1] - yaricap)),
            int(round(yaricap * 2)),
            int(round(yaricap * 2)),
        ]
    yeni_profil = dict(profil)
    burkulmus = referansi_burk(kaynak, bilgi["matris"], goruntu.shape)
    hedef_daire = []
    olcek = float(bilgi.get("olcek") or 1.0)
    for cx, cy, yaricap in daireler:
        yer_daire = aktar(bilgi["matris"], cx, cy)
        if yer_daire is not None:
            hedef_daire.append((yer_daire[0], yer_daire[1], yaricap * olcek))
    govde = _maske_govde(goruntu.shape, hedef_daire, profil.get("ust_kes"))
    aydinlik = aydinlat(burkulmus, goruntu, govde)
    if aydinlik is None:
        bilgi = dict(bilgi)
        bilgi["guvenilir"] = False
        bilgi["gerekce"] = "Govde aydinlatmasi esitlenemedi. Yuva UNKNOWN kalir."
        return ayar, profil, {anahtar: deger for anahtar, deger in bilgi.items() if anahtar != "matris"}
    kontrol = _nokta(yeni_profil.get("kontrol_merkez"))
    if kontrol is not None:
        kontrol_yer = aktar(bilgi["matris"], kontrol[0], kontrol[1])
        if kontrol_yer is not None:
            yeni_profil["kontrol_merkez"] = [kontrol_yer[0], kontrol_yer[1]]
            if _sayi(yeni_profil.get("kontrol_yaricap")):
                yeni_profil["kontrol_yaricap"] = float(yeni_profil["kontrol_yaricap"]) * float(bilgi.get("olcek") or 1.0)
    yeni_profil["referans_piksel"] = aydinlik
    yeni_profil["_hiza_matris"] = bilgi["matris"]
    yeni_profil["_hiza_daireler"] = hedef_daire
    yeni_profil.pop("referans_goruntu", None)
    disari = {anahtar: deger for anahtar, deger in bilgi.items() if anahtar != "matris"}
    return yeni_ayar, yeni_profil, disari


def _maske_govde(sekil, daireler, ust_kes):
    maske = np.full(sekil[:2], 255, np.uint8)
    if ust_kes is not None:
        maske[: int(sekil[0] * float(ust_kes)), :] = 0
    for cx, cy, yaricap in daireler or []:
        cv.circle(maske, (int(round(cx)), int(round(cy))), int(round(yaricap)), 0, -1)
    return maske


def _roi(ayar, referans, genislik, yukseklik):
    manuel = ayar.get("manuel")
    if _dort(manuel):
        return [int(manuel[0]), int(manuel[1]), int(manuel[2]), int(manuel[3])]
    if referans is None:
        return None
    if not all(_sayi(ayar.get(ad)) for ad in ("dx", "dy", "dis")):
        return None
    sol, ust, sag, alt = referans
    merkez_x = (sol + sag) / 2 + float(ayar["dx"])
    merkez_y = (ust + alt) / 2 + float(ayar["dy"])
    yaricap = float(ayar["dis"])
    return [
        int(round(merkez_x - yaricap)),
        int(round(merkez_y - yaricap)),
        int(round(yaricap * 2)),
        int(round(yaricap * 2)),
    ]


def _halka_var(goruntu, roi, ayar, profil):
    sol, ust, gen, yuk = roi
    parca = goruntu[ust:ust + yuk, sol:sol + gen]
    if parca.size == 0:
        return False
    gri = cv.cvtColor(parca, cv.COLOR_BGR2GRAY) if parca.ndim == 3 else parca
    kenar = cv.Canny(cv.GaussianBlur(gri, (3, 3), 0), 40, 120)
    yukseklik, genislik = kenar.shape[:2]
    if min(genislik, yukseklik) < 8:
        return False
    merkez = (genislik / 2.0, yukseklik / 2.0)
    dis = min(genislik, yukseklik) / 2.0
    ic = _ic_yaricap(ayar, dis)
    yy, xx = np.ogrid[:yukseklik, :genislik]
    uzaklik = np.sqrt((xx - merkez[0]) ** 2 + (yy - merkez[1]) ** 2)
    halka = (uzaklik >= ic) & (uzaklik <= dis)
    ic_disk = uzaklik < ic
    if int(halka.sum()) < 8 or int(ic_disk.sum()) < 4:
        return False
    dis_oran = float(kenar[halka].mean()) / 255.0
    ic_oran = float(kenar[ic_disk].mean()) / 255.0
    if dis_oran < float(profil.get("halka_dis_kenar", 0.12)) or ic_oran > float(profil.get("halka_ic_kenar", 0.08)):
        return False
    kose = gri[:4, :4]
    if kose.size == 0:
        return False
    return abs(float(np.median(gri[ic_disk])) - float(np.median(kose))) <= float(profil.get("halka_ic_fark", 35.0))


def _bos_referans_uyumu(goruntu, ayar, profil, ad, dolu_fark):
    """Dolu referans farkı tek başına boşluk değildir. Boş referans daha yakın olmalıdır.

    Pul için boş pul, segmanı duran boş pul karesinden de yakın olmalıdır.
    Segman için tersi geçerlidir. Boş referans yoksa eski fark kuralı kalır.
    Eşik değişmez.
    """
    if ad == "washer":
        bos_yol = profil.get("referans_bos_pul")
        komsu_yol = profil.get("referans_bos_segman")
    elif ad == "circlip":
        bos_yol = profil.get("referans_bos_segman")
        komsu_yol = profil.get("referans_bos_pul")
    else:
        return True
    if not isinstance(bos_yol, str) or not bos_yol:
        return True
    if ad == "circlip" and not _kalibrasyon_ayirir(goruntu, ayar, profil, bos_yol):
        return False
    bos_fark = _yol_farki(goruntu, ayar, profil, bos_yol)
    if bos_fark is None or not (bos_fark < float(dolu_fark)):
        return False
    if isinstance(komsu_yol, str) and komsu_yol:
        komsu_fark = _yol_farki(goruntu, ayar, profil, komsu_yol)
        if komsu_fark is None or not (bos_fark < komsu_fark):
            return False
    return True


def _kalibrasyon_ayirir(goruntu, ayar, profil, bos_yol):
    """Boş ve dolu kalibrasyon kareleri eşiğin altında kalıyorsa boşluk yazılmaz.

    Eşik değişmez. Ayrım yoksa kutu yokluğu eksiklik değildir.
    """
    bos = _profil_goruntu(bos_yol)
    if bos is None or goruntu is None or bos.shape != goruntu.shape:
        return False
    ayar2, profil2, bilgi = _hizali(bos, ayar, dict(profil))
    if not bilgi.get("guvenilir"):
        return False
    profil2 = dict(profil2)
    profil2["_kazanc"] = 1.0
    fark = _referans_farki(bos, ayar2, profil2)
    return fark is not None and fark >= float(profil.get("referans_fark_bos", 15.0))


def _yol_farki(goruntu, ayar, profil, yol):
    kaynak = _profil_goruntu(yol)
    if kaynak is None or goruntu is None or kaynak.shape != goruntu.shape:
        return None
    matris = profil.get("_hiza_matris")
    if matris is not None:
        kaynak = referansi_burk(kaynak, matris, goruntu.shape)
        govde = _maske_govde(goruntu.shape, profil.get("_hiza_daireler") or [], profil.get("ust_kes"))
        aydinlik = aydinlat(kaynak, goruntu, govde)
        if aydinlik is None:
            return None
        kaynak = aydinlik
    yerel = dict(profil)
    yerel["referans_piksel"] = kaynak
    return _referans_farki(goruntu, ayar, yerel)


def _referans_farki(goruntu, ayar, profil):
    merkez = _nokta(ayar.get("merkez"))
    yaricap = ayar.get("yaricap")
    if merkez is None or not _sayi(yaricap) or float(yaricap) < 4:
        return None
    kaynak = profil.get("referans_piksel")
    if kaynak is None and isinstance(profil.get("referans_goruntu"), str):
        try:
            kaynak = _profil_goruntu(profil["referans_goruntu"])
        except cv.error:
            return None
    if kaynak is None or getattr(kaynak, "shape", None) != goruntu.shape:
        return None
    cx, cy = merkez
    r = float(yaricap)
    ic = float(ayar["ic_yaricap"]) if _sayi(ayar.get("ic_yaricap")) else 0.0
    sol, ust = int(round(cx - r)), int(round(cy - r))
    gen = max(8, int(round(r * 2)))
    if sol < 0 or ust < 0 or sol + gen > goruntu.shape[1] or ust + gen > goruntu.shape[0]:
        return None
    komsu = _nokta(ayar.get("komsu_merkez"))
    yy, xx = np.mgrid[ust:ust + gen, sol:sol + gen]
    uzak = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    maske = (uzak <= r) & (uzak >= ic)
    if komsu is not None:
        diger = np.sqrt((xx - komsu[0]) ** 2 + (yy - komsu[1]) ** 2)
        if _sayi(ayar.get("komsu_yaricap")) and float(ayar["komsu_yaricap"]) > 0:
            maske = maske & (diger > float(ayar["komsu_yaricap"]))
        else:
            maske = maske & (uzak + 1 < diger)
    if int(maske.sum()) < 20:
        return None
    gri = cv.cvtColor(goruntu[ust:ust + gen, sol:sol + gen], cv.COLOR_BGR2GRAY).astype(np.float32)
    ref = cv.cvtColor(kaynak[ust:ust + gen, sol:sol + gen], cv.COLOR_BGR2GRAY).astype(np.float32)
    kazanc = profil.get("_kazanc")
    if _sayi(kazanc) and kazanc != 1.0:
        ref = ref * float(kazanc)
    return float(np.mean(np.abs(gri - ref)[maske]))


def _komsu_diski(ayar, profil, ad):
    """Komşu halkanın içi bu parçanın farkına girmez. Eşik değişmez."""
    ayar = dict(ayar or {})
    if _sayi(ayar.get("komsu_yaricap")):
        return ayar
    komsu = _nokta(ayar.get("komsu_merkez"))
    if komsu is None:
        return ayar
    for diger_ad, diger in (profil.get("yuvalar") or {}).items():
        if diger_ad == ad or not isinstance(diger, dict):
            continue
        merkez = _nokta(diger.get("merkez"))
        if merkez is None or not _sayi(diger.get("yaricap")):
            continue
        if abs(merkez[0] - komsu[0]) <= 2 and abs(merkez[1] - komsu[1]) <= 2:
            ayar["komsu_yaricap"] = float(diger["yaricap"])
            break
    return ayar


def _parca_adlari(profil):
    """Pul ve segman her profilde vardır. Kapak yalnız kendi kontrol bölgesi tanımlıysa eklenir."""
    adlar = list(PARCALAR)
    if isinstance((profil or {}).get("yuvalar"), dict) and "cover" in profil["yuvalar"]:
        adlar.append("cover")
    return adlar


def _kontrol_kadraj_disi(goruntu, profil):
    """Kontrol diski görüntüde örneklenemiyorsa doğrudur. Nokta sıkıştırılmaz."""
    if not isinstance(profil, dict) or profil.get("kontrol_kazanc") is not True:
        return False
    merkez = _nokta(profil.get("kontrol_merkez"))
    yaricap = profil.get("kontrol_yaricap")
    if merkez is None or not _sayi(yaricap) or goruntu is None:
        return False
    if not _disk_icerde(goruntu, merkez, float(yaricap)):
        return True
    kaynak = profil.get("referans_piksel")
    if kaynak is None and isinstance(profil.get("referans_goruntu"), str):
        try:
            kaynak = _profil_goruntu(profil["referans_goruntu"])
        except cv.error:
            kaynak = None
    if kaynak is not None and not _disk_icerde(kaynak, merkez, float(yaricap)):
        return True
    return False


def _disk_icerde(goruntu, merkez, yaricap):
    if goruntu is None or getattr(goruntu, "size", 0) == 0 or merkez is None:
        return False
    cx, cy = merkez
    r = float(yaricap)
    sol, ust = int(round(cx - r)), int(round(cy - r))
    gen = max(4, int(round(r * 2)))
    return not (sol < 0 or ust < 0 or sol + gen > goruntu.shape[1] or ust + gen > goruntu.shape[0])


def _kontrol_kazanc(goruntu, profil):
    """Kontrol bölgesinden kazanç. Aralık dışındaki kazanç referansı güvenilmez kılar.

    Eşik değişmez. Kontrol bölgesi yoksa kazanç aranmaz.
    """
    if profil.get("kontrol_kazanc") is not True:
        return 1.0
    merkez = _nokta(profil.get("kontrol_merkez"))
    yaricap = profil.get("kontrol_yaricap")
    if merkez is None or not _sayi(yaricap):
        return None
    kaynak = profil.get("referans_piksel")
    if kaynak is None and isinstance(profil.get("referans_goruntu"), str):
        try:
            kaynak = _profil_goruntu(profil["referans_goruntu"])
        except cv.error:
            kaynak = None
    if kaynak is None or getattr(kaynak, "shape", None) != goruntu.shape:
        return None
    hedef = _disk_medyan(goruntu, merkez, float(yaricap))
    ref = _disk_medyan(kaynak, merkez, float(yaricap))
    if hedef is None or ref is None or ref < 8.0:
        return None
    kazanc = hedef / ref
    if not 0.55 <= kazanc <= 1.8:
        return None
    return kazanc


def _disk_medyan(goruntu, merkez, yaricap):
    cx, cy = merkez
    r = float(yaricap)
    sol, ust = int(round(cx - r)), int(round(cy - r))
    gen = max(4, int(round(r * 2)))
    if sol < 0 or ust < 0 or sol + gen > goruntu.shape[1] or ust + gen > goruntu.shape[0]:
        return None
    gri = cv.cvtColor(goruntu[ust:ust + gen, sol:sol + gen], cv.COLOR_BGR2GRAY)
    yy, xx = np.mgrid[0:gen, 0:gen]
    maske = (xx - gen / 2.0) ** 2 + (yy - gen / 2.0) ** 2 <= r * r
    if int(maske.sum()) < 8:
        return None
    return float(np.median(gri[maske]))


def _kontrol_farki(goruntu, profil):
    merkez = _nokta(profil.get("kontrol_merkez"))
    yaricap = profil.get("kontrol_yaricap")
    if merkez is None or not _sayi(yaricap):
        return 0.0
    return _referans_farki(
        goruntu,
        {"merkez": merkez, "yaricap": yaricap},
        profil,
    )


def _ic_yaricap(ayar, dis):
    """Kalibre ic yaricap. `ic` yoksa profildeki `ic_yaricap` okunur."""
    if isinstance(ayar, dict):
        if _sayi(ayar.get("ic")):
            return float(ayar["ic"])
        if _sayi(ayar.get("ic_yaricap")):
            return float(ayar["ic_yaricap"])
    return dis * 0.45


def _nokta(deger):
    if not isinstance(deger, (list, tuple)) or len(deger) != 2 or not all(_sayi(oge) for oge in deger):
        return None
    return float(deger[0]), float(deger[1])


def _sinif_var(tespitler, ad):
    for aday in tespitler:
        if aday.get("name") == ad and _xyxy(aday.get("bbox")) is not None and float(aday.get("confidence") or 0) >= 0.5:
            return True
    return False


def _parca_var(tespitler, ad, roi):
    for aday in tespitler:
        if aday.get("name") != ad:
            continue
        kutu = _xyxy(aday.get("bbox"))
        if _merkez_icerde(kutu, roi) and _kesisim(kutu, roi) > 0.2:
            return True
    return False


def _gercek_ortulme(goruntu, tespitler, ad, roi, ayar):
    """Dikdörtgen kesişme adaydır. Aynı eksendeki mil, rulman, pul ve segman örtülme değildir.

    Kapak gibi eksen dışı bir kutu halkayı kapatıyorsa ve halka okunmuyorsa örtülme vardır.
    Kapak kutusu yuva merkezinin dışında kalsa da halkayı kapatabilir.
    """
    kutu = _kaplayan_kutu(tespitler, ad, roi, ayar)
    if kutu is None:
        return False
    if not _halka_okunur(goruntu, roi, ayar):
        return True
    return not _kapali_halka_okunur(goruntu, roi, ayar, kutu)


def _kutu_halkayi_kaplar(tespitler, ad, roi, ayar):
    return _kaplayan_kutu(tespitler, ad, roi, ayar) is not None


def _kaplayan_kutu(tespitler, ad, roi, ayar):
    for aday in tespitler:
        if aday.get("name") in (ad, "bearing", "shaft", "washer", "circlip"):
            continue
        kutu = _xyxy(aday.get("bbox"))
        if kutu is not None and _halka_kesisim(kutu, roi, ayar) >= 0.55:
            return kutu
    return None


def _kapali_halka_okunur(goruntu, roi, ayar, kutu):
    """Kapak kutusunun içindeki halka yayı okunuyorsa örtülme yazılmaz."""
    if goruntu is None or roi is None or kutu is None:
        return False
    sol, ust, gen, yuk = roi
    parca = goruntu[ust:ust + yuk, sol:sol + gen]
    if parca.size == 0:
        return False
    gri = cv.cvtColor(parca, cv.COLOR_BGR2GRAY) if parca.ndim == 3 else parca
    kenar = cv.Canny(cv.GaussianBlur(gri, (3, 3), 0), 40, 120)
    merkez_x = sol + gen / 2.0
    merkez_y = ust + yuk / 2.0
    dis = min(gen, yuk) / 2.0
    ic = _ic_yaricap(ayar, dis)
    ornek = 0
    kenar_toplam = 0.0
    adim = max(1, int(dis / 12))
    for y in range(int(ust), int(ust + yuk), adim):
        for x in range(int(sol), int(sol + gen), adim):
            uzak = ((x - merkez_x) ** 2 + (y - merkez_y) ** 2) ** 0.5
            if uzak < ic or uzak > dis:
                continue
            if not (kutu[0] <= x < kutu[2] and kutu[1] <= y < kutu[3]):
                continue
            ornek += 1
            kenar_toplam += float(kenar[y - int(ust), x - int(sol)])
    if ornek < 8:
        return False
    return (kenar_toplam / ornek) / 255.0 >= 0.12


def _halka_kesisim(kutu, roi, ayar):
    if kutu is None:
        return 0.0
    sol, ust, gen, yuk = roi
    merkez_x = sol + gen / 2.0
    merkez_y = ust + yuk / 2.0
    dis = min(gen, yuk) / 2.0
    ic = _ic_yaricap(ayar, dis)
    if dis <= ic:
        return _kesisim(kutu, roi)
    ornek = 0
    icinde = 0
    adim = max(1, int(dis / 12))
    for y in range(int(ust), int(ust + yuk), adim):
        for x in range(int(sol), int(sol + gen), adim):
            uzak = ((x - merkez_x) ** 2 + (y - merkez_y) ** 2) ** 0.5
            if uzak < ic or uzak > dis:
                continue
            ornek += 1
            if kutu[0] <= x < kutu[2] and kutu[1] <= y < kutu[3]:
                icinde += 1
    if ornek < 8:
        return _kesisim(kutu, roi)
    return icinde / ornek


def _halka_okunur(goruntu, roi, ayar):
    if _halka_var(goruntu, roi, ayar if isinstance(ayar, dict) else {}, {"halka_dis_kenar": 0.04, "halka_ic_kenar": 0.2}):
        return True
    sol, ust, gen, yuk = roi
    parca = goruntu[ust:ust + yuk, sol:sol + gen]
    if parca.size == 0:
        return False
    gri = cv.cvtColor(parca, cv.COLOR_BGR2GRAY) if parca.ndim == 3 else parca
    return float(gri.std()) >= 12.0


def _merkez_icerde(kutu, roi):
    if kutu is None:
        return False
    cx = (kutu[0] + kutu[2]) / 2
    cy = (kutu[1] + kutu[3]) / 2
    return roi[0] <= cx < roi[0] + roi[2] and roi[1] <= cy < roi[1] + roi[3]


def _kesisim(kutu, roi):
    if kutu is None:
        return 0.0
    sol = max(kutu[0], roi[0])
    ust = max(kutu[1], roi[1])
    sag = min(kutu[2], roi[0] + roi[2])
    alt = min(kutu[3], roi[1] + roi[3])
    if sag <= sol or alt <= ust:
        return 0.0
    alan = max(1, roi[2] * roi[3])
    return ((sag - sol) * (alt - ust)) / alan


def _xyxy(kutu):
    if not isinstance(kutu, (list, tuple)) or len(kutu) != 4:
        return None
    if _dort_sayi(kutu) and kutu[2] > kutu[0] and kutu[3] > kutu[1]:
        return [float(kutu[0]), float(kutu[1]), float(kutu[2]), float(kutu[3])]
    return None


def _kutu(tespitler, ad):
    adaylar = []
    for aday in tespitler:
        if aday.get("name") != ad:
            continue
        kutu = _xyxy(aday.get("bbox"))
        if kutu is not None and float(aday.get("confidence") or 0) >= 0.5:
            adaylar.append(kutu)
    if len(adaylar) != 1:
        return None
    return adaylar[0]


def _bulaniklik(goruntu):
    gri = cv.cvtColor(goruntu, cv.COLOR_BGR2GRAY) if goruntu.ndim == 3 else goruntu
    return float(cv.Laplacian(gri, cv.CV_64F).var())


def _icerde(roi, genislik, yukseklik):
    sol, ust, gen, yuk = roi
    return sol >= 0 and ust >= 0 and gen > 4 and yuk > 4 and sol + gen <= genislik and ust + yuk <= yukseklik


def _manuel(ayar):
    return _dort(ayar.get("manuel"))


def _dort(deger):
    return isinstance(deger, (list, tuple)) and len(deger) == 4 and _dort_sayi(deger)


def _dort_sayi(deger):
    return all(_sayi(oge) for oge in deger)


def _sayi(deger):
    return isinstance(deger, (int, float)) and not isinstance(deger, bool)


def _kayit(durum, gerekce, roi, gorunurluk=None, doluluk=None):
    return {
        "durum": durum,
        "gerekce": gerekce,
        "roi": roi,
        "gorunurluk": gorunurluk or durum,
        "doluluk": doluluk or "bilinmiyor",
    }


def _bos_profil():
    return {
        "profil": "yok",
        "dogrulanmis": False,
        "fiziksel_olcum": False,
        "sentetik": False,
        "referans": "bearing",
        "yuvalar": {},
    }
