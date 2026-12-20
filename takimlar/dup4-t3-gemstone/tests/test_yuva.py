"""Yuva görünürlüğü. Kutu yokluğu E01 değildir. Karar motoru kodu yazar.

    py -3 tests/test_yuva.py
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.adapter import uyarla
from vision.modul import GorselModul
from vision.yuva import degerlendir, profil_yukle, uygula


def test_dolu_bos_ortulu_kadraj_bulanik_referans():
    profil = _profil()
    bos = degerlendir(_halka(), _referans(), profil)["yuvalar"]["washer"]
    assert bos["durum"] == "bos"
    assert bos["gorunurluk"] == "gorunur"
    assert bos["doluluk"] == "bos"
    dolu = degerlendir(_halka(), _referans() + [_tespit("washer", [138, 68, 182, 112], 0.9)], profil)["yuvalar"]["washer"]
    assert dolu["durum"] == "dolu"
    assert dolu["gorunurluk"] == "gorunur"
    assert dolu["doluluk"] == "dolu"
    gorunen = degerlendir(_halka(), _referans() + [_tespit("cover", [130, 60, 190, 120], 0.9)], profil)["yuvalar"]["washer"]
    assert gorunen["durum"] != "ortulu"
    kapatilmis = _halka()
    cv.rectangle(kapatilmis, (136, 66), (184, 114), (28, 28, 28), -1)
    cv.rectangle(kapatilmis, (20, 20), (70, 70), (220, 220, 220), -1)
    ortulu = degerlendir(kapatilmis, _referans() + [_tespit("cover", [130, 60, 190, 120], 0.9)], profil)["yuvalar"]["washer"]
    assert ortulu["durum"] == "ortulu"
    komsu = degerlendir(_halka(), _referans() + [_tespit("circlip", [130, 60, 190, 120], 0.9)], profil)["yuvalar"]["washer"]
    assert komsu["durum"] != "ortulu"
    disari = _profil()
    disari["yuvalar"]["washer"]["dy"] = -220
    assert degerlendir(_halka(), _referans(), disari)["yuvalar"]["washer"]["durum"] == "kadraj_disi"
    bulanik = cv.GaussianBlur(_halka(), (31, 31), 0)
    assert degerlendir(bulanik, _referans(), profil)["yuvalar"]["washer"]["durum"] == "bulanik"
    assert degerlendir(_halka(), [], profil)["yuvalar"]["washer"]["durum"] == "referans_yok"


def test_kutu_yoklugu_ve_dogrulanmamis_profil_e01_yazmaz():
    profil = _profil()
    profil["dogrulanmis"] = False
    rapor = degerlendir(_halka(), _referans(), profil)
    assert rapor["yuvalar"]["washer"]["durum"] == "yetersiz"
    assert _kararlar(_halka(), _referans(), profil, "a", "b")[1]["error_codes"] == []
    yalniz_pul = [_tespit("washer", [138, 68, 182, 112], 0.91)]
    assert degerlendir(_halka(), yalniz_pul, profil)["yuvalar"]["washer"]["durum"] == "referans_yok"
    korunan = _gozlem(_halka(), yalniz_pul, profil, "koru", 1000, "K1", "OBSERVE")[0]
    assert _parca(korunan, "washer_1")["visibility"] == "VISIBLE"
    assert _parca(korunan, "washer_1")["bbox"] is not None
    gurultu = np.full((320, 320, 3), 30, np.uint8)
    cv.rectangle(gurultu, (20, 20), (80, 80), (90, 90, 90), -1)
    assert degerlendir(gurultu, _referans(), _profil())["yuvalar"]["washer"]["durum"] == "yetersiz"
    assert _kararlar(gurultu, _referans(), _profil(), "n1", "n2")[1]["error_codes"] == []


def test_tek_kare_ayni_kare_iki_kare_ve_duzeltme():
    profil = _profil()
    tek = _kararlar(_halka(), _referans(), profil, "tek")
    assert tek[0]["error_codes"] == []
    ayni = _oturum([
        (_halka(), _referans(), "kare", 1000, "D1", "OBSERVE"),
        (_halka(), _referans(), "kare", 2000, "D2", "OBSERVE"),
    ], profil)
    assert ayni[0]["error_codes"] == []
    assert ayni[1]["error_codes"] == []
    iki = _oturum([
        (_halka(), _referans(), "kare-1", 1000, "D1", "OBSERVE"),
        (_halka(), _referans(), "kare-2", 2000, "D2", "OBSERVE"),
    ], profil)
    assert iki[0]["error_codes"] == []
    assert iki[1]["error_codes"] == ["E01"]
    recete = test_recetesi()
    plan = kurtar(recete, iki[1], ortam="test", plan_id="yuva-pul")
    assert plan.mesaj is not None
    assert plan.mesaj.get("status") == "PLAN_FOUND"
    dolu_tespit = _referans() + [_tespit("washer", [138, 68, 182, 112], 0.92)]
    duzeltme = _oturum([
        (_halka(), _referans(), "h1", 1000, "D1", "OBSERVE"),
        (_halka(), _referans(), "h2", 2000, "D2", "OBSERVE"),
        (_disk(), dolu_tespit, "d1", 3000, "R1", "RECHECK"),
        (_disk(), dolu_tespit, "d2", 4000, "R2", "RECHECK"),
    ], profil)
    assert duzeltme[1]["error_codes"] == ["E01"]
    assert duzeltme[3]["error_codes"] == []
    dogrulama = dogrula_plani(recete, plan.mesaj, [_gozlem(_disk(), dolu_tespit, profil, "d2", 4000, "R2", "RECHECK")[0]], duzeltme[3], ortam="test")
    assert dogrulama.gercek_basari is False


def test_segman_iki_kare_mevcut_motor():
    profil = _profil()
    img = _segman()
    kararlar = _oturum([
        (img, _referans(), "s1", 1000, "D1", "OBSERVE"),
        (img, _referans(), "s2", 2000, "D2", "OBSERVE"),
    ], profil)
    assert kararlar[1]["error_codes"] == ["E01"]
    plan = kurtar(test_recetesi(), kararlar[1], ortam="test", plan_id="yuva-segman")
    assert plan.mesaj is None
    assert plan.neden == "unknown_hedef"


def test_referans_goruntu_bos_ve_ayni_kareyi_ayirir():
    referans = _halka()
    cv.circle(referans, (160, 90), 16, (180, 180, 180), -1)
    bos = _halka()
    profil = _profil()
    profil["referans_piksel"] = referans
    profil["referans_fark_bos"] = 15.0
    profil["yuvalar"]["washer"]["merkez"] = [160, 90]
    profil["yuvalar"]["washer"]["yaricap"] = 18
    profil["yuvalar"]["washer"]["manuel"] = [142, 72, 36, 36]
    assert degerlendir(bos, _referans(), profil)["yuvalar"]["washer"]["durum"] == "bos"
    assert degerlendir(referans, _referans(), profil)["yuvalar"]["washer"]["durum"] == "yetersiz"
    disarida = _referans() + [_tespit("washer", [10, 10, 40, 40], 0.8)]
    assert degerlendir(bos, disarida, profil)["yuvalar"]["washer"]["durum"] == "yetersiz"
    kararlar = _kararlar(bos, _referans(), profil, "r1", "r2")
    assert kararlar[0]["error_codes"] == []
    assert kararlar[1]["error_codes"] == ["E01"]
    ayni = _kararlar(referans, _referans(), profil, "a1", "a2")
    assert ayni[1]["error_codes"] == []


def test_dogru_montaj_ortulu_ve_ayni_kare_e01_yazmaz():
    profil = _profil()
    dolu = _referans() + [_tespit("washer", [138, 68, 182, 112], 0.93), _tespit("circlip", [220, 140, 256, 176], 0.9)]
    dogru = _oturum([
        (_disk(), dolu, "dogru-1", 1000, "D1", "OBSERVE"),
        (_disk(), dolu, "dogru-2", 2000, "D2", "OBSERVE"),
    ], profil)
    assert dogru[1]["error_codes"] == []
    kapali = _halka()
    cv.rectangle(kapali, (136, 66), (184, 114), (28, 28, 28), -1)
    cv.rectangle(kapali, (20, 20), (70, 70), (220, 220, 220), -1)
    ortulu = _oturum([
        (kapali, _referans() + [_tespit("cover", [130, 60, 190, 120], 0.9)], "o1", 1000, "D1", "OBSERVE"),
        (kapali, _referans() + [_tespit("cover", [130, 60, 190, 120], 0.9)], "o2", 2000, "D2", "OBSERVE"),
    ], profil)
    assert ortulu[1]["error_codes"] == []
    ayni = _oturum([
        (_halka(), _referans(), "aynı", 1000, "D1", "OBSERVE"),
        (_halka(), _referans(), "aynı", 2000, "D2", "OBSERVE"),
    ], profil)
    assert ayni[1]["error_codes"] == []


def test_ic_yaricap_ve_referans_uyusmazliginda_halka():
    profil = _profil()
    profil["yuvalar"]["washer"] = {"dx": 0, "dy": -70, "dis": 24, "ic_yaricap": 12}
    bos = degerlendir(_halka(), _referans(), profil)["yuvalar"]["washer"]
    assert bos["durum"] == "bos"
    dolu = degerlendir(_disk(), _referans(), profil)["yuvalar"]["washer"]
    assert dolu["durum"] != "bos"
    profil["hizalama"] = False
    profil["referans_goruntu"] = "yok.jpg"
    profil["kontrol_merkez"] = [40, 40]
    profil["kontrol_yaricap"] = 8
    uyusmaz = degerlendir(_halka(), _referans(), profil)["yuvalar"]["washer"]
    assert uyusmaz["durum"] == "bos"
    kapali = degerlendir(_disk(), _referans(), profil)["yuvalar"]["washer"]
    assert kapali["durum"] != "bos"


def test_gercek_goruntu_bos_yuva_yazmaz():
    modul = GorselModul()
    yol = KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_eksik_pul.png"
    goruntu = cv.imread(str(yol))
    satir = modul.gozlem(
        {
            "session_id": "gercek",
            "frame_id": "extra10_eksik_pul",
            "timestamp_ms": 1000,
            "event_type": "OBSERVE",
            "image": {"width": goruntu.shape[1], "height": goruntu.shape[0], "path": str(yol)},
        },
        goruntu,
    )
    assert modul.son_yuva["dogrulanmis"] is False
    assert all(bilgi["durum"] != "bos" for bilgi in modul.son_yuva["yuvalar"].values())
    gozlem = uyarla(
        satir,
        decision_point_id="G1",
        source="representative",
        image={"width": goruntu.shape[1], "height": goruntu.shape[0], "path": str(yol)},
        session_id="gercek",
        event_type="OBSERVE",
        timestamp_ms=1000,
        frame_id="extra10_eksik_pul",
    )
    pul = _parca(gozlem, "washer_1")
    if pul["visibility"] == "VISIBLE":
        assert pul["bbox"] is not None
    else:
        assert pul["visibility"] in ("UNKNOWN", "OCCLUDED")
    assert KararBaglanti(test_recetesi()).karar(gozlem)["error_codes"] == []
    disk = profil_yukle()
    assert disk["dogrulanmis"] is False
    assert disk["fiziksel_olcum"] is False
    kamera_b = profil_yukle("kamera_b")
    assert kamera_b["profil"] == "kamera-b-aday"
    assert kamera_b["referans"] == "shaft"
    assert kamera_b["dogrulanmis"] is False


def _profil():
    return {
        "profil": "sentetik-test",
        "dogrulanmis": True,
        "fiziksel_olcum": False,
        "sentetik": True,
        "referans": "bearing",
        "bulaniklik_esigi": 12.0,
        "halka_dis_kenar": 0.08,
        "halka_ic_kenar": 0.1,
        "yuvalar": {
            "washer": {"dx": 0, "dy": -70, "dis": 24, "ic": 12},
            "circlip": {"dx": 78, "dy": 0, "dis": 16, "ic": 8},
        },
    }


def _halka():
    img = np.full((320, 320, 3), 25, np.uint8)
    cv.circle(img, (160, 90), 20, (210, 210, 210), 2)
    return img


def _disk():
    img = _halka()
    cv.circle(img, (160, 90), 16, (180, 180, 180), -1)
    return img


def _segman():
    img = np.full((320, 320, 3), 25, np.uint8)
    cv.circle(img, (238, 160), 13, (210, 210, 210), 2)
    return img


def _referans():
    return [
        _tespit("bearing", [130, 130, 190, 190], 0.95),
        _tespit("shaft", [150, 150, 170, 210], 0.9),
    ]


def _tespit(ad, kutu, guven):
    return {"name": ad, "bbox": kutu, "confidence": guven, "center": ((kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2)}


def _kararlar(img, tespitler, profil, *kareler):
    return _oturum([(img, tespitler, kare, 1000 * (indeks + 1), "D{0}".format(indeks + 1), "OBSERVE") for indeks, kare in enumerate(kareler)], profil)


def _oturum(adimlar, profil):
    bag = KararBaglanti(test_recetesi())
    kararlar = []
    for img, tespitler, kare, zaman, nokta, olay in adimlar:
        gozlem, _rapor = _gozlem(img, tespitler, profil, kare, zaman, nokta, olay)
        kararlar.append(bag.karar(gozlem))
    return kararlar


def _gozlem(img, tespitler, profil, kare, zaman, nokta, olay):
    rapor = degerlendir(img, tespitler, profil)
    satirlar = []
    for pid, ad in (("S1", "shaft"), ("B1", "bearing"), ("W1", "washer"), ("C1", "circlip"), ("K1", "cover")):
        kutu = next((aday["bbox"] for aday in tespitler if aday["name"] == ad), None)
        satirlar.append(
            {
                "session_id": "yuva-test",
                "frame_id": kare,
                "timestamp_ms": zaman,
                "part_id": pid,
                "bbox": kutu,
                "confidence": 0.9 if kutu else None,
                "visibility": "VISIBLE" if kutu else "UNKNOWN",
                "evidence_id": "ev-{0}-{1}".format(kare, pid),
                "event_type": olay,
            }
        )
    uygula(satirlar, rapor)
    return uyarla(
        satirlar,
        decision_point_id=nokta,
        source="representative",
        image={"width": img.shape[1], "height": img.shape[0]},
        session_id="yuva-test",
        event_type=olay,
        timestamp_ms=zaman,
        frame_id=kare,
    ), rapor


def _parca(gozlem, kimlik):
    return next(parca for parca in gozlem["parts"] if parca["part_id"] == kimlik)


if __name__ == "__main__":
    test_dolu_bos_ortulu_kadraj_bulanik_referans()
    test_kutu_yoklugu_ve_dogrulanmamis_profil_e01_yazmaz()
    test_tek_kare_ayni_kare_iki_kare_ve_duzeltme()
    test_segman_iki_kare_mevcut_motor()
    test_referans_goruntu_bos_ve_ayni_kareyi_ayirir()
    test_dogru_montaj_ortulu_ve_ayni_kare_e01_yazmaz()
    test_ic_yaricap_ve_referans_uyusmazliginda_halka()
    test_gercek_goruntu_bos_yuva_yazmaz()
    print("yuva_tamam")
