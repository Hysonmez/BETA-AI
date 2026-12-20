"""Kontrollü gözlemle karar mantığı. YOLO çıktısı ve resmî skor değildir.

Reçete kopyası yalnız bellektedir. Üretim dosyasına tolerans yazılmaz.
"""

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import KararBaglanti
from evaluation.experiment_runner import deneyleri_karsilastir
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


KOK = Path(__file__).resolve().parents[2]
PARCALAR = (
    ("shaft_1", 0, "shaft", "shaft_seat"),
    ("bearing_1", 1, "bearing", "bearing_seat"),
    ("washer_1", 2, "washer", "washer_seat"),
    ("circlip_1", 3, "circlip", "circlip_seat"),
    ("cover_1", 4, "cover", "cover_seat"),
)


def calistir():
    beklenen = []
    tahmin = {ad: [] for ad in ("A", "B", "C", "D")}
    oturumlar = []
    for senaryo in _senaryolar():
        recete = senaryo["recete"]()
        bag = KararBaglanti(recete)
        kararlar = []
        for gozlem in senaryo["gozlemler"]:
            kararlar.append(bag.karar(gozlem))
        puan = senaryo["puan"]
        beklenen.append(_beklenen(senaryo["oturum"], puan))
        _tahmin_ekle(tahmin, senaryo["oturum"], kararlar, puan)
        oturumlar.append(
            {
                "session_id": senaryo["oturum"],
                "beklenen": [list(nokta[1]) for nokta in puan],
                "karar": [list(karar["error_codes"]) for karar in kararlar],
                "assembly_state": [[parca["assembly_state"] for parca in karar["parts"]] for karar in kararlar],
                "risk": [karar["risk"] for karar in kararlar],
            }
        )
    mcra = _mcra()
    return {
        "resmi_sonuc": False,
        "sentetik": True,
        "yolo": False,
        "fiziksel_olcum": False,
        "neden": "bellek_recetesi_fiziksel_dogrulama_degildir",
        "deneyler": deneyleri_karsilastir(beklenen, tahmin),
        "oturumlar": oturumlar,
        "mcra": mcra,
    }


def _senaryolar():
    return [
        _oturum("e01_pozitif", _kapi(sira=["washer_1"]), _bos_cift("washer_1"), [("T01", []), ("T02", ["E01"])]),
        _oturum("e01_tek_kare", _kapi(sira=["washer_1"]), [_gozlem("T01", 1000, _durum("washer_1", "BOS"))], [("T01", [])]),
        _oturum("e01_ortulu", _kapi(sira=["washer_1"]), _cift(_durum("washer_1", "UNKNOWN")), [("T01", []), ("T02", [])]),
        _oturum("e01_mil_sirada_yok", _kapi(sira=["washer_1"]), _bos_cift("shaft_1"), [("T01", []), ("T02", [])]),
        _oturum("e02_pozitif", _kapi(olcu=True), _cift(_bosluk(0.8)), [("T01", ["E02"]), ("T02", ["E02"])]),
        _oturum("e02_negatif", _kapi(olcu=True), _cift(_bosluk(0.4)), [("T01", []), ("T02", [])]),
        _oturum("e02_belirsiz", _kapi(olcu=True), _cift(_durum("bearing_1", "UNKNOWN")), [("T01", []), ("T02", [])]),
        _oturum("e01_negatif", _kapi(sira=["washer_1"]), _cift({parca: "VISIBLE" for parca, *_ in PARCALAR}), [("T01", []), ("T02", [])]),
        _oturum("e03_negatif", _kapi(bag=True), _cift({parca: "VISIBLE" for parca, *_ in PARCALAR}), [("T01", []), ("T02", [])]),
        _oturum("e04_negatif", _kapi(kapat=True), [_gozlem("T01", 1000, {parca: "VISIBLE" for parca, *_ in PARCALAR}), _gozlem("T02", 3000, {parca: "VISIBLE" for parca, *_ in PARCALAR}, "CLOSE")], [("T01", []), ("T02", [])]),
        _oturum("e04_belirsiz", _kapi(kapat=True), [_gozlem("T01", 1000, _durum("shaft_1", "UNKNOWN")), _gozlem("T02", 3000, _durum("shaft_1", "UNKNOWN"), "CLOSE")], [("T01", []), ("T02", [])]),
        _oturum("e02_olcusuz", _uretim, _cift(_bosluk(1.8)), [("T01", []), ("T02", [])]),
        _oturum("e02_limit_ici", _kapi(olcu=True), _cift(_bosluk(0.4)), [("T01", []), ("T02", [])]),
        _oturum("e03_pozitif", _kapi(bag=True), _bos_cift("bearing_1", olay="INSTALL"), [("T01", []), ("T02", ["E03"])]),
        _oturum("e03_oncul_belirsiz", _kapi(bag=True), _cift(_durum("bearing_1", "UNKNOWN")), [("T01", []), ("T02", [])]),
        _oturum("e04_pozitif", _kapi(kapat=True), _bos_cift("shaft_1", olay2="CLOSE"), [("T01", []), ("T02", ["E04"])]),
        _oturum("e04_kosulsuz", _uretim, _bos_cift("shaft_1", olay2="CLOSE"), [("T01", []), ("T02", [])]),
        _oturum("yetersiz", _uretim, [_gozlem("T01", 1000, {kimlik: "UNKNOWN" for kimlik, *_ in PARCALAR})], [("T01", [])]),
    ]


def _oturum(ad, recete, gozlemler, puan):
    return {"oturum": ad, "recete": recete, "gozlemler": gozlemler, "puan": puan}


def _uretim():
    return json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))


def _kapi(sira=None, olcu=False, bag=False, kapat=False):
    def uret():
        recete = _uretim()
        recete["recipe_id"] = "mantik-bellek"
        recete["role"] = "representative"
        recete["production_plan_allowed"] = False
        recete["description"] = "Bellek içi mantık kopyası. Fiziksel ölçüm değildir."
        recete["verification"] = {
            "status": "VERIFIED",
            "sequence_verified": sira is not None,
            "dependencies_verified": bag,
            "access_verified": False,
            "install_remove_verified": False,
            "tolerances_measured": olcu,
            "close_preconditions_verified": kapat,
        }
        if sira is not None:
            recete["sequence"] = {"status": "VERIFIED", "part_ids": list(sira)}
        if bag:
            recete["dependencies"] = [{"part_id": "washer_1", "depends_on": ["bearing_1"], "status": "VERIFIED"}]
        if olcu:
            recete["geometry_requirements"][0]["status"] = "MEASURED"
            recete["geometry_requirements"][0]["tolerance_mm"] = 0.5
            recete["geometry_requirements"][0]["comparator"] = "lte"
        if kapat:
            recete["close_preconditions"] = [
                {
                    "action": "CLOSE",
                    "part_id": "cover_1",
                    "region_id": "cover_seat",
                    "required_states": [{"part_id": "shaft_1", "assembly_state": "FULL"}],
                    "status": "VERIFIED",
                }
            ]
        return recete

    return uret


def _mcra():
    recete = json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_mock.json").read_text(encoding="utf-8"))
    recete["verification"]["status"] = "VERIFIED"
    recete["verification"]["sequence_verified"] = True
    recete["sequence"] = {"status": "VERIFIED", "part_ids": ["shaft_1", "bearing_1", "washer_1"]}
    bag = KararBaglanti(recete)
    pul = _durum("washer_1", "BOS")
    pul["circlip_1"] = "UNKNOWN"
    pul["cover_1"] = "UNKNOWN"
    ilk = _gozlem("T01", 1000, pul)
    ikinci = _gozlem("T02", 3000, pul)
    bag.karar(ilk)
    karar = bag.karar(ikinci)
    kurtarma = kurtar(recete, karar, ortam="test", plan_id="plan_mantik")
    ara = _gozlem("T03", 7000, {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}, "RECHECK")
    son = _gozlem("T04", 9000, {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}, "RECHECK")
    sonraki_bag = KararBaglanti(recete)
    sonraki_bag.karar(ara)
    duzeltilmis = sonraki_bag.karar(son)
    kanitli = dogrula_plani(recete, kurtarma.mesaj, [ikinci, son], duzeltilmis, ortam="test")
    kanitsiz = dogrula_plani(recete, kurtarma.mesaj, [ikinci], karar, ortam="test")
    adimlar = [] if kurtarma.mesaj is None else [adim.get("action") for adim in kurtarma.mesaj.get("ordered_actions") or []]
    return {
        "hata_kodlari": list(karar["error_codes"]),
        "plan": None if kurtarma.mesaj is None else kurtarma.mesaj.get("status"),
        "adimlar": adimlar,
        "kanitsiz_sonuc": None if kanitsiz.mesaj is None else kanitsiz.mesaj.get("result"),
        "kanitsiz_neden": kanitsiz.neden,
        "kanitli_neden": kanitli.neden,
        "kanitli_sonuc": None if kanitli.mesaj is None else kanitli.mesaj.get("result"),
        "duzeltilen_durum": [parca["assembly_state"] for parca in duzeltilmis["parts"]],
        "gercek_basari": False if kanitli.mesaj is None else kanitli.gercek_basari,
        "not": "0.5 mm test sabitidir. Fiziksel tolerans değildir.",
        "segman": _segman_plani(),
        "sira": _sira_plani(),
        "konum": _konum_plani(),
    }


def _test_recetesi():
    return json.loads((KOK / "tests" / "fixtures" / "assembly_recipe_test.json").read_text(encoding="utf-8"))


def _segman_plani():
    recete = _test_recetesi()
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    durum["circlip_1"] = "BOS"
    durum["cover_1"] = "BOS"
    return _plan_senaryosu(recete, durum, "segman", "OBSERVE", "OBSERVE")


def _sira_plani():
    recete = _test_recetesi()
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    durum["bearing_1"] = "BOS"
    durum["circlip_1"] = "UNKNOWN"
    durum["cover_1"] = "BOS"
    return _plan_senaryosu(recete, durum, "sira", "INSTALL", "INSTALL")


def _plan_senaryosu(recete, durum, oturum, olay, olay2):
    bag = KararBaglanti(recete)
    bag.karar(_gozlem("T01", 1000, durum, olay, oturum))
    ikinci = _gozlem("T02", 3000, durum, olay2, oturum)
    karar = bag.karar(ikinci)
    kurtarma = kurtar(recete, karar, ortam="test", plan_id="plan_" + oturum)
    duzelmis = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    if durum.get("cover_1") == "BOS":
        duzelmis["cover_1"] = "BOS"
    if durum.get("circlip_1") == "UNKNOWN":
        duzelmis["circlip_1"] = "UNKNOWN"
    gozlemler = [ikinci]
    duzeltme = KararBaglanti(recete)
    zaman = 4000
    for sira_no, adim in enumerate((kurtarma.mesaj or {}).get("ordered_actions") or []):
        eylem = adim.get("action")
        if eylem not in ("REMOVE", "INSTALL"):
            continue
        ara_durum = dict(duzelmis)
        if eylem == "REMOVE" and adim.get("part_id"):
            ara_durum[adim.get("part_id")] = "BOS"
        ara = _gozlem("A" + str(sira_no), zaman, ara_durum, eylem, oturum)
        gozlemler.append(ara)
        zaman += 500
    duzeltme.karar(_gozlem("T03", 8000, duzelmis, "RECHECK", oturum))
    son = _gozlem("T04", 9000, duzelmis, "RECHECK", oturum)
    yeni = duzeltme.karar(son)
    gozlemler.append(son)
    kanitsiz = dogrula_plani(recete, kurtarma.mesaj, [ikinci], karar, ortam="test")
    kanitli = dogrula_plani(recete, kurtarma.mesaj, gozlemler, yeni, ortam="test")
    return {
        "hata_kodlari": list(karar["error_codes"]),
        "plan": None if kurtarma.mesaj is None else kurtarma.mesaj.get("status"),
        "adimlar": [] if kurtarma.mesaj is None else [adim.get("action") + ":" + str(adim.get("part_id") or adim.get("region_id")) for adim in kurtarma.mesaj.get("ordered_actions") or []],
        "kanitsiz": None if kanitsiz.mesaj is None else kanitsiz.mesaj.get("result"),
        "kanitli": None if kanitli.mesaj is None else kanitli.mesaj.get("result"),
        "gercek_basari": False if kanitli.mesaj is None else kanitli.gercek_basari,
    }


def _konum_plani():
    """E02 test sabitiyle. PARTIAL uydurulmaz; ADJUST kenarı PARTIAL ister."""
    recete = _test_recetesi()
    recete["verification"] = {
        "status": "VERIFIED",
        "sequence_verified": False,
        "dependencies_verified": False,
        "access_verified": False,
        "install_remove_verified": False,
        "tolerances_measured": True,
        "close_preconditions_verified": False,
    }
    recete["geometry_requirements"][0]["status"] = "MEASURED"
    recete["geometry_requirements"][0]["tolerance_mm"] = 0.5
    recete["geometry_requirements"][0]["comparator"] = "lte"
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    ilk = _gozlem("T01", 1000, durum)
    gozlem = _gozlem("T02", 3000, durum)
    for kayit in (ilk, gozlem):
        for parca in kayit["parts"]:
            if parca["part_id"] == "bearing_1":
                parca["gap_mm"] = 0.8
    bag = KararBaglanti(recete)
    bag.karar(ilk)
    karar = bag.karar(gozlem)
    kurtarma = kurtar(recete, karar, ortam="test", plan_id="plan_konum")
    kanitsiz = dogrula_plani(recete, kurtarma.mesaj, [gozlem], karar, ortam="test")
    duzeltme = KararBaglanti(recete)
    duzelmis = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    ara = _gozlem("T03", 8000, duzelmis, "RECHECK")
    son = _gozlem("T04", 9000, duzelmis, "RECHECK")
    for kayit in (ara, son):
        for parca in kayit["parts"]:
            if parca["part_id"] == "bearing_1":
                parca["gap_mm"] = 0.4
    duzeltme.karar(ara)
    yeni = duzeltme.karar(son)
    kanitli = dogrula_plani(recete, kurtarma.mesaj, [gozlem, ara, son], yeni, ortam="test")
    return {
        "hata_kodlari": list(karar["error_codes"]),
        "plan": None if kurtarma.mesaj is None else kurtarma.mesaj.get("status"),
        "neden": kurtarma.neden,
        "adimlar": [] if kurtarma.mesaj is None else [adim.get("action") + ":" + str(adim.get("part_id") or adim.get("region_id")) for adim in kurtarma.mesaj.get("ordered_actions") or []],
        "kanitsiz": None if kanitsiz.mesaj is None else kanitsiz.mesaj.get("result"),
        "kanitli": None if kanitli.mesaj is None else kanitli.mesaj.get("result"),
        "bearing": next(parca["assembly_state"] for parca in karar["parts"] if parca["part_id"] == "bearing_1"),
        "gercek_basari": False if kanitli.mesaj is None else kanitli.gercek_basari,
        "not": "0.5 mm test sabitidir. Fiziksel tolerans değildir.",
    }


def _bos_cift(kimlik, olay="OBSERVE", olay2=None):
    durum = _durum(kimlik, "BOS")
    return [
        _gozlem("T01", 1000, durum, olay),
        _gozlem("T02", 3000, durum, olay2 or olay),
    ]


def _cift(durum, olay="OBSERVE", olay2=None):
    return [_gozlem("T01", 1000, durum, olay), _gozlem("T02", 3000, durum, olay2 or olay)]


def _durum(kimlik, hal):
    durum = {parca: "VISIBLE" for parca, *_ in PARCALAR}
    durum[kimlik] = hal
    return durum


def _bosluk(deger):
    durum = {parca: "VISIBLE" for parca, *_ in PARCALAR}
    durum["bearing_1"] = ("GAP", deger)
    return durum


def _gozlem(nokta, zaman, durum, olay="OBSERVE", oturum="mantik"):
    parcalar = []
    for kimlik, sinif, ad, bolge in PARCALAR:
        hal = durum[kimlik]
        if hal == "BOS":
            gorunur, kutu, guven, bosluk = "VISIBLE", None, None, None
        elif isinstance(hal, tuple) and hal[0] == "GAP":
            gorunur, kutu, guven, bosluk = "VISIBLE", [10, 10, 20, 20], 0.9, hal[1]
        elif hal == "VISIBLE":
            gorunur, kutu, guven, bosluk = "VISIBLE", [10, 10, 20, 20], 0.9, None
        else:
            gorunur, kutu, guven, bosluk = hal, None, None, None
        parcalar.append(
            {
                "part_id": kimlik,
                "region_id": bolge,
                "class_id": sinif,
                "class_name": ad,
                "bbox": kutu,
                "confidence": guven,
                "visibility": gorunur,
                "gap_mm": bosluk,
                "evidence_id": "ev_{0}_{1}".format(oturum, kimlik),
            }
        )
    return {
        "schema_version": "1.3.0",
        "session_id": oturum,
        "decision_point_id": nokta,
        "frame_id": "frame_{0}".format(nokta),
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": olay,
        "image": {"width": 64, "height": 64},
        "parts": parcalar,
    }


def _beklenen(oturum, puan):
    return {
        "role": "evaluation_only",
        "session_id": oturum,
        "decision_points": [
            {"decision_point_id": nokta, "frame_id": "frame_{0}".format(nokta), "timestamp_ms": 1000 if nokta == "T01" else 3000, "error_codes": list(kodlar)}
            for nokta, kodlar in puan
        ],
    }


def _tahmin_ekle(tahmin, oturum, kararlar, puan):
    izin = {"A": {"E01"}, "B": {"E01", "E02"}, "C": None, "D": None}
    uretici = {"A": "yolo", "B": "yolo_opencv", "C": "decision_engine", "D": "decision_engine"}
    for ad in tahmin:
        noktalar = []
        for karar, (nokta, _kodlar) in zip(kararlar, puan):
            kodlar = list(karar["error_codes"])
            if izin[ad] is not None:
                kodlar = [kod for kod in kodlar if kod in izin[ad]]
            noktalar.append({"decision_point_id": nokta, "error_codes": kodlar})
        tahmin[ad].append({"session_id": oturum, "experiment": ad, "producer": uretici[ad], "decision_points": noktalar})


def main():
    rapor = calistir()
    hedef = KOK / "cikti" / "mantik-micro.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ozet = {ad: {"tp": rapor["deneyler"][ad]["tp"], "fp": rapor["deneyler"][ad]["fp"], "fn": rapor["deneyler"][ad]["fn"], "micro_f1": rapor["deneyler"][ad]["micro_f1"]} for ad in rapor["deneyler"]}
    print(json.dumps({"resmi_sonuc": False, "deneyler": ozet, "mcra": rapor["mcra"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
