"""Sentetik montaj oturumları. Resmî skor değildir.

Beklenen hata kodu senaryo tanımından yazılır. Model tahmini ve karar
motoru çıktısı bu kümeye kopyalanmaz. Kamera kaydı yoktur.
"""

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import KararBaglanti
from core.contracts import mesaj_dogrula
from evaluation.experiment_runner import deneyleri_karsilastir
from evaluation.test_recetesi import kontrollu_kapi, test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


KOK = Path(__file__).resolve().parents[2]
SENTETIK = KOK / "sentetik-montaj"
PARCALAR = (
    ("shaft_1", 0, "shaft", "shaft_seat"),
    ("bearing_1", 1, "bearing", "bearing_seat"),
    ("washer_1", 2, "washer", "washer_seat"),
    ("circlip_1", 3, "circlip", "circlip_seat"),
    ("cover_1", 4, "cover", "cover_seat"),
)
HEPSI = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}


def senaryolar():
    """Sözleşme etiketleri. İlk kare tek başına eksiklik doğrulamaz.

    E01 yalnız ikinci görünür boş kayıtta pul ve segman için beklenir.
    Mil, rulman ve kapak bu sözleşmenin E01 örneği değildir.
    E02 ölçülmüş tolerans ister. E04 doğrulanmış kapatma koşulu ister.
    """
    return [
        _cift("session_dogru", "Doğru montaj", "OBSERVE", HEPSI, []),
        _cift("session_eksik_mil", "Eksik mil", "OBSERVE", _bos("shaft_1"), []),
        _cift("session_eksik_rulman", "Eksik rulman", "OBSERVE", _bos("bearing_1"), []),
        _cift("session_eksik_pul", "Eksik pul", "OBSERVE", _bos("washer_1"), ["E01"]),
        _cift("session_eksik_segman", "Eksik segman", "OBSERVE", _bos("circlip_1"), ["E01"]),
        _cift("session_eksik_kapak", "Eksik kapak", "OBSERVE", _bos("cover_1"), []),
        _cift("session_yanlis_konum", "Yanlış parça konumu", "OBSERVE", HEPSI, []),
        _cift("session_yanlis_sira", "Yanlış montaj sırası", "INSTALL", _sira_bozuk(), ["E03"]),
        _tek("session_yetersiz", "Yetersiz görüntü kanıtı", "OBSERVE", {kimlik: "UNKNOWN" for kimlik, *_ in PARCALAR}, []),
        {
            "oturum": "session_duzeltme",
            "ad": "Hatalı montaj sonrası düzeltme ve yeniden doğrulama",
            "noktalar": [
                _nokta("T01", 1000, "OBSERVE", "frame_001", _bos("washer_1"), []),
                _nokta("T02", 3000, "OBSERVE", "frame_002", _bos("washer_1"), ["E01"]),
                _nokta("T03", 7000, "RECHECK", "frame_003", HEPSI, []),
                _nokta("T04", 9000, "RECHECK", "frame_004", HEPSI, []),
            ],
        },
    ]


def ek_senaryolar():
    """On oturumun dışında kalan sözleşme senaryoları. Etiket motordan yazılmaz."""
    ortulu = dict(HEPSI)
    ortulu["washer_1"] = "OCCLUDED"
    return [
        _cift("session_ortulu", "Örtülmüş parça", "OBSERVE", ortulu, []),
        {
            "oturum": "session_tolerans",
            "ad": "Tolerans dışı boşluk",
            "recete": "olcu",
            "noktalar": [
                _nokta("T01", 1000, "OBSERVE", "frame_001", HEPSI, ["E02"], gap=0.8),
                _nokta("T02", 3000, "OBSERVE", "frame_002", HEPSI, ["E02"], gap=0.8),
            ],
        },
        {
            "oturum": "session_erken_kapatma",
            "ad": "Erken kapatma",
            "recete": "kapat",
            "noktalar": [
                _nokta("T01", 1000, "OBSERVE", "frame_001", _mil_yok_kapak_var(), []),
                _nokta("T02", 3000, "CLOSE", "frame_002", _mil_yok_kapak_var(), ["E03", "E04"]),
            ],
        },
        {
            "oturum": "session_duzeltme_basarisiz",
            "ad": "Düzeltme sonrası başarısız kontrol",
            "noktalar": [
                _nokta("T01", 1000, "OBSERVE", "frame_001", _bos("washer_1"), []),
                _nokta("T02", 3000, "OBSERVE", "frame_002", _bos("washer_1"), ["E01"]),
                _nokta("T03", 7000, "RECHECK", "frame_003", _bos("washer_1"), []),
                _nokta("T04", 9000, "RECHECK", "frame_004", _bos("washer_1"), ["E01"]),
            ],
        },
    ]


def olustur(kok=None):
    kok = Path(kok) if kok else SENTETIK
    if kok.exists():
        _temizle(kok)
    kok.mkdir(parents=True)
    oturumlar = []
    for senaryo in senaryolar():
        oturumlar.append(senaryo["oturum"])
        _oturum_yaz(kok / senaryo["oturum"], senaryo)
    (kok / "manifest.json").write_text(
        json.dumps(
            {
                "role": "synthetic_session",
                "physical_data_collected": False,
                "camera": False,
                "resmi_skor": False,
                "sessions": oturumlar,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (kok / "OKU.txt").write_text(_oku(), encoding="utf-8")
    return kok


def olc(kok=None, recete=None):
    """A–D karşılaştırması. sonuc.json yazılmaz."""
    kok = Path(kok) if kok else SENTETIK
    if not (kok / "manifest.json").is_file():
        olustur(kok)
    manifest = json.loads((kok / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("role") != "synthetic_session" or manifest.get("physical_data_collected") is not False:
        raise ValueError("sentetik_degil")
    if recete is None:
        recete = test_recetesi()
    beklenen = []
    tahmin = {ad: [] for ad in ("A", "B", "C", "D")}
    oturum_rapor = []
    for ad in manifest["sessions"]:
        kayit = json.loads((kok / ad / "expected.json").read_text(encoding="utf-8"))
        beklenen.append(kayit)
        gozlemler = _gozlemleri_oku(kok / ad / "observations")
        kararlar = _kararlar(recete, gozlemler)
        _tahmin_ekle(tahmin, ad, kayit, kararlar)
        ozet = _oturum_ozet(recete, ad, kayit, gozlemler, kararlar)
        ozet["eslesme"] = ozet["beklenen"] == ozet["karar"]
        ozet["neden"] = "etiket_ile_karar_ayni" if ozet["eslesme"] else "etiket_ile_karar_ayri"
        if ozet["dogrulama_sonuc"] == "SUCCESS" and ozet["gercek_basari"] is False:
            ozet["neden"] = "sentetik_dogrulama_gercek_basari_degil"
        oturum_rapor.append(ozet)
    deneyler = deneyleri_karsilastir(beklenen, tahmin)
    return {
        "resmi_sonuc": False,
        "sentetik": True,
        "kamera": False,
        "physical_data_collected": False,
        "neden": "sentetik_oturum_resmi_skor_degildir",
        "deneyler": deneyler,
        "oturumlar": oturum_rapor,
    }


def _tek(oturum, ad, olay, gorunen, kodlar):
    return {"oturum": oturum, "ad": ad, "noktalar": [_nokta("T01", 1000, olay, "frame_001", gorunen, kodlar)]}


def _cift(oturum, ad, olay, gorunen, kodlar):
    return {
        "oturum": oturum,
        "ad": ad,
        "noktalar": [
            _nokta("T01", 1000, olay, "frame_001", gorunen, []),
            _nokta("T02", 3000, olay, "frame_002", gorunen, kodlar),
        ],
    }


def _nokta(kimlik, zaman, olay, kare, gorunen, kodlar, gap=None):
    return {
        "decision_point_id": kimlik,
        "timestamp_ms": zaman,
        "event_type": olay,
        "frame_id": kare,
        "gorunen": dict(gorunen),
        "beklenen": list(kodlar),
        "gap_mm": gap,
    }


def _bos(kimlik):
    """Eksik parçadan sonraki parçalar görünür sayılmaz. Sıra ihlali iddiası değildir."""
    sira = [parca for parca, *_ in PARCALAR]
    indeks = sira.index(kimlik)
    durum = {}
    for yer, parca in enumerate(sira):
        if parca == kimlik:
            durum[parca] = "BOS"
        elif yer > indeks:
            durum[parca] = "UNKNOWN"
        else:
            durum[parca] = "VISIBLE"
    return durum


def _mil_yok_kapak_var():
    durum = dict(HEPSI)
    durum["shaft_1"] = "BOS"
    return durum


def _sira_bozuk():
    durum = dict(HEPSI)
    durum["bearing_1"] = "BOS"
    return durum


def _oturum_yaz(klasor, senaryo):
    (klasor / "frames").mkdir(parents=True)
    (klasor / "observations").mkdir()
    noktalar = []
    for nokta in senaryo["noktalar"]:
        _kare_yaz(klasor / "frames" / (nokta["frame_id"] + ".png"))
        gozlem = _gozlem(senaryo["oturum"], nokta)
        mesaj_dogrula("observation", gozlem)
        (klasor / "observations" / (nokta["decision_point_id"] + ".json")).write_text(
            json.dumps(gozlem, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        noktalar.append(
            {
                "decision_point_id": nokta["decision_point_id"],
                "frame_id": nokta["frame_id"],
                "timestamp_ms": nokta["timestamp_ms"],
                "error_codes": list(nokta["beklenen"]),
            }
        )
    (klasor / "expected.json").write_text(
        json.dumps(
            {
                "role": "evaluation_only",
                "session_id": senaryo["oturum"],
                "decision_points": noktalar,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (klasor / "manifest.json").write_text(
        json.dumps(
            {
                "role": "synthetic_session",
                "session_id": senaryo["oturum"],
                "physical_data_collected": False,
                "camera": False,
                "resmi_skor": False,
                "frames": [nokta["frame_id"] + ".png" for nokta in senaryo["noktalar"]],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _gozlem(oturum, nokta):
    return {
        "schema_version": "1.3.0",
        "session_id": oturum,
        "decision_point_id": nokta["decision_point_id"],
        "frame_id": nokta["frame_id"],
        "timestamp_ms": nokta["timestamp_ms"],
        "source": "representative",
        "event_type": nokta["event_type"],
        "image": {"width": 64, "height": 64, "path": "frames/{0}.png".format(nokta["frame_id"])},
        "parts": [_parca(oturum, nokta, *kayit) for kayit in PARCALAR],
    }


def _parca(oturum, nokta, kimlik, sinif, ad, bolge):
    gorunen = nokta["gorunen"][kimlik]
    if gorunen == "BOS":
        gorunen = "VISIBLE"
        kutu = None
    else:
        kutu = [10, 10, 20, 20] if gorunen == "VISIBLE" else None
    return {
        "part_id": kimlik,
        "region_id": bolge,
        "class_id": sinif,
        "class_name": ad,
        "bbox": kutu,
        "confidence": 0.9 if kutu else None,
        "visibility": gorunen,
        "gap_mm": nokta.get("gap_mm") if kimlik == "bearing_1" else None,
        "evidence_id": "ev_{0}_{1}_{2}".format(oturum, nokta["decision_point_id"], kimlik),
    }


def _kare_yaz(yol):
    from goruntu import png_yaz

    png_yaz(yol, [[48 for _ in range(64)] for _ in range(64)])


def _gozlemleri_oku(klasor):
    kayitlar = []
    for yol in sorted(klasor.glob("*.json")):
        kayit = json.loads(yol.read_text(encoding="utf-8"))
        if "error_codes" in kayit or kayit.get("role") == "evaluation_only":
            raise ValueError("gozlem_sizinti")
        kayitlar.append(mesaj_dogrula("observation", kayit))
    kayitlar.sort(key=lambda kayit: kayit["timestamp_ms"])
    return kayitlar


def _kararlar(recete, gozlemler):
    bag = KararBaglanti(recete)
    return [bag.karar(gozlem) for gozlem in gozlemler]


def _tahmin_ekle(tahmin, oturum, beklenen, kararlar):
    noktalar = {ad: [] for ad in tahmin}
    for karar in kararlar:
        kodlar = list(karar["error_codes"])
        for ad, izinli in (("A", {"E01"}), ("B", {"E01", "E02"}), ("C", None), ("D", None)):
            secilen = kodlar if izinli is None else [kod for kod in kodlar if kod in izinli]
            noktalar[ad].append({"decision_point_id": karar["decision_point_id"], "error_codes": secilen})
    uretici = {"A": "yolo", "B": "yolo_opencv", "C": "decision_engine", "D": "decision_engine"}
    for ad in tahmin:
        tahmin[ad].append(
            {
                "session_id": oturum,
                "experiment": ad,
                "producer": uretici[ad],
                "decision_points": noktalar[ad],
            }
        )
    if beklenen["session_id"] != oturum:
        raise ValueError("oturum")


def _oturum_ozet(recete, ad, beklenen, gozlemler, kararlar):
    kurtarma = None
    dogrulama = None
    ilk_hata = next((karar for karar in kararlar if karar.get("error_codes")), None)
    son_hata = next((karar for karar in reversed(kararlar) if karar.get("error_codes")), None)
    if son_hata is not None:
        kurtarma = kurtar(recete, son_hata, ortam="test", plan_id="plan_sentetik")
    if ilk_hata is not None and gozlemler[-1]["event_type"] == "RECHECK":
        ilk_plan = kurtar(recete, ilk_hata, ortam="test", plan_id="plan_sentetik")
        dogrulama = dogrula_plani(recete, ilk_plan.mesaj, gozlemler, kararlar[-1], ortam="test")
    return {
        "session_id": ad,
        "beklenen": [list(nokta["error_codes"]) for nokta in beklenen["decision_points"]],
        "karar": [list(karar["error_codes"]) for karar in kararlar],
        "risk": [karar["risk"] for karar in kararlar],
        "assembly_state": [[parca["assembly_state"] for parca in karar["parts"]] for karar in kararlar],
        "kurtarma_neden": None if kurtarma is None else kurtarma.neden,
        "kurtarma_durum": None if kurtarma is None or kurtarma.mesaj is None else kurtarma.mesaj.get("status"),
        "kurtarma_adimlar": []
        if kurtarma is None or kurtarma.mesaj is None
        else [adim.get("action") + ":" + str(adim.get("part_id") or adim.get("region_id")) for adim in kurtarma.mesaj.get("ordered_actions") or []],
        "dogrulama_neden": None if dogrulama is None else dogrulama.neden,
        "dogrulama_sonuc": None if dogrulama is None or dogrulama.mesaj is None else dogrulama.mesaj.get("result"),
        "gercek_basari": False if dogrulama is None else dogrulama.gercek_basari,
    }


def olc_ek():
    """Ek senaryolar. Resmî skor değildir. Etiket senaryo sözleşmesindendir."""
    raporlar = []
    for senaryo in ek_senaryolar():
        if senaryo.get("recete") == "olcu":
            recete = kontrollu_kapi(olcu=True)
        elif senaryo.get("recete") == "kapat":
            recete = kontrollu_kapi(kapat=True)
        else:
            recete = test_recetesi()
        gozlemler = [_gozlem(senaryo["oturum"], nokta) for nokta in senaryo["noktalar"]]
        kararlar = _kararlar(recete, gozlemler)
        beklenen = {
            "session_id": senaryo["oturum"],
            "decision_points": [
                {"error_codes": list(nokta["beklenen"])} for nokta in senaryo["noktalar"]
            ],
        }
        raporlar.append(_oturum_ozet(recete, senaryo["oturum"], beklenen, gozlemler, kararlar))
        raporlar[-1]["ad"] = senaryo["ad"]
        raporlar[-1]["eslesme"] = raporlar[-1]["beklenen"] == raporlar[-1]["karar"]
    return raporlar


def _oku():
    return "\n".join(
        [
            "Sentetik montaj oturumları. Kamera kaydı değildir.",
            "expected.json senaryo sözleşmesinden yazılır. Model çıktısından üretilmez.",
            "physical_data_collected false olduğu için resmî Micro F1 yazılmaz.",
            "İlk kare tek başına E01 değildir. İkinci görünür boş kayıt pul ve segman için E01 etiketidir.",
            "Eksik mil, eksik rulman ve eksik kapak sözleşme örneğinde E01 değildir.",
            "Yanlış konum, ölçülmemiş boşluk olduğu için E02 değildir.",
            "Yanlış sıra E03 etiketidir. Temsilî reçetenin bağımlılığı VERIFIED değildir.",
            "Yetersiz görüntü boş hata kümesidir.",
            "",
        ]
    )


def _temizle(kok):
    for yol in sorted(kok.rglob("*"), reverse=True):
        if yol.is_file():
            yol.unlink()
        elif yol.is_dir():
            yol.rmdir()
    if kok.exists():
        kok.rmdir()


def main():
    olustur()
    rapor = olc()
    rapor["ek_senaryolar"] = olc_ek()
    uretim = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    uretim_rapor = olc(recete=uretim)
    rapor["uretim_recetesi_C"] = {
        "tp": uretim_rapor["deneyler"]["C"]["tp"],
        "fp": uretim_rapor["deneyler"]["C"]["fp"],
        "fn": uretim_rapor["deneyler"]["C"]["fn"],
        "micro_f1": uretim_rapor["deneyler"]["C"]["micro_f1"],
        "neden": "uretim_recetesinde_sira_ve_bagimlilik_bos",
    }
    hedef = KOK / "cikti" / "sentetik-micro.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"resmi_sonuc": False, "deneyler": {ad: {"tp": rapor["deneyler"][ad]["tp"], "fp": rapor["deneyler"][ad]["fp"], "fn": rapor["deneyler"][ad]["fn"], "micro_f1": rapor["deneyler"][ad]["micro_f1"]} for ad in rapor["deneyler"]}, "uretim_C": rapor["uretim_recetesi_C"], "ek": [{"oturum": k["session_id"], "eslesme": k["eslesme"], "karar": k["karar"]} for k in rapor["ek_senaryolar"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
