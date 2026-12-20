"""Mekanik montaj reçetesi. DAMA, ADG ve MCRA araması yoktur.

Çalıştırma, takım klasöründen:

    py -3 tests/test_assembly_recipe.py

Temsilî reçete yazılım testidir. Üretim planına ve resmî skora girmez.
"""

import copy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

KOK = Path(__file__).resolve().parents[1]
SEMA_YOLU = KOK / "schemas" / "assembly_recipe.schema.json"
GERCEK_YOLU = KOK / "configs" / "assembly_recipe.json"
TEMSIL_YOLU = KOK / "tests" / "fixtures" / "assembly_recipe_mock.json"
SINIF_YOLU = KOK / "configs" / "class_mapping.json"

DOGRULAMA_BAYRAKLARI = (
    "sequence_verified",
    "dependencies_verified",
    "access_verified",
    "install_remove_verified",
    "tolerances_measured",
    "close_preconditions_verified",
)


def yukle(yol):
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def sema():
    return yukle(SEMA_YOLU)


def gercek():
    return yukle(GERCEK_YOLU)


def temsil():
    return yukle(TEMSIL_YOLU)


def dogrula(veri):
    Draft202012Validator(sema()).validate(veri)


def reddeder(veri):
    try:
        dogrula(veri)
    except ValidationError:
        return
    raise AssertionError("geçersiz reçete kabul edildi")


def parca_kimlikleri(recete):
    return {parca["part_id"] for parca in recete["parts"]}


def bolge_kimlikleri(recete):
    return {bolge["region_id"] for bolge in recete["regions"]}


def dongu_var(kenarlar):
    komsu = {}
    for once, sonra in kenarlar:
        komsu.setdefault(once, []).append(sonra)
    durum = {}

    def yuru(dugum):
        durum[dugum] = 1
        for komsu_dugum in komsu.get(dugum, []):
            renk = durum.get(komsu_dugum, 0)
            if renk == 1 or (renk == 0 and yuru(komsu_dugum)):
                return True
        durum[dugum] = 2
        return False

    for dugum in list(komsu):
        if durum.get(dugum, 0) == 0 and yuru(dugum):
            return True
    return False


def recete_hatalari(recete):
    hatalar = []
    kimlikler = [parca["part_id"] for parca in recete["parts"]]
    if len(kimlikler) != len(set(kimlikler)):
        hatalar.append("tekrarlı parça kimliği")
    parcalar = set(kimlikler)
    bolgeler = []
    for bolge in recete["regions"]:
        if bolge["region_id"] in bolgeler:
            hatalar.append("tekrarlı bölge kimliği")
        bolgeler.append(bolge["region_id"])
        for parca_id in bolge["part_ids"]:
            if parca_id not in parcalar:
                hatalar.append(f"tanımsız parça: {parca_id}")
    bolge_kumesi = set(bolgeler)
    bolgedeki = {}
    for bolge in recete["regions"]:
        for parca_id in bolge["part_ids"]:
            bolgedeki.setdefault(parca_id, set()).add(bolge["region_id"])
    for parca in recete["parts"]:
        if parca["region_id"] not in bolge_kumesi:
            hatalar.append(f"tanımsız bölge: {parca['region_id']}")
        elif parca["region_id"] not in bolgedeki.get(parca["part_id"], set()):
            hatalar.append(f"bölge eşleşmedi: {parca['part_id']}")

    kenarlar = []
    for bag in recete["dependencies"]:
        if bag["part_id"] not in parcalar:
            hatalar.append(f"tanımsız parça: {bag['part_id']}")
        for once in bag["depends_on"]:
            if once not in parcalar:
                hatalar.append(f"tanımsız parça: {once}")
            if once == bag["part_id"]:
                hatalar.append("parça kendisine bağlı")
            kenarlar.append((once, bag["part_id"]))
    if dongu_var(kenarlar):
        hatalar.append("döngüsel bağımlılık")

    siradaki = recete["sequence"]["part_ids"]
    if len(siradaki) != len(set(siradaki)):
        hatalar.append("tekrarlı sıra")
    for parca_id in siradaki:
        if parca_id not in parcalar:
            hatalar.append(f"tanımsız parça: {parca_id}")
    if recete["sequence"]["status"] in ("REPRESENTATIVE", "VERIFIED"):
        if set(siradaki) != parcalar:
            hatalar.append("sıra parçaların tamamını kapsamıyor")

    def parca_varsa(parca_id, yer):
        if parca_id not in parcalar:
            hatalar.append(f"tanımsız parça: {parca_id} ({yer})")

    def bolge_varsa(bolge_id, yer):
        if bolge_id not in bolge_kumesi:
            hatalar.append(f"tanımsız bölge: {bolge_id} ({yer})")

    for kisit in recete["access_constraints"]:
        bolge_varsa(kisit["region_id"], "erişim")
        parca_varsa(kisit["blocked_by_part_id"], "erişim")
    for islem in recete["operations"]:
        if "part_id" in islem:
            parca_varsa(islem["part_id"], "işlem")
        if "region_id" in islem:
            bolge_varsa(islem["region_id"], "işlem")
        for kosul in islem["preconditions"]:
            parca_varsa(kosul["part_id"], "işlem ön koşulu")
    for kapatma in recete["close_preconditions"]:
        parca_varsa(kapatma["part_id"], "kapatma")
        bolge_varsa(kapatma["region_id"], "kapatma")
        for kosul in kapatma["required_states"]:
            parca_varsa(kosul["part_id"], "kapatma ön koşulu")
    for olcu in recete["geometry_requirements"]:
        parca_varsa(olcu["part_id"], "ölçü")
        bolge_varsa(olcu["region_id"], "ölçü")
    return hatalar


def uretim_plani_engeli(recete):
    """Eksik fiziksel bilgiyle üretim planını kapatan kapı. Arama algoritması değildir."""
    engel = []
    dogrulama = recete["verification"]
    if recete["role"] != "production":
        engel.append("temsilî reçete üretim planına giremez")
    if dogrulama["status"] != "VERIFIED":
        engel.append("doğrulanmamış reçete üretim planına giremez")
    if recete["production_plan_allowed"] is not True:
        engel.append("üretim planı kapalı")
    if not all(dogrulama[bayrak] for bayrak in DOGRULAMA_BAYRAKLARI):
        engel.append("fiziksel doğrulama eksik")
    if any(olcu["tolerance_mm"] is None for olcu in recete["geometry_requirements"]):
        engel.append("ölçülmemiş tolerans")
    if recete["sequence"]["status"] != "VERIFIED" or not recete["sequence"]["part_ids"]:
        engel.append("sıra doğrulanmadı")
    if not recete["dependencies"] or any(
        bag["status"] != "VERIFIED" for bag in recete["dependencies"]
    ):
        engel.append("bağımlılık doğrulanmadı")
    if not recete["access_constraints"] or any(
        kisit["status"] != "VERIFIED" for kisit in recete["access_constraints"]
    ):
        engel.append("erişim doğrulanmadı")
    if not recete["operations"] or any(
        islem["status"] != "VERIFIED" for islem in recete["operations"]
    ):
        engel.append("işlem doğrulanmadı")
    if not recete["close_preconditions"] or any(
        kosul["status"] != "VERIFIED" for kosul in recete["close_preconditions"]
    ):
        engel.append("kapatma koşulu doğrulanmadı")
    return engel


def uretimde_kullanilabilir(recete):
    return not uretim_plani_engeli(recete) and not recete_hatalari(recete)


def _durumlari_yukselt(kayitlar):
    for kayit in kayitlar:
        kayit["status"] = "VERIFIED"


def sentetik_dogrulanmis(tolerans_mm):
    """Yalnız bellek içi kapı denemesidir. Diske yazılmaz ve ölçülmüş limit değildir."""
    recete = copy.deepcopy(temsil())
    recete["role"] = "production"
    recete["recipe_id"] = "sentetik-kapi"
    recete["description"] = "Bellek içi kapı denemesi. Ölçülmüş mekanik limit değildir."
    recete["production_plan_allowed"] = True
    recete["verification"]["status"] = "VERIFIED"
    for bayrak in DOGRULAMA_BAYRAKLARI:
        recete["verification"][bayrak] = True
    recete["sequence"]["status"] = "VERIFIED"
    _durumlari_yukselt(recete["dependencies"])
    _durumlari_yukselt(recete["access_constraints"])
    _durumlari_yukselt(recete["operations"])
    _durumlari_yukselt(recete["close_preconditions"])
    olcu = recete["geometry_requirements"][0]
    if tolerans_mm is None:
        olcu["tolerance_mm"] = None
        olcu["comparator"] = None
        olcu["status"] = "UNMEASURED"
    else:
        olcu["tolerance_mm"] = tolerans_mm
        olcu["comparator"] = "lte"
        olcu["status"] = "MEASURED"
    return recete


def sema_uyumu():
    Draft202012Validator.check_schema(sema())
    for recete in (gercek(), temsil()):
        dogrula(recete)
        assert recete_hatalari(recete) == []


def kimlikler_benzersiz():
    for recete in (gercek(), temsil()):
        kimlikler = [parca["part_id"] for parca in recete["parts"]]
        assert len(kimlikler) == len(set(kimlikler))
    bozuk = copy.deepcopy(temsil())
    bozuk["parts"].append(copy.deepcopy(bozuk["parts"][0]))
    assert "tekrarlı parça kimliği" in recete_hatalari(bozuk)


def sinif_eslesmesi():
    esleme = {
        sinif["class_name"]: sinif["class_id"]
        for sinif in yukle(SINIF_YOLU)["classes"]
    }
    assert set(esleme) == {"shaft", "bearing", "washer", "circlip", "cover"}
    for recete in (gercek(), temsil()):
        for parca in recete["parts"]:
            assert esleme[parca["class_name"]] == parca["class_id"]
    bozuk = copy.deepcopy(gercek())
    bozuk["parts"][0]["class_id"] = 1
    reddeder(bozuk)


def tanimsiz_referans_reddedilir():
    bozuk = copy.deepcopy(temsil())
    bozuk["dependencies"][0]["depends_on"] = ["yok_1"]
    assert any(hata.startswith("tanımsız parça: yok_1") for hata in recete_hatalari(bozuk))
    bozuk = copy.deepcopy(temsil())
    bozuk["operations"][0]["preconditions"] = [
        {"part_id": "yok_2", "assembly_state": "FULL"}
    ]
    assert any("yok_2" in hata for hata in recete_hatalari(bozuk))


def dongusel_bagimlilik_reddedilir():
    bozuk = copy.deepcopy(temsil())
    bozuk["dependencies"].append(
        {
            "part_id": "shaft_1",
            "depends_on": ["bearing_1"],
            "status": "REPRESENTATIVE",
        }
    )
    assert "döngüsel bağımlılık" in recete_hatalari(bozuk)
    bozuk = copy.deepcopy(temsil())
    bozuk["dependencies"][0]["depends_on"] = ["bearing_1"]
    assert "parça kendisine bağlı" in recete_hatalari(bozuk)


def gecersiz_islem_reddedilir():
    bozuk = copy.deepcopy(temsil())
    bozuk["operations"][0]["action"] = "PAINT"
    reddeder(bozuk)


def negatif_tolerans_reddedilir():
    bozuk = copy.deepcopy(gercek())
    bozuk["geometry_requirements"][0]["tolerance_mm"] = -0.2
    bozuk["geometry_requirements"][0]["comparator"] = "lte"
    bozuk["geometry_requirements"][0]["status"] = "MEASURED"
    reddeder(bozuk)


def olculmemis_tolerans_null_kalir():
    for recete in (gercek(), temsil()):
        for olcu in recete["geometry_requirements"]:
            assert olcu["tolerance_mm"] is None
            assert olcu["comparator"] is None
            assert olcu["status"] == "UNMEASURED"
        dogrula(recete)
    yarim = copy.deepcopy(gercek())
    yarim["geometry_requirements"][0]["comparator"] = "lte"
    reddeder(yarim)


def bolgeler_dogrulanir():
    for recete in (gercek(), temsil()):
        assert recete_hatalari(recete) == []
        assert "shaft_seat" in bolge_kimlikleri(recete)
    bozuk = copy.deepcopy(gercek())
    bozuk["parts"][0]["region_id"] = "olmayan_yuva"
    assert any(hata.startswith("tanımsız bölge: olmayan_yuva") for hata in recete_hatalari(bozuk))
    bozuk = copy.deepcopy(gercek())
    bozuk["regions"][0]["part_ids"] = ["yok_1"]
    assert any("yok_1" in hata for hata in recete_hatalari(bozuk))


def gecersiz_hedef_durum_reddedilir():
    for durum in ("PARTIAL", "UNKNOWN", "OK"):
        bozuk = copy.deepcopy(gercek())
        bozuk["parts"][1]["valid_target_states"] = [durum]
        reddeder(bozuk)


def gercek_ve_temsili_ayri():
    uretim = gercek()
    ornek = temsil()
    assert GERCEK_YOLU != TEMSIL_YOLU
    assert uretim["role"] == "production"
    assert ornek["role"] == "representative"
    assert uretim["recipe_id"] != ornek["recipe_id"]
    assert uretim["dependencies"] == []
    assert uretim["sequence"]["part_ids"] == []
    assert uretim["operations"] == []
    assert uretim["access_constraints"] == []
    assert uretim["close_preconditions"] == []
    assert ornek["dependencies"]
    assert ornek["sequence"]["status"] == "REPRESENTATIVE"
    assert ornek["verification"]["status"] == "UNVERIFIED"
    assert not uretimde_kullanilabilir(uretim)
    assert not uretimde_kullanilabilir(ornek)


def dogrulanmamis_uretimde_engellenir():
    assert "doğrulanmamış reçete üretim planına giremez" in uretim_plani_engeli(gercek())
    assert "temsilî reçete üretim planına giremez" in uretim_plani_engeli(temsil())
    acik = copy.deepcopy(gercek())
    acik["production_plan_allowed"] = True
    reddeder(acik)
    eksik_olcu = sentetik_dogrulanmis(None)
    dogrula(eksik_olcu)
    assert "ölçülmemiş tolerans" in uretim_plani_engeli(eksik_olcu)
    assert not uretimde_kullanilabilir(eksik_olcu)
    kapali = sentetik_dogrulanmis(1)
    dogrula(kapali)
    assert uretim_plani_engeli(kapali) == []
    assert uretimde_kullanilabilir(kapali)
    assert kapali["recipe_id"] not in (gercek()["recipe_id"], temsil()["recipe_id"])
    for recete in (gercek(), temsil()):
        assert all(olcu["tolerance_mm"] is None for olcu in recete["geometry_requirements"])


def main():
    sema_uyumu()
    kimlikler_benzersiz()
    sinif_eslesmesi()
    tanimsiz_referans_reddedilir()
    dongusel_bagimlilik_reddedilir()
    gecersiz_islem_reddedilir()
    negatif_tolerans_reddedilir()
    olculmemis_tolerans_null_kalir()
    bolgeler_dogrulanir()
    gecersiz_hedef_durum_reddedilir()
    gercek_ve_temsili_ayri()
    dogrulanmamis_uretimde_engellenir()
    print("montaj recetesi testleri gecti")


if __name__ == "__main__":
    main()
