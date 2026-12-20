"""Kontrollü test reçetesi. Diske VERIFIED üretim dosyası yazılmaz.

0.5 mm yalnız bellek içi test sabitidir. Fiziksel tolerans değildir.
"""

import copy
import json
from pathlib import Path


KOK = Path(__file__).resolve().parents[2]
TEST_YOLU = KOK / "tests" / "fixtures" / "assembly_recipe_test.json"
TEST_TOLERANS_MM = 0.5


def test_recetesi():
    return json.loads(TEST_YOLU.read_text(encoding="utf-8"))


def kontrollu_kapi(*, olcu=False, kapat=False, sira=True, bag=True):
    """Temsilî test reçetesinin bellek kopyası. Şema dosyasına yazılmaz."""
    recete = copy.deepcopy(test_recetesi())
    recete["recipe_id"] = "kontrollu-test-kapisi"
    recete["description"] = (
        "Bellek içi kontrollü test kapısı. Fiziksel ölçüm ve üretim reçetesi değildir."
    )
    recete["verification"] = {
        "status": "VERIFIED",
        "sequence_verified": sira,
        "dependencies_verified": bag,
        "access_verified": False,
        "install_remove_verified": False,
        "tolerances_measured": olcu,
        "close_preconditions_verified": kapat,
    }
    if sira:
        recete["sequence"]["status"] = "VERIFIED"
    if bag:
        for kayit in recete["dependencies"]:
            kayit["status"] = "VERIFIED"
    if olcu:
        recete["geometry_requirements"][0]["status"] = "MEASURED"
        recete["geometry_requirements"][0]["tolerance_mm"] = TEST_TOLERANS_MM
        recete["geometry_requirements"][0]["comparator"] = "lte"
    if kapat:
        for kayit in recete["close_preconditions"]:
            kayit["status"] = "VERIFIED"
    return recete
