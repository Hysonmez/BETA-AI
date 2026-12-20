"""Dört mesaj şeması ve alanlar arası sözleşme kuralları.

Çalıştırma, takım klasöründen:

    py -3 tests/test_contracts.py
"""

import json
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

KOK = Path(__file__).resolve().parents[1]
SEMA = {
    "observation": "observation.schema.json",
    "decision": "decision.schema.json",
    "recovery": "recovery.schema.json",
    "verification": "verification.schema.json",
}


def yukle(yol):
    return json.loads(yol.read_text(encoding="utf-8"))


def sema(tur):
    return yukle(KOK / "schemas" / SEMA[tur])


def ornek(tur):
    return yukle(KOK / "examples" / f"{tur}.json")


def dogrula(tur, veri):
    Draft202012Validator(sema(tur)).validate(veri)


def reddeder(tur, veri):
    try:
        dogrula(tur, veri)
    except ValidationError:
        return
    raise AssertionError(f"{tur} geçersiz kaydı kabul etti")


def karar_capraz(karar):
    hatalar = []
    kodlar = set(karar["error_codes"])
    bulunan = {bulgu["error_code"] for bulgu in karar["findings"]}
    if kodlar != bulunan:
        hatalar.append("error_codes, findings kodlarının tekrarsız kümesine eşit değil")
    parcalar = {parca["part_id"] for parca in karar["parts"]}
    for bulgu in karar["findings"]:
        if bulgu["part_id"] not in parcalar:
            hatalar.append(f"finding parçası yok: {bulgu['part_id']}")
    return hatalar


def plan_capraz(plan):
    hatalar = []
    adimlar = plan["ordered_actions"]
    if plan["operation_count"] != len(adimlar):
        hatalar.append("operation_count, ordered_actions uzunluğuna eşit değil")
    siralar = [adim["step"] for adim in adimlar]
    if siralar != list(range(1, len(adimlar) + 1)):
        hatalar.append("step 1'den başlamalı ve kesintisiz ilerlemeli")
    return hatalar


def ornekler_gecerli():
    for tur in SEMA:
        Draft202012Validator.check_schema(sema(tur))
        veri = ornek(tur)
        dogrula(tur, veri)
    assert karar_capraz(ornek("decision")) == []
    assert plan_capraz(ornek("recovery")) == []


def sinif_listesi_kilitli():
    esleme = yukle(KOK / "configs" / "class_mapping.json")
    beklenen = [
        (0, "shaft"),
        (1, "bearing"),
        (2, "washer"),
        (3, "circlip"),
        (4, "cover"),
    ]
    gelen = [(satir["class_id"], satir["class_name"]) for satir in esleme["classes"]]
    assert gelen == beklenen


def deney_a_yalniz_e01():
    karar = ornek("decision")
    karar["experiment"] = "A"
    karar["producer"] = "yolo"
    karar["error_codes"] = ["E02"]
    karar["findings"] = [karar["findings"][1]]
    reddeder("decision", karar)

    temiz = ornek("decision")
    temiz["experiment"] = "A"
    temiz["producer"] = "yolo"
    temiz["error_codes"] = ["E01"]
    temiz["findings"] = [temiz["findings"][0]]
    temiz["blocked_actions"] = []
    dogrula("decision", temiz)


def canli_kayit_karar_motoru():
    karar = ornek("decision")
    karar["experiment"] = None
    karar["producer"] = "yolo"
    reddeder("decision", karar)
    karar["producer"] = "decision_engine"
    dogrula("decision", karar)


def gorunurluk_ve_olcu():
    gozlem = ornek("observation")
    rulmana = gozlem["parts"][1]
    rulmana["visibility"] = "OCCLUDED"
    rulmana["gap_mm"] = 1.8
    reddeder("observation", gozlem)

    karar = ornek("decision")
    karar["parts"][1]["visibility"] = "OCCLUDED"
    karar["parts"][1]["assembly_state"] = "FULL"
    reddeder("decision", karar)

    karar = ornek("decision")
    karar["parts"][1]["visibility"] = "OCCLUDED"
    karar["parts"][1]["assembly_state"] = "UNKNOWN"
    dogrula("decision", karar)


def kutu_yoksa_guven_yok():
    gozlem = ornek("observation")
    gozlem["parts"][2]["confidence"] = 0.4
    reddeder("observation", gozlem)


def sinif_kimligi_uyusmaz():
    gozlem = ornek("observation")
    gozlem["parts"][2]["class_id"] = 0
    reddeder("observation", gozlem)


def islem_hedefsiz_olamaz():
    karar = ornek("decision")
    karar["blocked_actions"] = [{"action": "CLOSE"}]
    reddeder("decision", karar)


def plan_hedefi_tam_veya_eksik():
    plan = ornek("recovery")
    plan["target_state"]["bearing_1"] = "PARTIAL"
    reddeder("recovery", plan)


def basari_acik_hata_birakmaz():
    dogrulama = ornek("verification")
    dogrulama["unresolved_errors"] = ["E01"]
    reddeder("verification", dogrulama)


def capraz_kurallar_yakalar():
    karar = ornek("decision")
    karar["error_codes"] = ["E01"]
    assert karar_capraz(karar)

    plan = ornek("recovery")
    plan["operation_count"] = 1
    assert plan_capraz(plan)

    plan = ornek("recovery")
    plan["ordered_actions"][1]["step"] = 3
    assert plan_capraz(plan)
    assert not karar_capraz(ornek("decision"))


def main():
    ornekler_gecerli()
    sinif_listesi_kilitli()
    deney_a_yalniz_e01()
    canli_kayit_karar_motoru()
    gorunurluk_ve_olcu()
    kutu_yoksa_guven_yok()
    sinif_kimligi_uyusmaz()
    islem_hedefsiz_olamaz()
    plan_hedefi_tam_veya_eksik()
    basari_acik_hata_birakmaz()
    capraz_kurallar_yakalar()
    print("sozlesme testleri gecti")


if __name__ == "__main__":
    main()
