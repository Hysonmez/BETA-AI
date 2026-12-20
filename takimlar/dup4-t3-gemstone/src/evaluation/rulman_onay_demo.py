"""Operatör onaylı kısmi rulman demosu. Geliştirme yolu; ölçüm ve resmî skor değildir.

    py -3 src/evaluation/rulman_onay_demo.py

Temsilî reçete bellektedir. Tolerans ölçülmedi; gap_mm yazılmaz.
"""

import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import KararBaglanti
from decision.operator_onay import kismi_rulman, onay_kaydi
from evaluation.mantik import PARCALAR, _gozlem, _test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


def calistir():
    recete = _test_recetesi()
    recete["verification"] = {
        "status": "VERIFIED",
        "sequence_verified": False,
        "dependencies_verified": False,
        "access_verified": False,
        "install_remove_verified": False,
        "tolerances_measured": False,
        "close_preconditions_verified": False,
    }
    durum = {kimlik: "VISIBLE" for kimlik, *_ in PARCALAR}
    bag = KararBaglanti(recete)
    bag.karar(_gozlem("T01", 1000, durum, oturum="rulman_onay"))
    karar = bag.karar(_gozlem("T02", 3000, durum, oturum="rulman_onay"))
    onayli, neden = kismi_rulman(recete, karar, onay_kaydi(karar, "insan_onay_T02"))
    kurtarma = kurtar(recete, onayli, ortam="test", plan_id="plan_rulman_onay")
    sonraki_bag = KararBaglanti(recete)
    ara = _gozlem("T03", 8000, durum, "RECHECK", oturum="rulman_onay")
    son = _gozlem("T04", 9000, durum, "RECHECK", oturum="rulman_onay")
    sonraki_bag.karar(ara)
    dogrulama = dogrula_plani(recete, kurtarma.mesaj, [ara, son], sonraki_bag.karar(son), ortam="test")
    plan = kurtarma.mesaj or {}
    return {
        "resmi_sonuc": False,
        "fiziksel_olcum": False,
        "onaysiz_kodlar": karar["error_codes"],
        "onay_neden": neden,
        "onayli_kodlar": onayli["error_codes"],
        "rulman": next(p["assembly_state"] for p in onayli["parts"] if p["part_id"] == "bearing_1"),
        "gerekce": [bulgu["explanation"] for bulgu in onayli["findings"]],
        "plan": plan.get("status"),
        "adimlar": [adim["action"] + ":" + adim["part_id"] for adim in plan.get("ordered_actions") or []],
        "verify": None if dogrulama.mesaj is None else dogrulama.mesaj.get("result"),
        "gercek_basari": dogrulama.gercek_basari,
        "not": "Operatör onayı ölçüm değildir. Verify ölçü ister; bu yolda SUCCESS yazılmaz.",
    }


if __name__ == "__main__":
    print(json.dumps(calistir(), ensure_ascii=False, indent=2))
