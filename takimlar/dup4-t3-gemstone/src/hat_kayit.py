"""Sentetik veya kayıtlı gözlemi karar zincirinden geçirip UI kaydı yazar.

Resmî skor üretmez. expected.json okunmaz.

    py -3 src/hat_kayit.py --oturum session_duzeltme
"""

import argparse
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app import KararBaglanti
from core.pipeline import Hatti
from evaluation.sentetik import SENTETIK, _gozlemleri_oku
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani


def calistir(oturum, kayit_koku=None, recete=None):
    recete = recete or test_recetesi()
    kayit_koku = Path(kayit_koku) if kayit_koku else KOK / "kayitlar" / "ui-canli"
    klasor = SENTETIK / oturum
    gozlemler = _gozlemleri_oku(klasor / "observations")
    bag = KararBaglanti(recete)
    hat = Hatti("representative", recete, kayit_koku)
    kararlar = []
    son_hata = None
    son_plan = None
    for gozlem in gozlemler:
        yol = gozlem.get("image") or {}
        if yol.get("path") and not Path(yol["path"]).is_file():
            aday = klasor / yol["path"]
            if aday.is_file():
                gozlem = dict(gozlem)
                gozlem["image"] = dict(yol)
                gozlem["image"]["path"] = str(aday.resolve())
        karar = bag.karar(gozlem)
        kararlar.append(karar)
        if karar.get("error_codes"):
            son_hata = karar
            son_plan = kurtar(recete, karar, ortam="test", plan_id="plan_ui")
        hat.isle(gozlem, karar)
    dogrulama = None
    if son_plan is not None and gozlemler[-1]["event_type"] == "RECHECK":
        dogrulama = dogrula_plani(recete, son_plan.mesaj, gozlemler, kararlar[-1], ortam="test")
    return {
        "oturum": oturum,
        "kayit": str(kayit_koku),
        "karar": [list(karar["error_codes"]) for karar in kararlar],
        "plan": None if son_plan is None or son_plan.mesaj is None else son_plan.mesaj.get("status"),
        "dogrulama": None if dogrulama is None or dogrulama.mesaj is None else dogrulama.mesaj.get("result"),
        "gercek_basari": False if dogrulama is None else dogrulama.gercek_basari,
        "temsil": True,
    }


def main():
    ayristirici = argparse.ArgumentParser()
    ayristirici.add_argument("--oturum", default="session_duzeltme")
    ayristirici.add_argument("--kayit", default=str(KOK / "kayitlar" / "ui-canli"))
    arg = ayristirici.parse_args()
    print(json.dumps(calistir(arg.oturum, arg.kayit), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
