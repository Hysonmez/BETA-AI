"""Dört çalışma mesajını mevcut şemayla denetler. Şema dosyasını değiştirmez."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .init import UygulamaHatasi


_DOSYA = {
    "observation": "observation.schema.json",
    "decision": "decision.schema.json",
    "recovery": "recovery.schema.json",
    "verification": "verification.schema.json",
}
_YASAK = frozenset({
    "expected",
    "expected.json",
    "expected_error_codes",
    "ground_truth",
    "reference_operation_count",
    "reference_plan_valid",
})


def sema_yukle(tur):
    yol = Path(__file__).resolve().parents[2] / "schemas" / _DOSYA[tur]
    return json.loads(yol.read_text(encoding="utf-8"))


def mesaj_dogrula(tur, veri):
    if tur not in _DOSYA:
        raise UygulamaHatasi("mesaj_gecersiz")
    if sizinti_var(veri):
        raise UygulamaHatasi("gercek_cevap_sizintisi")
    try:
        Draft202012Validator(sema_yukle(tur)).validate(veri)
    except ValidationError as exc:
        raise UygulamaHatasi("mesaj_gecersiz") from exc
    return veri


def sizinti_var(kayit):
    if isinstance(kayit, dict):
        if kayit.get("role") == "evaluation_only":
            return True
        for anahtar, deger in kayit.items():
            if anahtar in _YASAK:
                return True
            if isinstance(deger, str) and deger.endswith("expected.json"):
                return True
            if sizinti_var(deger):
                return True
        return False
    if isinstance(kayit, list):
        return any(sizinti_var(oge) for oge in kayit)
    return False
