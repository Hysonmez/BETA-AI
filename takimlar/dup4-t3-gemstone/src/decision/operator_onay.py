"""Geliştirme yolu. Operatör onaylı kısmi rulman (E02).

Ölçüm değildir. gap_mm yazılmaz, tolerans uydurulmaz.
Üretim reçetesinde kapalıdır. Onay yalnız aynı karar noktasında görünür ve FULL rulmana bağlanır.
Verify bu yolda ölçü ister; onay tek başına SUCCESS üretmez.
"""

import copy

from core.contracts import mesaj_dogrula
from decision.kural import bulgu_ekle, kodlari_sirala


PARCA = "bearing_1"
ACIKLAMA = "Operatör rulmanın tam oturmadığını onayladı. Boşluk ölçülmedi."


def onay_kaydi(karar, evidence_id):
    """Ekrandan gelen insan onayı. Model veya ölçüm çıktısı değildir."""
    return {
        "kaynak": "insan",
        "part_id": PARCA,
        "seating": "PARTIAL",
        "session_id": karar.get("session_id"),
        "decision_point_id": karar.get("decision_point_id"),
        "evidence_id": evidence_id,
    }


def kismi_rulman(recete, karar, onay):
    """(karar, neden) döner. Koşul tutmazsa karar aynen döner ve neden yazılır."""
    neden = _engel(recete, karar, onay)
    if neden:
        return karar, neden
    yeni = copy.deepcopy(karar)
    parca = _rulman(yeni)
    parca["assembly_state"] = "PARTIAL"
    if onay["evidence_id"] not in parca["evidence_ids"]:
        parca["evidence_ids"].append(onay["evidence_id"])
    bulgular = list(yeni.get("findings") or [])
    bulgu_ekle(bulgular, "E02", PARCA, ACIKLAMA, list(parca["evidence_ids"]))
    yeni["findings"] = sorted(bulgular, key=lambda kayit: (kayit["error_code"], kayit["part_id"]))
    yeni["error_codes"] = kodlari_sirala(bulgular)
    yeni["risk"] = "FAULTY"
    return mesaj_dogrula("decision", yeni), None


def _engel(recete, karar, onay):
    if not isinstance(recete, dict) or recete.get("role") == "production":
        return "uretim_recetesi"
    if (recete.get("verification") or {}).get("status") != "VERIFIED":
        return "recete_dogrulanmadi"
    if not any(
        olcu.get("error_code") == "E02" and olcu.get("part_id") == PARCA
        for olcu in recete.get("geometry_requirements") or []
    ):
        return "e02_gereksinimi_yok"
    if not isinstance(onay, dict) or onay.get("kaynak") != "insan":
        return "insan_onayi_yok"
    if onay.get("part_id") != PARCA or onay.get("seating") != "PARTIAL":
        return "gecersiz_onay"
    if not isinstance(onay.get("evidence_id"), str) or not onay["evidence_id"]:
        return "kanit_kimligi_yok"
    if not isinstance(karar, dict):
        return "karar_yok"
    if (onay.get("session_id"), onay.get("decision_point_id")) != (
        karar.get("session_id"),
        karar.get("decision_point_id"),
    ):
        return "karar_noktasi_uyusmuyor"
    parca = _rulman(karar)
    if parca is None or parca.get("visibility") != "VISIBLE" or parca.get("assembly_state") != "FULL":
        return "rulman_gorunur_degil"
    if "E02" in (karar.get("error_codes") or []):
        return "e02_zaten_var"
    return None


def _rulman(karar):
    return next((parca for parca in karar.get("parts") or [] if parca.get("part_id") == PARCA), None)
