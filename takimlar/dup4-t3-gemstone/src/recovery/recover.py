"""Decision ve reçeteden Recovery mesajı.

DAMA ve ADG burada yazılmaz. Verify ve tamamlanma iddiası üretilmez.
ARAMA_SINIRI şema mesajına dönüşmez.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from recovery.mcra import inceleme_listesi, plan_girdisi, planla_karardan, recovery_govdesi, uretim_kapisi_acik
from recovery.state import AssemblyState
from recovery.state_graph import gecerli_kenarlar, uygula


KOK = Path(__file__).resolve().parents[2]
COZUM_YOK_NEDENLERI = ("ulasilamaz", "e03_kanit_yok")


@dataclass(frozen=True)
class RecoverSonucu:
    """mesaj şema kaydıdır. cozum_yok yalnız tamamlanmış aramada gerçekten yol yoksa doğrudur."""

    mesaj: dict | None
    neden: str
    arama_durumu: str
    cozum_yok: bool
    arama_tamam: bool
    montaj_dogrulandi: bool
    montaj_tamamlandi: bool
    temsil: bool
    inceleme: tuple = ()


def kurtar(recete, karar, *, ortam="production", plan_id=None, dugum_siniri=None, hafiza=None):
    if not _karar_gecerli(karar):
        return _sonuc(None, "karar_gecersiz", "CALISMADI", False, False, recete)
    if (ortam != "test" or recete.get("role") != "representative") and not uretim_kapisi_acik(recete):
        return _sonuc(None, "uretim_kapisi", "CALISMADI", False, False, recete)
    arama = planla_karardan(recete, karar, ortam=ortam, dugum_siniri=dugum_siniri, hafiza=hafiza)
    inceleme = inceleme_listesi(recete, plan_girdisi(karar, hafiza)) if arama.neden in ("unknown_hedef", "erisim_belirsiz") else ()
    if arama.durum == "PLAN_FOUND":
        baslangic = AssemblyState.karardan(
            plan_girdisi(karar, hafiza), [parca["part_id"] for parca in recete.get("parts") or []]
        )
        if not gecisleri_dogrula(recete, baslangic, arama.adimlar):
            return _sonuc(None, "gecis_uyusmadi", arama.durum, False, True, recete, inceleme)
        if not arama.adreslenen:
            return _sonuc(None, "adres_yok", arama.durum, False, True, recete, inceleme)
    mesaj = _mesaj(arama, karar, plan_id)
    if mesaj is None:
        return _sonuc(
            None,
            arama.neden,
            arama.durum,
            arama.neden in COZUM_YOK_NEDENLERI,
            arama.neden != "arama_siniri",
            recete,
            inceleme,
        )
    if not _sema_uygun(mesaj):
        return _sonuc(None, "sema_uyusmadi", arama.durum, False, True, recete, inceleme)
    return _sonuc(
        mesaj,
        arama.neden,
        arama.durum,
        arama.neden in COZUM_YOK_NEDENLERI,
        True,
        recete,
        inceleme,
    )


def gecisleri_dogrula(recete, baslangic, adimlar):
    """Plan adımlarını reçetedeki geçişlerle yeniden oynatır."""
    durum = baslangic
    for kenar in adimlar:
        bulunan = None
        for aday in gecerli_kenarlar(recete, durum):
            if (
                aday.action == kenar.action
                and aday.part_id == kenar.part_id
                and aday.to_state == kenar.to_state
            ):
                bulunan = aday
                break
        if bulunan is None:
            return False
        if bulunan.action == "CLOSE" and not _kapatma_uygun(recete, durum, bulunan.part_id):
            return False
        if bulunan.action in ("INSPECT", "ACCESS") and bulunan.to_state == "FULL":
            return False
        durum = uygula(durum, bulunan)
    return True


def _kapatma_uygun(recete, durum, part_id):
    eslesen = [
        kayit
        for kayit in recete.get("close_preconditions") or []
        if kayit.get("part_id") == part_id
    ]
    if not eslesen:
        return False
    for kayit in eslesen:
        for kosul in kayit.get("required_states") or []:
            if durum.durum(kosul.get("part_id")) != kosul.get("assembly_state"):
                return False
    return True


def _mesaj(arama, karar, plan_id):
    if arama.durum == "ARAMA_SINIRI":
        return None
    if arama.neden not in ("plan", "hedef_zaten", "ulasilamaz", "e03_kanit_yok", "erisim_belirsiz"):
        return None
    kimlik = plan_id or "plan-{0}".format(karar.get("decision_point_id") or "yok")
    return recovery_govdesi(
        arama,
        session_id=karar.get("session_id") or "",
        decision_point_id=karar.get("decision_point_id") or "",
        plan_id=kimlik,
    )


def _karar_gecerli(karar):
    try:
        Draft202012Validator(_sema("decision.schema.json")).validate(karar)
    except ValidationError:
        return False
    kodlar = set(karar.get("error_codes") or [])
    bulunan = {bulgu.get("error_code") for bulgu in karar.get("findings") or []}
    if kodlar != bulunan:
        return False
    parcalar = {parca.get("part_id") for parca in karar.get("parts") or []}
    return all(bulgu.get("part_id") in parcalar for bulgu in karar.get("findings") or [])


def _sema_uygun(mesaj):
    try:
        Draft202012Validator(_sema("recovery.schema.json")).validate(mesaj)
    except ValidationError:
        return False
    adimlar = mesaj["ordered_actions"]
    if mesaj["operation_count"] != len(adimlar):
        return False
    return [adim["step"] for adim in adimlar] == list(range(1, len(adimlar) + 1))


def _sema(ad):
    return json.loads((KOK / "schemas" / ad).read_text(encoding="utf-8"))


def _sonuc(mesaj, neden, arama_durumu, cozum_yok, arama_tamam, recete, inceleme=()):
    return RecoverSonucu(
        mesaj=mesaj,
        neden=neden,
        arama_durumu=arama_durumu,
        cozum_yok=cozum_yok,
        arama_tamam=arama_tamam,
        montaj_dogrulandi=False,
        montaj_tamamlandi=False,
        temsil=recete.get("role") == "representative",
        inceleme=tuple(inceleme or ()),
    )
