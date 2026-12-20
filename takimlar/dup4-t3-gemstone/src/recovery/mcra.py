"""Eşit maliyetli BFS. Her izinli işlem maliyeti 1'dir.

Arama çekirdeği Recovery mesajından ayrıdır. Üretim kapısı kapalıyken PLAN_FOUND dönmez.
Minimum adım garantisi yalnız bu grafikte ve eşit maliyette geçerlidir.
"""

from collections import deque
from dataclasses import dataclass

from recovery.state import AssemblyState
from recovery.state_graph import bagimlilik_dongusu, gecerli_kenarlar, uygula


BAYRAKLAR = (
    "sequence_verified",
    "dependencies_verified",
    "access_verified",
    "install_remove_verified",
    "tolerances_measured",
    "close_preconditions_verified",
)

SEMA_DURUMLARI = ("PLAN_FOUND", "NO_VALID_PLAN", "NOT_REQUIRED")


@dataclass(frozen=True)
class AramaSonucu:
    durum: str
    neden: str
    adimlar: tuple
    hedef: tuple
    temsil: bool
    ziyaret_sayisi: int
    genisletilen: int
    adreslenen: tuple = ()

    def hedef_sozlugu(self):
        return dict(self.hedef)


def uretim_kapisi_acik(recete):
    """mechanical_recipe.md kapısı. Ölçülmemiş reçeteyle üretim planı açılmaz."""
    dogrulama = recete.get("verification") or {}
    if recete.get("role") != "production":
        return False
    if dogrulama.get("status") != "VERIFIED":
        return False
    if recete.get("production_plan_allowed") is not True:
        return False
    if not all(dogrulama.get(bayrak) is True for bayrak in BAYRAKLAR):
        return False
    if any(olcu.get("tolerance_mm") is None for olcu in recete.get("geometry_requirements") or []):
        return False
    sira = recete.get("sequence") or {}
    if sira.get("status") != "VERIFIED" or not sira.get("part_ids"):
        return False
    if bagimlilik_dongusu(recete):
        return False
    for alan in ("dependencies", "access_constraints", "operations", "close_preconditions"):
        kayitlar = recete.get(alan) or []
        if not kayitlar or any(kayit.get("status") != "VERIFIED" for kayit in kayitlar):
            return False
    return True


def plan_girdisi(karar, hafiza=None):
    """Yayımlanan karar UNKNOWN kalır. Plan, iki tam mil kutusunu öncül sayar.

    Örtülme, REMOVE, CHANGE, RECHECK ve INSTALL bu taşımayı açmaz.
    """
    from decision.tespit import _mil_tasinir

    if not isinstance(karar, dict) or not isinstance(hafiza, dict):
        return karar
    gecmis = None
    try:
        from decision.dama import kanit_penceresi

        gecmis = kanit_penceresi(hafiza)
    except (TypeError, AttributeError):
        return karar
    if not gecmis:
        return karar
    gozlem = (gecmis[-1] or {}).get("observation") or {}
    if gozlem.get("decision_point_id") != karar.get("decision_point_id"):
        return karar
    parca = next((kayit for kayit in gozlem.get("parts") or [] if kayit.get("part_id") == "shaft_1"), None)
    if not _mil_tasinir(gozlem, parca or {}, hafiza):
        return karar
    kopya = __import__("copy").deepcopy(karar)
    for kayit in kopya.get("parts") or []:
        if kayit.get("part_id") == "shaft_1" and kayit.get("visibility") == "UNKNOWN":
            kayit["assembly_state"] = "FULL"
    return kopya


def planla_karardan(recete, karar, *, ortam="production", dugum_siniri=None, hafiza=None):
    karar = plan_girdisi(karar, hafiza)
    parca_kimlikleri = [parca["part_id"] for parca in recete.get("parts") or []]
    baslangic = AssemblyState.karardan(karar, parca_kimlikleri)
    hedefler, neden, e03, e04 = _hedefler(karar, recete, baslangic)
    if neden:
        return _bos(neden, recete)
    ciftler = _sira_ciftleri(recete, baslangic) if e03 else ()
    kapatma = _kapatma_kaniti(recete, baslangic) if e04 else ()
    if e03 and not ciftler and not hedefler:
        return _bos("e03_kanit_yok", recete)
    if e04 and not kapatma and not hedefler:
        return _bos("e04_kanit_yok", recete)
    sonuc = planla(
        recete,
        baslangic,
        hedefler,
        ortam=ortam,
        dugum_siniri=dugum_siniri,
        sira_ciftleri=ciftler,
        kapatma_kaniti=kapatma,
    )
    if sonuc.durum == "NOT_REQUIRED":
        return _not_required_denetle(karar, baslangic, sonuc, recete)
    if sonuc.durum == "NO_VALID_PLAN" and sonuc.neden == "ulasilamaz" and _erisim_belirsiz(recete, baslangic, hedefler):
        sonuc = _kopya(sonuc, neden="erisim_belirsiz")
    elif sonuc.durum == "NO_VALID_PLAN" and sonuc.neden == "ulasilamaz" and ciftler:
        sonuc = _kopya(sonuc, neden="e03_kanit_yok")
    if sonuc.durum == "NO_VALID_PLAN" and sonuc.neden == "ulasilamaz" and e04:
        sonuc = _kopya(sonuc, neden="e04_kanit_yok")
    if sonuc.durum != "PLAN_FOUND":
        return sonuc
    return _kopya(sonuc, adreslenen=tuple(_adreslenen(karar, bool(ciftler), e04 and bool(kapatma or hedefler))))


def planla(recete, baslangic, hedefler, *, ortam="production", dugum_siniri=None, sira_ciftleri=(), kapatma_kaniti=()):
    """Hedef çağıranın verdiği FULL veya MISSING ister. Arama karar motoru değildir."""
    baslangic = baslangic.sira_baslat(sira_ciftleri).kapatma_baslat(kapatma_kaniti)
    temsil = recete.get("role") == "representative"
    kapali = _ortam_kapali(recete, ortam)
    if kapali:
        return _bos("uretim_kapisi", recete)
    sorun = _hedef_sorunu(baslangic, hedefler)
    if sorun:
        return _bos(sorun, recete)
    if _terminal(baslangic, baslangic, hedefler):
        return _sonuc(
            "NOT_REQUIRED",
            "hedef_zaten",
            (),
            (),
            temsil,
            1,
            0,
        )
    return _bfs(recete, baslangic, hedefler, temsil, dugum_siniri)


def recovery_govdesi(sonuc, *, session_id, decision_point_id, plan_id):
    """Şema gövdesi. ARAMA_SINIRI mesaja yazılmaz; çözüm yokluğu kanıtı değildir."""
    if sonuc.durum == "ARAMA_SINIRI":
        return None
    sema_durum = sonuc.durum if sonuc.durum in SEMA_DURUMLARI else "NO_VALID_PLAN"
    if sema_durum == "PLAN_FOUND":
        adimlar = []
        for sira, kenar in enumerate(sonuc.adimlar, start=1):
            kayit = {"step": sira}
            kayit.update(kenar.mesaj())
            adimlar.append(kayit)
        hedef = sonuc.hedef_sozlugu()
        kodlar = list(sonuc.adreslenen)
        sayi = len(adimlar)
    else:
        adimlar = []
        hedef = {}
        kodlar = []
        sayi = 0
    return {
        "schema_version": "1.3.0",
        "session_id": session_id,
        "decision_point_id": decision_point_id,
        "plan_id": plan_id,
        "status": sema_durum,
        "cost_model": "UNIFORM_BFS",
        "addressed_error_codes": kodlar,
        "ordered_actions": adimlar,
        "operation_count": sayi,
        "target_state": hedef,
    }


def _bfs(recete, baslangic, hedefler, temsil, dugum_siniri):
    ebeveyn = {}
    gelinen = {}
    ziyaret = {baslangic}
    kuyruk = deque([baslangic])
    genisletilen = 0
    while kuyruk:
        if dugum_siniri is not None and genisletilen >= dugum_siniri:
            return _sonuc("ARAMA_SINIRI", "arama_siniri", (), (), temsil, len(ziyaret), genisletilen)
        dugum = kuyruk.popleft()
        genisletilen += 1
        for kenar in gecerli_kenarlar(recete, dugum):
            if kenar.maliyet != 1:
                continue
            yeni = uygula(dugum, kenar).sira_guncelle(kenar).kapatma_guncelle(kenar)
            if yeni in ziyaret or yeni == dugum:
                continue
            ziyaret.add(yeni)
            ebeveyn[yeni] = dugum
            gelinen[yeni] = kenar
            if _terminal(yeni, baslangic, hedefler):
                adimlar = _yol(baslangic, yeni, ebeveyn, gelinen)
                return _sonuc(
                    "PLAN_FOUND",
                    "plan",
                    adimlar,
                    _hedef_kaydi(yeni),
                    temsil,
                    len(ziyaret),
                    genisletilen,
                )
            kuyruk.append(yeni)
    return _sonuc("NO_VALID_PLAN", "ulasilamaz", (), (), temsil, len(ziyaret), genisletilen)


def _yol(baslangic, hedef, ebeveyn, gelinen):
    adimlar = []
    dugum = hedef
    while dugum != baslangic:
        adimlar.append(gelinen[dugum])
        dugum = ebeveyn[dugum]
    adimlar.reverse()
    return tuple(adimlar)


def _terminal(durum, baslangic, hedefler):
    for part_id, istenen in hedefler.items():
        if durum.durum(part_id) != istenen:
            return False
    for part_id in durum.kimlikler():
        if part_id in hedefler:
            continue
        if durum.durum(part_id) != baslangic.durum(part_id):
            return False
        if durum.durum(part_id) == "PARTIAL":
            return False
    return durum.kanit_tam()


def _hedef_kaydi(durum):
    return tuple(
        (part_id, durum.durum(part_id))
        for part_id in durum.kimlikler()
        if durum.durum(part_id) in ("FULL", "MISSING")
    )


def _erisim_belirsiz(recete, baslangic, hedefler):
    """Hedef bölgeyi UNKNOWN parça kapatıyorsa plan yazılmaz. Kapalı parça açık sayılmaz."""
    bolge = {kayit.get("part_id"): kayit.get("region_id") for kayit in recete.get("parts") or []}
    for part_id, istenen in hedefler.items():
        if istenen != "FULL" or baslangic.durum(part_id) == "FULL":
            continue
        region = bolge.get(part_id)
        for kisit in recete.get("access_constraints") or []:
            if kisit.get("region_id") != region:
                continue
            if baslangic.durum(kisit.get("blocked_by_part_id")) == "UNKNOWN":
                return True
        for kenar in recete.get("dependencies") or []:
            if part_id in (kenar.get("depends_on") or []) and baslangic.durum(kenar.get("part_id")) == "UNKNOWN":
                return True
    return False


def inceleme_listesi(recete, karar):
    """Planı engelleyen UNKNOWN parçalar. Durum FULL veya MISSING yapılmaz.

    Dönüş bir Recovery planı değildir. INSPECT kenar üretmez.
    """
    if not isinstance(recete, dict) or not isinstance(karar, dict):
        return ()
    durumlar = {
        parca.get("part_id"): parca.get("assembly_state")
        for parca in karar.get("parts") or []
        if isinstance(parca, dict)
    }
    gereken = []

    def ekle(part_id, gerekce):
        if not isinstance(part_id, str) or durumlar.get(part_id) != "UNKNOWN":
            return
        if any(kayit["part_id"] == part_id for kayit in gereken):
            return
        gereken.append({"part_id": part_id, "action": "INSPECT", "gerekce": gerekce})

    sira = (recete.get("sequence") or {}).get("part_ids") or []
    baglar = {}
    for kenar in recete.get("dependencies") or []:
        baglar.setdefault(kenar.get("part_id"), []).extend(kenar.get("depends_on") or [])
    bolge = {parca.get("part_id"): parca.get("region_id") for parca in recete.get("parts") or []}
    for bulgu in karar.get("findings") or []:
        if bulgu.get("error_code") not in ("E01", "E02"):
            continue
        hedef = bulgu.get("part_id")
        if hedef in sira:
            for once in sira[: sira.index(hedef)]:
                ekle(once, "Sira onculu UNKNOWN. Bu parca FULL sayilmaz.")
        for once in baglar.get(hedef, []):
            ekle(once, "Bagimlilik onculu UNKNOWN. Bu parca FULL sayilmaz.")
        for islem in recete.get("operations") or []:
            if islem.get("action") != "INSTALL" or islem.get("part_id") != hedef:
                continue
            for kosul in islem.get("preconditions") or []:
                ekle(kosul.get("part_id"), "Islem on kosulu UNKNOWN. Plan yazilmaz.")
        for kisit in recete.get("access_constraints") or []:
            if kisit.get("region_id") == bolge.get(hedef):
                ekle(kisit.get("blocked_by_part_id"), "Erisim blogu UNKNOWN. Bolge acik sayilmaz.")
    return tuple(gereken)


def _hedef_sorunu(baslangic, hedefler):
    for part_id, istenen in hedefler.items():
        if part_id not in baslangic.kimlikler():
            return "tanimsiz_parca"
        if istenen not in ("FULL", "MISSING"):
            return "gecersiz_hedef"
        if baslangic.durum(part_id) == "UNKNOWN":
            return "unknown_hedef"
    for part_id in baslangic.kimlikler():
        if baslangic.durum(part_id) == "PARTIAL" and hedefler.get(part_id) != "FULL":
            return "kismi_hedefsiz"
    return None


def _hedefler(karar, recete, baslangic):
    hedefler = {}
    e03 = False
    e04 = False
    for bulgu in karar.get("findings") or []:
        kod = bulgu.get("error_code")
        part_id = bulgu.get("part_id")
        if part_id not in baslangic.kimlikler():
            return None, "tanimsiz_parca", False, False
        if baslangic.durum(part_id) == "UNKNOWN" and kod in ("E01", "E02", "E03", "E04"):
            return None, "unknown_hedef", False, False
        if kod in ("E01", "E02"):
            hedefler[part_id] = "FULL"
        elif kod == "E03":
            e03 = True
        elif kod == "E04":
            e04 = True
    if e04:
        kapatma_hedef, kapatma_neden = _e04_hedefler(recete, baslangic, hedefler)
        if kapatma_neden:
            return None, kapatma_neden, e03, True
        hedefler.update(kapatma_hedef)
    if e03:
        for kenar in recete.get("dependencies") or []:
            if baslangic.durum(kenar.get("part_id")) != "FULL":
                continue
            for once in kenar.get("depends_on") or []:
                if baslangic.durum(once) == "UNKNOWN":
                    return None, "unknown_hedef", True, e04
                if baslangic.durum(once) != "FULL":
                    hedefler[once] = "FULL"
                    hedefler[kenar.get("part_id")] = "FULL"
    _oncul_kapat(recete, hedefler)
    for part_id in list(hedefler):
        if baslangic.durum(part_id) == "UNKNOWN":
            return None, "unknown_hedef", e03, e04
    return hedefler, None, e03, e04


def _oncul_kapat(recete, hedefler):
    baglar = {}
    for kenar in recete.get("dependencies") or []:
        baglar.setdefault(kenar["part_id"], []).extend(kenar.get("depends_on") or [])
    sira = (recete.get("sequence") or {}).get("part_ids") or []
    degisti = True
    while degisti:
        degisti = False
        for part_id, istenen in list(hedefler.items()):
            if istenen != "FULL":
                continue
            onculer = list(baglar.get(part_id, []))
            if part_id in sira:
                onculer.extend(sira[: sira.index(part_id)])
            for once in onculer:
                if hedefler.get(once) != "FULL":
                    hedefler[once] = "FULL"
                    degisti = True


def _sira_ciftleri(recete, baslangic):
    ciftler = []
    for kenar in recete.get("dependencies") or []:
        bagimli = kenar.get("part_id")
        for oncul in kenar.get("depends_on") or []:
            if baslangic.durum(bagimli) == "FULL" and baslangic.durum(oncul) != "FULL":
                ciftler.append((bagimli, oncul))
    return tuple(ciftler)


def _e04_hedefler(recete, baslangic, hedefler):
    """Erken kapatma: kapak FULL ve ön koşul eksikse kapak açılır, eksikler tamamlanır."""
    ek = {}
    kosullar = recete.get("close_preconditions") or []
    if not kosullar:
        return ek, "e04_kanit_yok"
    mekanik = False
    for kayit in kosullar:
        kapak = kayit.get("part_id")
        if baslangic.durum(kapak) == "UNKNOWN":
            return None, "unknown_hedef"
        for istenen in kayit.get("required_states") or []:
            durum = baslangic.durum(istenen.get("part_id"))
            if durum == "UNKNOWN":
                return None, "unknown_hedef"
            if istenen.get("assembly_state") == "FULL" and durum != "FULL":
                ek[istenen.get("part_id")] = "FULL"
                mekanik = True
        if baslangic.durum(kapak) == "FULL" and mekanik:
            ek[kapak] = "FULL"
        elif baslangic.durum(kapak) == "MISSING" and not mekanik:
            ek[kapak] = "FULL"
            mekanik = True
    if not mekanik:
        return ek, "e04_kanit_yok"
    return ek, None


def _kapatma_kaniti(recete, baslangic):
    kayitlar = []
    for kayit in recete.get("close_preconditions") or []:
        kapak = kayit.get("part_id")
        if baslangic.durum(kapak) != "FULL":
            continue
        eksik = False
        for istenen in kayit.get("required_states") or []:
            if istenen.get("assembly_state") == "FULL" and baslangic.durum(istenen.get("part_id")) != "FULL":
                eksik = True
        if eksik:
            kayitlar.append(kapak)
    return tuple(kayitlar)


def _not_required_denetle(karar, baslangic, sonuc, recete):
    kodlar = list(karar.get("error_codes") or [])
    if "E04" in kodlar:
        return _bos("e04_kanit_yok", recete)
    if kodlar or (karar.get("findings") or []):
        return _bos("acik_hata", recete)
    if any(baslangic.durum(part_id) == "UNKNOWN" for part_id in baslangic.kimlikler()):
        return _bos("belirsiz", recete)
    return sonuc


def _adreslenen(karar, e03_cozuldu, e04_cozuldu=False):
    kodlar = []
    for kod in karar.get("error_codes") or []:
        if kod == "E04" and not e04_cozuldu:
            continue
        if kod == "E03" and not e03_cozuldu:
            continue
        if kod in ("E01", "E02", "E03", "E04") and kod not in kodlar:
            kodlar.append(kod)
    return kodlar


def _kopya(sonuc, neden=None, adreslenen=None):
    return AramaSonucu(
        durum=sonuc.durum,
        neden=sonuc.neden if neden is None else neden,
        adimlar=sonuc.adimlar,
        hedef=sonuc.hedef,
        temsil=sonuc.temsil,
        ziyaret_sayisi=sonuc.ziyaret_sayisi,
        genisletilen=sonuc.genisletilen,
        adreslenen=sonuc.adreslenen if adreslenen is None else adreslenen,
    )


def _ortam_kapali(recete, ortam):
    if ortam == "test" and recete.get("role") == "representative":
        return False
    return not uretim_kapisi_acik(recete)


def _bos(neden, recete):
    return _sonuc("NO_VALID_PLAN", neden, (), (), recete.get("role") == "representative", 0, 0)


def _sonuc(durum, neden, adimlar, hedef, temsil, ziyaret_sayisi, genisletilen):
    return AramaSonucu(durum, neden, adimlar, hedef, temsil, ziyaret_sayisi, genisletilen)
