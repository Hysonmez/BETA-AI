"""Reçetenin izin verdiği işlemlerden durum grafiği.

Kenar üretmeyen işlem grafa girmez. INSPECT yeni kanıt olmadan durum değiştirmez.
ACCESS, reçetede geçişi yoksa fiziksel değişiklik üretmez.
"""

from dataclasses import dataclass


ISLEMLER = ("REMOVE", "ACCESS", "ADJUST", "INSTALL", "CLOSE", "INSPECT")


@dataclass(frozen=True)
class Kenar:
    action: str
    part_id: str
    region_id: str
    to_state: str
    maliyet: int = 1

    def sira(self):
        return (self.action, self.part_id, self.region_id)

    def mesaj(self):
        kayit = {"action": self.action}
        if self.part_id:
            kayit["part_id"] = self.part_id
        if self.region_id:
            kayit["region_id"] = self.region_id
        return kayit


def gecerli_kenarlar(recete, durum):
    kenarlar = []
    for islem in recete.get("operations") or []:
        kenar = _kenar(recete, durum, islem)
        if kenar is not None:
            kenarlar.append(kenar)
    kenarlar.sort(key=lambda kenar: kenar.sira())
    return tuple(kenarlar)


def uygula(durum, kenar):
    return durum.degistir(kenar.part_id, kenar.to_state)


def bolge_acik(recete, durum, region_id):
    """Bloklayan parça MISSING değilse bölge kapalıdır. UNKNOWN açık sayılmaz."""
    if not region_id:
        return True
    for kisit in recete.get("access_constraints") or []:
        if kisit.get("region_id") != region_id:
            continue
        if durum.durum(kisit.get("blocked_by_part_id")) != "MISSING":
            return False
    return True


def bagimlilik_dongusu(recete):
    komsu = {}
    for kenar in recete.get("dependencies") or []:
        bagimli = kenar.get("part_id")
        for once in kenar.get("depends_on") or []:
            komsu.setdefault(once, []).append(bagimli)
            if once == bagimli:
                return True
    renk = {}

    def yuru(dugum):
        renk[dugum] = 1
        for komsu_dugum in komsu.get(dugum, []):
            durum = renk.get(komsu_dugum, 0)
            if durum == 1 or (durum == 0 and yuru(komsu_dugum)):
                return True
        renk[dugum] = 2
        return False

    for dugum in list(komsu):
        if renk.get(dugum, 0) == 0 and yuru(dugum):
            return True
    return False


def _parcalar(recete):
    return {kayit["part_id"] for kayit in recete.get("parts") or []}


def _bolgeler(recete):
    return {kayit["region_id"] for kayit in recete.get("regions") or []}


def _onkosul(durum, kosullar):
    for kosul in kosullar:
        if durum.durum(kosul.get("part_id")) != kosul.get("assembly_state"):
            return False
    return True


def _sonraki_parcalar(recete, part_id):
    """Bu parçaya bağımlı olanlar. Üst parça MISSING değilse alta takma kenarı açılmaz."""
    sonraki = []
    for kenar in recete.get("dependencies") or []:
        if part_id in (kenar.get("depends_on") or []):
            sonraki.append(kenar.get("part_id"))
    return sonraki


def ihlaller(recete, durum):
    """Tam görünen parça, öncülü tam değilse ihlaldir. Başlangıç hatası ara adımda büyütülmez."""
    bulunan = set()
    for kenar in recete.get("dependencies") or []:
        bagimli = kenar.get("part_id")
        if durum.durum(bagimli) != "FULL":
            continue
        for once in kenar.get("depends_on") or []:
            if durum.durum(once) != "FULL":
                bulunan.add((bagimli, once))
    return bulunan


def _onculer(recete, part_id):
    baglar = {}
    for kenar in recete.get("dependencies") or []:
        baglar.setdefault(kenar["part_id"], []).extend(kenar.get("depends_on") or [])
    sira = (recete.get("sequence") or {}).get("part_ids") or []
    oncekiler = []
    if part_id in sira:
        oncekiler.extend(sira[: sira.index(part_id)])
    oncekiler.extend(baglar.get(part_id, []))
    return oncekiler


def _kenar(recete, durum, islem):
    action = islem.get("action")
    if action not in ISLEMLER or action == "INSPECT":
        return None
    gecis = islem.get("transition")
    if not isinstance(gecis, dict):
        return None
    part_id = islem.get("part_id") or ""
    region_id = islem.get("region_id") or ""
    if not part_id or part_id not in _parcalar(recete):
        return None
    if region_id and region_id not in _bolgeler(recete):
        return None
    kaynak = gecis.get("from_state")
    hedef = gecis.get("to_state")
    if kaynak not in ("FULL", "PARTIAL", "MISSING") or hedef not in ("FULL", "PARTIAL", "MISSING"):
        return None
    if kaynak == hedef or durum.durum(part_id) != kaynak:
        return None
    if durum.durum(part_id) == "UNKNOWN":
        return None
    if not _onkosul(durum, islem.get("preconditions") or []):
        return None
    if not bolge_acik(recete, durum, region_id):
        return None
    if action == "REMOVE":
        for kenar in recete.get("dependencies") or []:
            if part_id in (kenar.get("depends_on") or []) and durum.durum(kenar.get("part_id")) == "FULL":
                return None
    if action == "INSTALL":
        for sonraki in _sonraki_parcalar(recete, part_id):
            if durum.durum(sonraki) in ("FULL", "PARTIAL"):
                return None
    if action in ("INSTALL", "CLOSE"):
        for once in _onculer(recete, part_id):
            if durum.durum(once) != "FULL":
                return None
    if action == "CLOSE" and not _kapatma_uygun(recete, durum, part_id):
        return None
    return Kenar(action, part_id, region_id, hedef, 1)


def _kapatma_uygun(recete, durum, part_id):
    eslesen = [
        kayit
        for kayit in recete.get("close_preconditions") or []
        if kayit.get("part_id") == part_id
    ]
    if not eslesen:
        return False
    return all(_onkosul(durum, kayit.get("required_states") or []) for kayit in eslesen)
