"""Değiştirilemez montaj durumu.

Anahtar, parça durumu ve görünürlüğüdür. Aynı anahtara dönüş ziyaret kümesiyle görülür.
UNKNOWN, FULL veya MISSING sayılmaz. Bölge erişimi ve kapatma, parça durumundan türetilir.
"""

from dataclasses import dataclass


DURUMLAR = ("FULL", "PARTIAL", "MISSING", "UNKNOWN")
GORUNURLUKLER = ("VISIBLE", "OCCLUDED", "UNKNOWN")


@dataclass(frozen=True)
class AssemblyState:
    """Parça durumu ve görünürlük ayrıdır. E03 sıra kanıtı montaj durumu değildir."""

    parcalar: tuple
    kanit: tuple = ()
    kapatma: tuple = ()

    @classmethod
    def olustur(cls, durumlar, gorunurluk=None):
        kayitlar = []
        for part_id in sorted(durumlar):
            deger = durumlar[part_id]
            if deger not in DURUMLAR:
                raise ValueError("tanımsız montaj durumu")
            kayitlar.append((part_id, deger, _gorunurluk(deger, part_id, gorunurluk)))
        return cls(tuple(kayitlar))

    @classmethod
    def karardan(cls, karar, beklenen_parcalar):
        """Decision.parts alanından başlangıç okur. Eksik parça UNKNOWN kalır."""
        gelen = {parca["part_id"]: parca for parca in karar.get("parts") or []}
        durumlar = {}
        gorunen = {}
        for part_id in beklenen_parcalar:
            parca = gelen.get(part_id)
            if parca is None:
                durumlar[part_id] = "UNKNOWN"
                gorunen[part_id] = "UNKNOWN"
                continue
            deger = parca.get("assembly_state", "UNKNOWN")
            if deger not in DURUMLAR:
                deger = "UNKNOWN"
            durumlar[part_id] = deger
            gor = parca.get("visibility", "UNKNOWN")
            gorunen[part_id] = gor if gor in GORUNURLUKLER else "UNKNOWN"
        return cls.olustur(durumlar, gorunen)

    def kimlikler(self):
        return tuple(part_id for part_id, _durum, _gor in self.parcalar)

    def durum(self, part_id):
        for kimlik, deger, _gor in self.parcalar:
            if kimlik == part_id:
                return deger
        return "UNKNOWN"

    def gorunurluk(self, part_id):
        for kimlik, _deger, gor in self.parcalar:
            if kimlik == part_id:
                return gor
        return "UNKNOWN"

    def degistir(self, part_id, yeni_durum):
        if yeni_durum not in DURUMLAR:
            raise ValueError("tanımsız montaj durumu")
        kayitlar = []
        bulundu = False
        for kimlik, deger, gor in self.parcalar:
            if kimlik == part_id:
                kayitlar.append((kimlik, yeni_durum, gor))
                bulundu = True
            else:
                kayitlar.append((kimlik, deger, gor))
        if not bulundu:
            raise KeyError(part_id)
        return AssemblyState(tuple(kayitlar), self.kanit, self.kapatma)

    def sira_baslat(self, ciftler):
        """E03 çifti: bağımlı FULL, öncül FULL değil. Kanıt henüz yoktur."""
        kayitlar = []
        for bagimli, oncul in ciftler:
            if self.durum(bagimli) == "FULL" and self.durum(oncul) != "FULL":
                kayitlar.append((bagimli, oncul, "acik"))
        return AssemblyState(self.parcalar, tuple(sorted(kayitlar)), self.kapatma)

    def sira_guncelle(self, kenar):
        """Sıra kanıtı yalnız uygulanmış reçete geçişinden ilerler."""
        if not self.kanit:
            return self
        kayitlar = []
        for bagimli, oncul, asama in self.kanit:
            sonraki = asama
            if kenar.part_id == bagimli and kenar.to_state == "MISSING" and asama == "acik":
                sonraki = "oncul_yerinde" if self.durum(oncul) == "FULL" else "sokuldu"
            elif (
                kenar.part_id == oncul
                and kenar.to_state == "FULL"
                and asama == "sokuldu"
                and self.durum(bagimli) == "MISSING"
            ):
                sonraki = "oncul_yerinde"
            elif (
                kenar.part_id == bagimli
                and kenar.to_state == "FULL"
                and asama == "oncul_yerinde"
                and self.durum(oncul) == "FULL"
            ):
                sonraki = "cozuldu"
            kayitlar.append((bagimli, oncul, sonraki))
        return AssemblyState(self.parcalar, tuple(kayitlar), self.kapatma)

    def kapatma_baslat(self, kapaklar):
        """E04: kapak FULL iken ön koşul eksik. Kanıt kapak sökülmeden tamamlanmaz."""
        kayitlar = []
        for kapak in kapaklar:
            if self.durum(kapak) == "FULL":
                kayitlar.append((kapak, "acik"))
        return AssemblyState(self.parcalar, self.kanit, tuple(sorted(kayitlar)))

    def kapatma_guncelle(self, kenar):
        if not self.kapatma:
            return self
        kayitlar = []
        for kapak, asama in self.kapatma:
            sonraki = asama
            if kenar.part_id == kapak and kenar.action == "REMOVE" and asama == "acik":
                sonraki = "acildi"
            elif kenar.part_id == kapak and kenar.action == "CLOSE" and asama == "acildi":
                sonraki = "cozuldu"
            kayitlar.append((kapak, sonraki))
        return AssemblyState(self.parcalar, self.kanit, tuple(kayitlar))

    def kanit_tam(self):
        sira = all(asama == "cozuldu" for _bagimli, _oncul, asama in self.kanit)
        kapak = all(asama == "cozuldu" for _kapak, asama in self.kapatma)
        return sira and kapak


def _gorunurluk(deger, part_id, gorunurluk):
    if isinstance(gorunurluk, dict):
        gor = gorunurluk.get(part_id, "UNKNOWN")
        return gor if gor in GORUNURLUKLER else "UNKNOWN"
    if deger == "UNKNOWN":
        return "UNKNOWN"
    if gorunurluk in GORUNURLUKLER:
        return gorunurluk
    return "VISIBLE"
