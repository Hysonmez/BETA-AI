"""İnsan doğrulama kaydı. Model tahmini expected yazmaz."""

import json
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
KARAR = KOK / "gelistirme" / "karar-testi"
KAYIT = KOK / "gelistirme" / "dogrulama" / "kayit.json"
DURUMLAR = ("var", "yok", "gorunmuyor", "belirsiz")
KAPAK = ("acik", "kapali", "belirsiz")
PARCALAR = ("mil", "rulman", "pul", "segman", "kapak")
KODLAR = ("E01", "E02", "E03", "E04")


def _oku(yol, varsayilan):
    if not yol.is_file():
        return varsayilan
    try:
        kayit = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return varsayilan
    return kayit if isinstance(kayit, dict) else varsayilan


def oturumlar():
    sonuc = []
    if not KARAR.is_dir():
        return sonuc
    for klasor in sorted(KARAR.iterdir()):
        if not klasor.is_dir():
            continue
        manifest = _oku(klasor / "manifest.json", {})
        kareler = []
        frames = klasor / "frames"
        if frames.is_dir():
            kareler = sorted(p.name for p in frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        sonuc.append({
            "session_id": manifest.get("session_id") or klasor.name,
            "klasor": klasor.name,
            "kareler": kareler,
            "physical_data_collected": manifest.get("physical_data_collected") is True,
        })
    return sonuc


def kare_yolu(klasor, dosya):
    if not isinstance(klasor, str) or not isinstance(dosya, str):
        return None
    if "/" in klasor or "\\" in klasor or ".." in klasor or "/" in dosya or "\\" in dosya or ".." in dosya:
        return None
    yol = (KARAR / klasor / "frames" / dosya).resolve()
    try:
        yol.relative_to(KARAR.resolve())
    except ValueError:
        return None
    if not yol.is_file() or yol.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        return None
    return yol


def kayit_oku():
    return _oku(KAYIT, {"kareler": {}})


def _kare_tamam(kayit):
    if not isinstance(kayit, dict):
        return False
    for ad in PARCALAR:
        if kayit.get(ad) not in DURUMLAR:
            return False
    if kayit.get("kapak_durumu") not in KAPAK:
        return False
    if kayit.get("sira_kaniti") not in ("var", "yok", "belirsiz"):
        return False
    kodlar = kayit.get("error_codes")
    if not isinstance(kodlar, list) or any(kod not in KODLAR for kod in kodlar):
        return False
    if kayit.get("kaynak") != "insan":
        return False
    return True


def kaydet(govde):
    if not isinstance(govde, dict):
        return {"ok": False, "neden": "kayit_yok"}
    klasor = govde.get("klasor")
    dosya = govde.get("dosya")
    if kare_yolu(klasor, dosya) is None:
        return {"ok": False, "neden": "kare_yok"}
    kayit = {
        "klasor": klasor,
        "dosya": dosya,
        "mil": govde.get("mil"),
        "rulman": govde.get("rulman"),
        "pul": govde.get("pul"),
        "segman": govde.get("segman"),
        "kapak": govde.get("kapak"),
        "kapak_durumu": govde.get("kapak_durumu"),
        "sira_kaniti": govde.get("sira_kaniti"),
        "error_codes": list(govde.get("error_codes") or []),
        "aciklama": str(govde.get("aciklama") or ""),
        "kaynak": "insan",
        "model_tahmini_kullanildi": False,
    }
    if not _kare_tamam(kayit):
        return {"ok": False, "neden": "alan_eksik"}
    mevcut = kayit_oku()
    mevcut.setdefault("kareler", {})
    mevcut["kareler"]["{0}/{1}".format(klasor, dosya)] = kayit
    KAYIT.parent.mkdir(parents=True, exist_ok=True)
    KAYIT.write_text(json.dumps(mevcut, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "kayit": kayit}


def tamamla():
    """Bütün kareler insan tarafından doldurulunca expected.json yazar."""
    mevcut = kayit_oku().get("kareler") or {}
    yazilan = []
    for oturum in oturumlar():
        noktalar = []
        for sira, dosya in enumerate(oturum["kareler"], start=1):
            kayit = mevcut.get("{0}/{1}".format(oturum["klasor"], dosya))
            if not _kare_tamam(kayit):
                return {"ok": False, "neden": "insan_dogrulamasi_eksik", "eksik": "{0}/{1}".format(oturum["klasor"], dosya)}
            noktalar.append({
                "decision_point_id": "T{0:02d}".format(sira),
                "frame_id": dosya,
                "timestamp_ms": sira * 1000,
                "error_codes": list(kayit.get("error_codes") or []),
            })
        hedef = KARAR / oturum["klasor"]
        expected = {
            "role": "evaluation_only",
            "session_id": oturum["session_id"],
            "decision_points": noktalar,
        }
        (hedef / "expected.json").write_text(json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest = _oku(hedef / "manifest.json", {})
        manifest["expected_hazir"] = True
        manifest["expected_kaynak"] = "insan"
        manifest["model_tahmini_expected_degildir"] = True
        (hedef / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        yazilan.append(oturum["klasor"])
    return {"ok": True, "oturumlar": yazilan}


def referanslar():
    """Kalibrasyon için test dışı referanslar. Bağımsız ve test-seti yok."""
    adaylar = []
    kokler = (
        KOK / "gelistirme" / "v20" / "on-gorunum" / "referans",
        KOK / "gelistirme" / "v21" / "sabit-roi" / "kalibrasyon",
    )
    yasak = ("test-seti", "bagimsiz", "v24")
    for kok in kokler:
        if not kok.is_dir():
            continue
        for yol in sorted(kok.rglob("*")):
            if yol.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            metin = str(yol).replace("\\", "/").lower()
            if any(parca in metin for parca in yasak):
                continue
            adaylar.append(str(yol.relative_to(KOK)).replace("\\", "/"))
    return adaylar
