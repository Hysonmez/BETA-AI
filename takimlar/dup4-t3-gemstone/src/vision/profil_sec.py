"""Kamera profili seçimi. Etiket ve hata kodu okunmaz.

Dosya adındaki kamera numarası geometri seçer. Numara yoksa profil seçilmez.
Bir kameranın profili başka kameraya uygulanmaz.
"""

import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]


def _ad(frame_id=None, yol=None):
    if isinstance(yol, str) and yol:
        return Path(yol).stem
    if isinstance(frame_id, str) and frame_id:
        return Path(frame_id).stem
    if frame_id is not None:
        return str(frame_id)
    return ""


def on_profil(frame_id=None, yol=None):
    """cNN ön görünüm profili. Senaryo adı okunmaz."""
    ad = _ad(frame_id, yol)
    if len(ad) < 3 or not ad.startswith("c") or not ad[1:3].isdigit():
        return None
    kayit = KOK / "gelistirme" / "v20" / "on-gorunum" / "profiller" / "c{0}.json".format(ad[1:3])
    if not kayit.is_file():
        return None
    try:
        profil = json.loads(kayit.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(profil, dict):
        return None
    profil = dict(profil)
    parcalar = ad.split("_s")
    tohum = parcalar[-1].split("_", 1)[0] if len(parcalar) > 1 else ""
    aci = profil.get("aci")
    if tohum.isdigit() and isinstance(aci, str) and aci:
        referans = (
            KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t{0}".format(tohum) / aci / "dolu.jpg"
        )
        if referans.is_file():
            profil["referans_goruntu"] = str(referans)
            bos_pul = referans.with_name("bos_pul.jpg")
            bos_segman = referans.with_name("bos_segman.jpg")
            if bos_pul.is_file():
                profil["referans_bos_pul"] = str(bos_pul)
            if bos_segman.is_file():
                profil["referans_bos_segman"] = str(bos_segman)
        else:
            _referanslari_birak(profil)
    elif not tohum.isdigit():
        # Tohum yoksa baska bir cekimin referansi bos yuva kaniti olmaz.
        _referanslari_birak(profil)
    profil["secim"] = "dosya_kamera"
    profil["secim_kamera"] = "c" + ad[1:3]
    return profil


def _referanslari_birak(profil):
    for anahtar in (
        "referans_goruntu",
        "referans_bos_pul",
        "referans_bos_segman",
        "referans_kapak_yok",
        "referans_kapak_kapali",
    ):
        profil.pop(anahtar, None)


def sabit_profil(frame_id=None, yol=None):
    """kNN sabit kamera profili. Etiket okunmaz."""
    ad = _ad(frame_id, yol)
    if len(ad) < 3 or not ad.startswith("k") or not ad[1:3].isdigit():
        return None
    if ad[1:3] == "03":
        kayit = KOK / "configs" / "sabit_roi_k03.json"
        if kayit.is_file():
            try:
                profil = json.loads(kayit.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                profil = None
            if isinstance(profil, dict):
                profil = dict(profil)
                profil["secim"] = "dosya_kamera"
                profil["secim_kamera"] = "k03"
                return profil
    kok = str(KOK / "gelistirme" / "v20")
    if kok not in sys.path:
        sys.path.insert(0, kok)
    try:
        import sabit_dene
    except ImportError:
        return None
    profil = sabit_dene.profil(int(ad[1:3]))
    if not isinstance(profil, dict):
        return None
    profil = dict(profil)
    profil["secim"] = "dosya_kamera"
    profil["secim_kamera"] = "k" + ad[1:3]
    return profil


def _klasor_kamera(yol):
    """Dosya adında kamera yoksa üst klasör cNN veya kNN olabilir. Etiket okunmaz."""
    if not isinstance(yol, str) or not yol:
        return None
    ad = Path(yol).parent.name.strip().lower()
    if len(ad) == 3 and ad[0] in ("c", "k") and ad[1:].isdigit():
        return ad
    return None


def _metadata_kamera(yol):
    """Görüntünün yanındaki kamera kaydı. Dosya adı ve etiket okunmaz."""
    if not isinstance(yol, str) or not yol:
        return None
    kaynak = Path(yol)
    aday = kaynak.with_name(kaynak.stem + ".kamera.json")
    if not aday.is_file():
        return None
    try:
        kayit = json.loads(aday.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(kayit, dict):
        return None
    kamera = kayit.get("kamera")
    if not isinstance(kamera, str):
        return None
    kamera = kamera.strip().lower()
    if len(kamera) == 3 and kamera[0] in ("c", "k") and kamera[1:].isdigit():
        return kamera
    return None


def sec(frame_id=None, yol=None, kamera=None):
    """Eşleşen kamera profili. Eşleşme yoksa None; varsayılan boş profil kalır."""
    ad = _ad(frame_id, yol)
    if ad.startswith("c"):
        return on_profil(frame_id, yol)
    if ad.startswith("k"):
        return sabit_profil(frame_id, yol)
    kimlik = None
    if isinstance(kamera, str) and kamera.strip():
        kimlik = kamera.strip().lower()
    if kimlik is None:
        kimlik = _metadata_kamera(yol)
    if kimlik is None:
        kimlik = _klasor_kamera(yol)
    if not isinstance(kimlik, str) or len(kimlik) != 3 or kimlik[0] not in ("c", "k") or not kimlik[1:].isdigit():
        return None
    if kimlik.startswith("c"):
        return on_profil(kimlik + "_kare", None)
    return sabit_profil(kimlik + "_kare", None)
