"""V19, V20 ve V21 dosya kontrolü. Eksik model başka sürüme düşmez.

V21 ağırlığı yokken çıkarım yapılmaz ve sonuç uydurulmaz.
"""

import json
from pathlib import Path


KOK = Path(__file__).resolve().parents[2]
SECIM = KOK / "configs" / "gelistirme_model.json"
SURUMLER = ("v19", "v20", "v21")
VARSAYILAN = {
    "v19": "model/v19_best.onnx",
    "v20": "gelistirme/v20/v20_cpu/v20_best.onnx",
    "v21": "gelistirme/v21/model/v21_best.onnx",
}


def _oku():
    if not SECIM.is_file():
        return {"aktif": "v19", "modeller": dict(VARSAYILAN)}
    try:
        kayit = json.loads(SECIM.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"aktif": "v19", "modeller": dict(VARSAYILAN)}
    modeller = dict(VARSAYILAN)
    gelen = kayit.get("modeller") if isinstance(kayit, dict) else None
    if isinstance(gelen, dict):
        for ad in SURUMLER:
            yol = gelen.get(ad)
            if isinstance(yol, str) and yol:
                modeller[ad] = yol
    aktif = kayit.get("aktif") if isinstance(kayit, dict) else None
    if aktif not in SURUMLER:
        aktif = "v19"
    return {"aktif": aktif, "modeller": modeller}


def _yol(goreli):
    hedef = (KOK / goreli).resolve()
    try:
        hedef.relative_to(KOK.resolve())
    except (OSError, ValueError):
        return None
    return hedef


def dogrula(surum, goreli):
    hedef = _yol(goreli)
    if hedef is None:
        return {"surum": surum, "hazir": False, "neden": "yol", "yol": goreli, "cikarim": False}
    if not hedef.is_file():
        return {"surum": surum, "hazir": False, "neden": "dosya_yok", "yol": goreli, "cikarim": False}
    try:
        import onnxruntime as ort

        oturum = ort.InferenceSession(str(hedef), providers=["CPUExecutionProvider"])
        sekil = [int(boy) for boy in oturum.get_inputs()[0].shape]
    except Exception:
        return {"surum": surum, "hazir": False, "neden": "okunamadi", "yol": goreli, "cikarim": False}
    if sekil != [1, 3, 320, 320]:
        return {"surum": surum, "hazir": False, "neden": "sekil", "yol": goreli, "sekil": sekil, "cikarim": False}
    return {"surum": surum, "hazir": True, "neden": None, "yol": goreli, "sekil": sekil, "cikarim": True}


def katalog():
    kayit = _oku()
    return {
        "aktif": kayit["aktif"],
        "modeller": [dogrula(ad, kayit["modeller"][ad]) for ad in SURUMLER],
        "sonuc_uydurulmaz": True,
    }


def aktif():
    """Seçili sürüm. Dosya yoksa V19'a düşmez."""
    kayit = _oku()
    ad = kayit["aktif"]
    bilgi = dogrula(ad, kayit["modeller"][ad])
    bilgi["yol_mutlak"] = None if not bilgi["hazir"] else str(_yol(bilgi["yol"]))
    return bilgi


def sec(surum):
    if surum not in SURUMLER:
        return {"secildi": False, "neden": "surum", "katalog": katalog()}
    kayit = _oku()
    bilgi = dogrula(surum, kayit["modeller"][surum])
    if not bilgi["hazir"]:
        return {"secildi": False, "neden": bilgi["neden"], "model": bilgi, "katalog": katalog()}
    dosya = _oku()
    ham = {}
    if SECIM.is_file():
        try:
            ham = json.loads(SECIM.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            ham = {}
    if not isinstance(ham, dict):
        ham = {}
    ham["aktif"] = surum
    ham["modeller"] = dosya["modeller"]
    SECIM.write_text(json.dumps(ham, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"secildi": True, "neden": None, "model": bilgi, "katalog": katalog()}
