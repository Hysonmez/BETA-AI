"""Eksik pul demonstrasyonu. V20 CPU ve sabit ROI. Sabit sonuç yazmaz.

Sentetiktir. Fiziksel veya O1 başarısı değildir.
"""

import json
import time
from pathlib import Path

import cv2 as cv

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.adapter import uyarla
from vision.donanim import kimlik, model_yolu
from vision.gozlem_talebi import TalepIz, talep
from vision.modul import GorselModul
KOK = Path(__file__).resolve().parents[2]
MODEL = model_yolu()
PROFIL = KOK / "configs" / "sabit_roi_k03.json"
DEMO = KOK / "gelistirme" / "v21" / "sabit-roi" / "pul-dogrulama" / "manifest.json"
UZUN = KOK / "gelistirme" / "v21" / "sabit-roi" / "pul-uzun" / "manifest.json"

SENARYOLAR = {
    "basarili": "Başarılı düzeltme",
    "basarisiz": "Başarısız düzeltme",
    "belirsiz": "Belirsiz görüntü",
    "uzun": "Uzun MCRA planı",
}

_MODUL = None
_NET = None
_ONBELLEK = {}


def profil_al():
    kayit = json.loads(PROFIL.read_text(encoding="utf-8"))
    kayit["govde_referans"] = _mutlak(kayit.get("govde_referans"))
    for parca in (kayit.get("referanslar") or {}).values():
        parca["bos"] = [_mutlak(yol) for yol in parca.get("bos") or []]
        parca["dolu"] = [_mutlak(yol) for yol in parca.get("dolu") or []]
    return kayit


def _mutlak(yol):
    if not isinstance(yol, str) or not yol:
        return yol
    aday = Path(yol)
    if aday.is_file():
        return str(aday)
    return str((KOK / yol).resolve())


def _modul():
    global _MODUL, _NET
    if _MODUL is None:
        if not MODEL.is_file():
            raise FileNotFoundError("v20_cpu")
        _MODUL = GorselModul(model=str(MODEL))
        _NET = _MODUL.oturum()
    return _MODUL, _NET


def liste():
    donanim = kimlik()
    return {
        "sentetik": True,
        "fiziksel_olcum": False,
        "fiziksel_kamera_testi": False,
        "o1_basari": False,
        "model": "V20 CPU",
        "mod": "fixed_calibrated_roi",
        "donanim": donanim,
        "uyari": "Sentetik demonstrasyon. Gerçek V20 CPU ONNX çıkarımı kullanılır. Sabit sonuç gösterilmez. Fiziksel kamera testi değildir. " + donanim["ekran"],
        "senaryolar": [{"ad": ad, "baslik": baslik} for ad, baslik in SENARYOLAR.items()],
    }


def olay_sirasi(kareler):
    """Mekanik kapak görüntüsü CLOSE olayından önce yeniden kontrol edilir.

    Sözleşme CLOSE olayını yazılım oturumunun sonu sayar. Aynı oturumda
    sonraki RECHECK kabul edilmez. Kapak görüntüsü bu yüzden RECHECK olarak
    kalır. CLOSE olayı, varsa, yeniden kontrolden sonra gelir.
    """
    sirali = sorted(kareler, key=lambda k: k.get("zaman") or 0)
    kapat = [k for k in sirali if k.get("olay") == "CLOSE"]
    diger = [k for k in sirali if k.get("olay") != "CLOSE"]
    if kapat and any(k.get("olay") == "RECHECK" for k in diger):
        return diger + kapat
    return sirali


def _dogrulama(recete, plan, gozlemler, karar):
    if plan is None or karar is None or plan.mesaj is None:
        return None, "plan_yok", False
    if karar.get("decision_point_id") == plan.mesaj.get("decision_point_id"):
        return None, "bu_kare_plan_noktasi", False
    sonuc = dogrula_plani(recete, plan.mesaj, gozlemler, karar, ortam="test")
    kod = "UNVERIFIED" if sonuc.mesaj is None else sonuc.mesaj.get("result")
    return kod, sonuc.neden, bool(sonuc.gercek_basari)


def kos(ad, yenile=False):
    if ad not in SENARYOLAR:
        return {"hata": "senaryo_yok", "sentetik": True}
    if not yenile and ad in _ONBELLEK:
        return _ONBELLEK[ad]
    if ad == "uzun":
        manifest = json.loads(UZUN.read_text(encoding="utf-8"))
        kok = UZUN.parent
        kareler = list(manifest.get("kare") or [])
    else:
        manifest = json.loads(DEMO.read_text(encoding="utf-8"))
        kok = DEMO.parent.parent
        kareler = [k for k in manifest.get("kare") or [] if k.get("grup") == ad]
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    sonuc = _oturum(ad, kareler, kok)
    from vision.pul_performans import oturum_olcum

    sonuc["donanim"] = kimlik()
    sonuc["fiziksel_kamera_testi"] = False
    sonuc["olcum"] = oturum_olcum(sonuc.get("kareler") or [], time.perf_counter() - t0, cpu0)
    _ONBELLEK[ad] = sonuc
    return sonuc


def _oturum(ad, kareler, kok):
    modul, net = _modul()
    profil = profil_al()
    recete = test_recetesi()
    bag = KararBaglanti(recete)
    gozlemler = []
    son_plan = None
    son_karar = None
    kayitlar = []
    talep_iz = TalepIz()
    t0 = time.perf_counter()
    for sira, kare in enumerate(olay_sirasi(kareler)):
        yol = kok / kare["dosya"]
        goruntu = cv.imread(str(yol))
        if goruntu is None:
            raise FileNotFoundError(str(yol))
        olay = kare.get("olay") or ("RECHECK" if sira >= 2 else "OBSERVE")
        cerceve = {
            "session_id": "v20-pul-demo-{0}".format(ad),
            "frame_id": Path(kare["dosya"]).stem,
            "timestamp_ms": (sira + 1) * 1000,
            "event_type": olay,
            "yuva_profil": profil,
        }
        bas = time.perf_counter()
        satir = modul.gozlem(cerceve, goruntu)
        sure = (time.perf_counter() - bas) * 1000
        gozlem = uyarla(
            satir,
            decision_point_id="T{0:02d}".format(sira + 1),
            source="representative",
            image={"width": int(goruntu.shape[1]), "height": int(goruntu.shape[0])},
            session_id=cerceve["session_id"],
            event_type=olay,
            timestamp_ms=cerceve["timestamp_ms"],
            frame_id=cerceve["frame_id"],
        )
        karar = bag.karar(gozlem)
        plan = kurtar(recete, karar, ortam="test", plan_id=cerceve["session_id"])
        if son_plan is None and plan.mesaj is not None and plan.mesaj.get("status") == "PLAN_FOUND":
            son_plan = plan
        yuva = ((modul.son_yuva or {}).get("yuvalar") or {}).get("washer") or {}
        kutular = []
        for aday in getattr(modul, "son_kutular", []) or []:
            kutular.append(
                {
                    "sinif": aday.get("name"),
                    "guven": round(float(aday.get("confidence") or 0), 4),
                    "kutu": aday.get("bbox"),
                }
            )
        bulgular = karar.get("findings") or []
        kayitlar.append(
            {
                "dosya": Path(kare["dosya"]).name,
                "yol": str(yol),
                "kare": sira + 1,
                "olay": olay,
                "sure_ms": round(sure, 2),
                "yolo": kutular,
                "roi": yuva.get("roi"),
                "yuva": {
                    "durum": yuva.get("durum"),
                    "gerekce": yuva.get("gerekce"),
                    "skor": yuva.get("skor"),
                    "esik": yuva.get("esik"),
                    "celiski": yuva.get("celiski"),
                    "yontem": yuva.get("secilen_yontem"),
                },
                "gozlem": [
                    {
                        "part_id": p.get("part_id"),
                        "visibility": p.get("visibility"),
                        "confidence": p.get("confidence"),
                        "assembly_state": None,
                    }
                    for p in gozlem.get("parts") or []
                ],
                "parca": [
                    {
                        "part_id": p.get("part_id"),
                        "assembly_state": p.get("assembly_state"),
                        "visibility": p.get("visibility"),
                    }
                    for p in karar.get("parts") or []
                ],
                "e01": [b.get("part_id") for b in bulgular if b.get("error_code") == "E01"],
                "hata": list(karar.get("error_codes") or []),
                "aciklama": [b.get("explanation") for b in bulgular if b.get("explanation")],
                "karar_noktasi": karar.get("decision_point_id"),
                "plan": None if plan.mesaj is None else plan.mesaj.get("status"),
                "plan_neden": plan.neden,
                "adimlar": (plan.mesaj or {}).get("ordered_actions") or [],
                "gozlem_talebi": talep_iz.uygula(talep(gozlem, karar, goruntu), cerceve["session_id"]),
            }
        )
        if olay == "CLOSE":
            kayitlar[-1]["aciklama"] = list(kayitlar[-1]["aciklama"]) + [
                "Bu CLOSE olayı yazılım oturumunu bitirir. Kapak görüntüsü yeniden kontrol değildir."
            ]
        for parca in kayitlar[-1]["gozlem"]:
            es = next((p for p in kayitlar[-1]["parca"] if p["part_id"] == parca["part_id"]), None)
            if es:
                parca["assembly_state"] = es.get("assembly_state")
        gozlemler.append(gozlem)
        son_karar = karar
        kod, neden_kare, gercek_kare = _dogrulama(recete, son_plan, list(gozlemler), karar)
        if olay == "CLOSE":
            kod, neden_kare, gercek_kare = None, "oturum_kapandi", False
        kayitlar[-1]["verify"] = kod
        kayitlar[-1]["verify_neden"] = neden_kare
        kayitlar[-1]["gercek_basari"] = gercek_kare
    dogrulama = None
    neden = None
    gercek = False
    for kayit in kayitlar:
        if kayit.get("olay") == "CLOSE":
            break
        if kayit.get("verify") is not None:
            dogrulama = kayit["verify"]
            neden = kayit["verify_neden"]
            gercek = kayit["gercek_basari"]
    return {
        "ad": ad,
        "baslik": SENARYOLAR[ad],
        "sentetik": True,
        "fiziksel_olcum": False,
        "o1_basari": False,
        "cikarim": "V20 CPU ONNX",
        "mod": "fixed_calibrated_roi",
        "uyari": "Sentetik demonstrasyon. Sonuç bu koşuda V20 CPU ile üretildi. Sabit kayıt değildir.",
        "verify": dogrulama,
        "verify_neden": neden,
        "gercek_basari": gercek,
        "sure_ms": round((time.perf_counter() - t0) * 1000, 1),
        "kareler": kayitlar,
        "gecmis": [
            "{0} · {1} · yuva {2} · hata {3} · plan {4}".format(
                k["dosya"],
                k["olay"],
                k["yuva"].get("durum"),
                ",".join(k["hata"]) if k["hata"] else "yok",
                k["plan"] or k["plan_neden"],
            )
            for k in kayitlar
        ],
    }
