"""Fiziksel oturum kaydı. Veri toplanmadan fiziksel bayrak açılmaz.

İnsan etiketlemesi expected.sablon.json dosyasını doldurur.
Bu modül expected.json üretmez ve hata kodu yazmaz.

    py -3 src/vision/fiziksel_kayit.py --yardim
"""

import argparse
import json
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def baslat(kok, oturum):
    klasor = Path(kok) / oturum
    if klasor.exists():
        raise FileExistsError(oturum)
    (klasor / "frames").mkdir(parents=True)
    (klasor / "olaylar").mkdir()
    (klasor / "etiket").mkdir()
    simdi = _simdi_ms()
    manifest = {
        "role": "physical_collection",
        "session_id": oturum,
        "physical_data_collected": False,
        "camera": False,
        "resmi_skor": False,
        "sessions": [oturum],
        "frames": [],
        "events": [],
        "baslangic_ms": simdi,
        "bitis_ms": None,
        "bitti": False,
    }
    _yaz(klasor / "manifest.json", manifest)
    _yaz(
        klasor / "gerceklesen.json",
        {
            "role": "actual_only",
            "session_id": oturum,
            "resmi_sonuc": False,
            "physical_data_collected": False,
            "kararlar": [],
            "not": "Karar motoru çıktısıdır. İnsan etiketi değildir ve expected.json yerine geçmez.",
        },
    )
    _yaz(
        klasor / "expected.sablon.json",
        {
            "role": "evaluation_only",
            "session_id": oturum,
            "decision_points": [],
            "not": "İnsan etiketler. Model çıktısından doldurulmaz. physical_data_collected true yapılmadan resmî skor yazılmaz.",
        },
    )
    return klasor


def olay_kaydet(klasor, kayit):
    manifest = _oku(klasor)
    if manifest.get("bitti") is True:
        raise RuntimeError("oturum_bitti")
    if manifest.get("physical_data_collected") is True:
        raise RuntimeError("bayrak_kilitli")
    gerekli = ("decision_point_id", "timestamp_ms", "event_type")
    if any(alan not in kayit for alan in gerekli):
        raise ValueError("olay_eksik")
    if kayit["event_type"] not in ("OBSERVE", "INSTALL", "REMOVE", "CHANGE", "CLOSE", "RECHECK"):
        raise ValueError("olay_yok")
    if type(kayit["timestamp_ms"]) is not int or kayit["timestamp_ms"] < 0:
        raise ValueError("zaman_gecersiz")
    manifest["events"].append(
        {
            "decision_point_id": kayit["decision_point_id"],
            "timestamp_ms": kayit["timestamp_ms"],
            "event_type": kayit["event_type"],
            "frame_id": kayit.get("frame_id"),
        }
    )
    _yaz(Path(klasor) / "manifest.json", manifest)
    _yaz(Path(klasor) / "olaylar" / "{0}.json".format(kayit["decision_point_id"]), kayit)
    return manifest


def kare_kaydet(klasor, indeks=0, zaman_ms=None):
    """Kamera açılırsa tek PNG yazar. Açılmazsa dosya ve fiziksel bayrak üretmez."""
    from vision.kamera_durum import kamera_durumu

    durum = kamera_durumu(indeks)
    if not durum["bagli"]:
        return {"yazildi": False, "neden": durum["neden"], "physical_data_collected": False}
    manifest = _oku(klasor)
    if manifest.get("bitti") is True:
        raise RuntimeError("oturum_bitti")
    ad = "frame_{0:03d}.png".format(len(manifest["frames"]) + 1)
    from vision.capture import capture

    capture(indeks, Path(klasor) / "frames" / ad)
    damga = zaman_ms if type(zaman_ms) is int else _oturum_zamani(manifest)
    manifest["frames"].append({"ad": ad, "timestamp_ms": damga, "camera_index": indeks})
    manifest["camera"] = True
    manifest["physical_data_collected"] = False
    _yaz(Path(klasor) / "manifest.json", manifest)
    return {"yazildi": True, "kare": ad, "timestamp_ms": damga, "physical_data_collected": False}


def demo_kaydet(klasor, indeks=0, kare_sayisi=30):
    from vision.demo_kayit import demo_video

    hedef = Path(klasor) / "demo.avi"
    sonuc = demo_video(hedef, indeks=indeks, kare_sayisi=kare_sayisi)
    manifest = _oku(klasor)
    manifest["demo"] = sonuc
    manifest["physical_data_collected"] = False
    _yaz(Path(klasor) / "manifest.json", manifest)
    return sonuc


def video_kareleri(klasor, video, limit=30):
    """Var olan video dosyasından kare yazar. Dosya yoksa kare uydurmaz."""
    import cv2 as cv

    yol = Path(video)
    if not yol.is_file():
        return {"yazildi": False, "neden": "video_yok", "physical_data_collected": False}
    manifest = _oku(klasor)
    if manifest.get("bitti") is True:
        raise RuntimeError("oturum_bitti")
    cap = cv.VideoCapture(str(yol))
    if not cap.isOpened():
        return {"yazildi": False, "neden": "video_acilmadi", "physical_data_collected": False}
    yazilan = []
    while len(yazilan) < limit:
        ok, goruntu = cap.read()
        if not ok or goruntu is None:
            break
        ad = "frame_{0:03d}.png".format(len(manifest["frames"]) + 1)
        hedef = Path(klasor) / "frames" / ad
        if not cv.imwrite(str(hedef), goruntu):
            break
        zaman = int(cap.get(cv.CAP_PROP_POS_MSEC) or 0)
        manifest["frames"].append({"ad": ad, "timestamp_ms": zaman, "kaynak": yol.name})
        yazilan.append(ad)
    cap.release()
    manifest["physical_data_collected"] = False
    manifest["camera"] = False
    _yaz(Path(klasor) / "manifest.json", manifest)
    return {"yazildi": bool(yazilan), "kareler": yazilan, "physical_data_collected": False}


def tekrar_oynat(klasor):
    """Kayıtlı kareleri sırayla listeler. Yeni çıkarım veya etiket üretmez."""
    manifest = _oku(klasor)
    kareler = []
    for kayit in manifest.get("frames") or []:
        ad = kayit["ad"] if isinstance(kayit, dict) else kayit
        yol = Path(klasor) / "frames" / ad
        kareler.append(
            {
                "ad": ad,
                "var": yol.is_file(),
                "timestamp_ms": kayit.get("timestamp_ms") if isinstance(kayit, dict) else None,
            }
        )
    return {
        "session_id": manifest.get("session_id"),
        "physical_data_collected": False,
        "kareler": kareler,
        "olaylar": list(manifest.get("events") or []),
        "demo": (Path(klasor) / "demo.avi").is_file(),
    }


def insan_etiketi(klasor, kayit):
    """Bağımsız etiket. Model çıktısından doldurulmaz ve expected.json yazılmaz."""
    if not isinstance(kayit, dict) or "decision_point_id" not in kayit:
        raise ValueError("etiket_eksik")
    if any(alan in kayit for alan in ("error_codes", "expected_error_codes", "producer")):
        raise ValueError("etiket_karar_iceremez")
    hedef = Path(klasor) / "etiket" / "{0}.json".format(kayit["decision_point_id"])
    _yaz(hedef, kayit)
    return hedef


def gerceklesen_yaz(klasor, karar):
    """Gerçekleşen karar kaydı. Beklenen etiket okunmaz."""
    yol = Path(klasor) / "gerceklesen.json"
    paket = json.loads(yol.read_text(encoding="utf-8"))
    paket["kararlar"].append(
        {
            "decision_point_id": karar.get("decision_point_id"),
            "error_codes": list(karar.get("error_codes") or []),
            "risk": karar.get("risk"),
        }
    )
    paket["physical_data_collected"] = False
    paket["resmi_sonuc"] = False
    _yaz(yol, paket)
    return paket


def bitir(klasor):
    manifest = _oku(klasor)
    manifest["physical_data_collected"] = False
    manifest["bitti"] = True
    manifest["bitis_ms"] = _simdi_ms()
    _yaz(Path(klasor) / "manifest.json", manifest)
    return manifest


def _oturum_zamani(manifest):
    bas = manifest.get("baslangic_ms")
    if type(bas) is not int:
        return 0
    return max(0, _simdi_ms() - bas)


def _simdi_ms():
    return int(time.time() * 1000)


def _oku(klasor):
    return json.loads((Path(klasor) / "manifest.json").read_text(encoding="utf-8"))


def _yaz(yol, kayit):
    Path(yol).write_text(json.dumps(kayit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    ayristirici = argparse.ArgumentParser(description="Fiziksel montaj kaydı. Bayraklar kapalı kalır.")
    ayristirici.add_argument("--kok", default="kayitlar/fiziksel")
    ayristirici.add_argument("--oturum")
    ayristirici.add_argument("--baslat", action="store_true")
    ayristirici.add_argument("--kare", action="store_true")
    ayristirici.add_argument("--olay")
    ayristirici.add_argument("--nokta", default="T01")
    ayristirici.add_argument("--zaman", type=int)
    ayristirici.add_argument("--bitir", action="store_true")
    ayristirici.add_argument("--oynat", action="store_true")
    ayristirici.add_argument("--demo", action="store_true")
    ayristirici.add_argument("--kamera", type=int, default=0)
    ayristirici.add_argument("--yardim", action="store_true")
    arg = ayristirici.parse_args(argv)
    if arg.yardim or not arg.oturum:
        print("py -3 src/vision/fiziksel_kayit.py --oturum session_001 --baslat")
        print("py -3 src/vision/fiziksel_kayit.py --oturum session_001 --kare")
        print("py -3 src/vision/fiziksel_kayit.py --oturum session_001 --olay OBSERVE --nokta T01 --zaman 1000")
        print("py -3 src/vision/fiziksel_kayit.py --oturum session_001 --demo")
        print("py -3 src/vision/fiziksel_kayit.py --oturum session_001 --oynat")
        print("py -3 src/vision/fiziksel_kayit.py --oturum session_001 --bitir")
        return 0
    klasor = Path(arg.kok) / arg.oturum
    if arg.baslat:
        print(baslat(arg.kok, arg.oturum))
        return 0
    if not klasor.is_dir():
        raise SystemExit("oturum yok")
    if arg.kare:
        print(json.dumps(kare_kaydet(klasor, arg.kamera, arg.zaman), ensure_ascii=False))
    if arg.olay:
        zaman = arg.zaman if arg.zaman is not None else _oturum_zamani(_oku(klasor))
        print(json.dumps(olay_kaydet(klasor, {"decision_point_id": arg.nokta, "timestamp_ms": zaman, "event_type": arg.olay}), ensure_ascii=False))
    if arg.demo:
        print(json.dumps(demo_kaydet(klasor, arg.kamera), ensure_ascii=False))
    if arg.oynat:
        print(json.dumps(tekrar_oynat(klasor), ensure_ascii=False, indent=2))
    if arg.bitir:
        print(json.dumps(bitir(klasor), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
