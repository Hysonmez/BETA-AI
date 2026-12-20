"""Ayri insan inceleme kuyrugu. Onceki 13 kayit ve expected.json yazilmaz."""

import json
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
KOYRUK = KOK / "gelistirme" / "karar-inceleme"
KAYIT = KOK / "gelistirme" / "dogrulama" / "inceleme_kayit.json"
ONCEKI = KOK / "gelistirme" / "dogrulama" / "kayit.json"
ONCELIK = KOK / "gelistirme" / "dogrulama" / "oncelik_liste.json"
PARCA_REF = KOK / "gelistirme" / "dogrulama" / "parca_referans"
DURUMLAR = ("var", "yok", "gorunmuyor", "belirsiz")
KAPAK = ("acik", "kapali", "belirsiz")
PARCALAR = ("mil", "rulman", "pul", "segman", "kapak")
KODLAR = ("E01", "E02", "E03", "E04")
SINIF_PARCA = {1: "rulman", 2: "pul", 3: "segman"}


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
    if not KOYRUK.is_dir():
        return sonuc
    klasorler = sorted(p for p in KOYRUK.iterdir() if p.is_dir())
    klasorler.sort(key=lambda p: (p.name != "yeniden_k03_eksik_pul", p.name))
    for klasor in klasorler:
        manifest = _oku(klasor / "manifest.json", {})
        frames = klasor / "frames"
        kareler = []
        if frames.is_dir():
            kareler = sorted(
                p.name for p in frames.iterdir()
                if p.suffix.lower() == ".jpg"
                and "_karsilastirma" not in p.name
                and "_isaret" not in p.name
                and p.name != "dort_kare.jpg"
            )
        sonuc.append({
            "session_id": manifest.get("session_id") or klasor.name,
            "klasor": klasor.name,
            "senaryo": manifest.get("senaryo"),
            "kareler": kareler,
            "physical_data_collected": False,
        })
    return sonuc


def oncelik_oturumlar():
    """Ayri oncelik listesi. 319 karelik kuyrugu degistirmez."""
    paket = _oku(ONCELIK, {})
    tam = {oturum["klasor"]: oturum for oturum in oturumlar()}
    sonuc = []
    for satir in paket.get("oturumlar") or []:
        klasor = satir.get("klasor")
        kaynak = tam.get(klasor)
        if kaynak is None:
            continue
        kareler = list(kaynak["kareler"])
        if list(satir.get("kareler") or []) != kareler:
            kareler = list(kaynak["kareler"])
        sonuc.append({
            "session_id": kaynak["session_id"],
            "klasor": klasor,
            "senaryo": satir.get("senaryo") or kaynak.get("senaryo"),
            "neden": satir.get("neden"),
            "kareler": kareler,
            "physical_data_collected": False,
        })
    return sonuc


def onceki_etiketler():
    """Onceki 13 insan kaydi. Yeni inceleme etiketi olarak kopyalanmaz."""
    kayit = _oku(ONCEKI, {"kareler": {}}).get("kareler") or {}
    sonuc = {}
    for anahtar, deger in kayit.items():
        if not isinstance(deger, dict) or deger.get("kaynak") != "insan":
            continue
        sonuc[anahtar] = deger
        if anahtar.startswith("session_k03_eksik_pul/"):
            sonuc["yeniden_k03_eksik_pul/" + anahtar.split("/", 1)[1]] = deger
    return sonuc


def kare_yolu(klasor, dosya):
    if not isinstance(klasor, str) or not isinstance(dosya, str):
        return None
    if any(parca in klasor or parca in dosya for parca in ("/", "\\", "..")):
        return None
    yol = (KOYRUK / klasor / "frames" / dosya).resolve()
    try:
        yol.relative_to(KOYRUK.resolve())
    except ValueError:
        return None
    if not yol.is_file() or yol.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        return None
    return yol


def kayit_oku():
    return _oku(KAYIT, {"kareler": {}})


def _tamam(kayit):
    if not isinstance(kayit, dict) or kayit.get("kaynak") != "insan":
        return False
    if any(kayit.get(ad) not in DURUMLAR for ad in PARCALAR):
        return False
    if kayit.get("kapak_durumu") not in KAPAK or kayit.get("sira_kaniti") not in ("var", "yok", "belirsiz"):
        return False
    kodlar = kayit.get("error_codes")
    return isinstance(kodlar, list) and all(kod in KODLAR for kod in kodlar)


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
    if not _tamam(kayit):
        return {"ok": False, "neden": "alan_eksik"}
    mevcut = kayit_oku()
    mevcut.setdefault("kareler", {})
    mevcut["kareler"]["{0}/{1}".format(klasor, dosya)] = kayit
    KAYIT.parent.mkdir(parents=True, exist_ok=True)
    KAYIT.write_text(json.dumps(mevcut, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "kayit": kayit}


def tamamla():
    """Yalniz inceleme kuyrugu tamamlaninca expected.json yazar. Eski 13 kayda dokunmaz."""
    mevcut = kayit_oku().get("kareler") or {}
    yazilan = []
    for oturum in oturumlar():
        noktalar = []
        for sira, dosya in enumerate(oturum["kareler"], start=1):
            kayit = mevcut.get("{0}/{1}".format(oturum["klasor"], dosya))
            if not _tamam(kayit):
                return {"ok": False, "neden": "insan_dogrulamasi_eksik", "eksik": "{0}/{1}".format(oturum["klasor"], dosya)}
            sahne = _oku(KOYRUK / oturum["klasor"] / "sahne_kaydi.json", {})
            olay = "OBSERVE"
            for satir in sahne.get("kareler") or []:
                if satir.get("frame_id") == dosya or satir.get("kare") == dosya:
                    olay = satir.get("olay") or "OBSERVE"
            noktalar.append({
                "decision_point_id": "T{0:02d}".format(sira),
                "frame_id": dosya,
                "timestamp_ms": sira * 1000,
                "event_type": olay,
                "error_codes": list(kayit.get("error_codes") or []),
            })
        hedef = KOYRUK / oturum["klasor"] / "expected.json"
        hedef.write_text(json.dumps({
            "role": "evaluation_only",
            "session_id": oturum["session_id"],
            "decision_points": noktalar,
            "kaynak": "insan",
            "model_tahmini_expected_degildir": True,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        yazilan.append(oturum["klasor"])
    return {"ok": True, "oturumlar": yazilan}


ACILAR = ("on", "capraz15", "capraz30", "capraz45", "yakin")


def referans(klasor, dosya):
    """Parca referansi. Model tahmini degildir."""
    sahne = _oku(KOYRUK / klasor / "sahne_kaydi.json", {})
    manifest = _oku(KOYRUK / klasor / "manifest.json", {})
    kaynak = None
    for satir in sahne.get("kareler") or []:
        if satir.get("frame_id") == dosya or satir.get("kare") == dosya:
            kaynak = satir.get("kaynak")
    adaylar = []
    dort = kare_yolu(klasor, "dort_kare.jpg")
    isaret = kare_yolu(klasor, dosya.replace(".jpg", "_isaret.jpg"))
    kars = kare_yolu(klasor, dosya.replace(".jpg", "_karsilastirma.jpg"))
    if kars:
        adaylar.append({"ad": "karsilastirma", "dosya": kars.name})
    if isaret:
        adaylar.append({"ad": "isaret", "dosya": isaret.name})
    if dort:
        adaylar.append({"ad": "dort_kare", "dosya": dort.name})
    if isinstance(kaynak, str) and kaynak.startswith("gelistirme/v21/"):
        adaylar.append({"ad": "kalibrasyon_bos", "yol": "gelistirme/v21/sabit-roi/kalibrasyon/k03_pul_bos_L0.jpg"})
        adaylar.append({"ad": "kalibrasyon_dolu", "yol": "gelistirme/v21/sabit-roi/kalibrasyon/k03_pul_dolu_L0.jpg"})
    kamera = manifest.get("kamera")
    if kamera is None and isinstance(kaynak, str):
        ad = Path(kaynak).name
        if len(ad) >= 3 and ad.startswith("c") and ad[1:3].isdigit():
            kamera = int(ad[1:3])
    if isinstance(kamera, int) and 0 <= kamera < len(ACILAR):
        kok = "gelistirme/v20/on-gorunum/referans/t17/{0}".format(ACILAR[kamera])
        for ad in ("dolu", "bos_pul", "bos_segman"):
            yol = KOK / kok / (ad + ".jpg")
            if yol.is_file():
                adaylar.append({"ad": "t17_" + ad, "yol": kok + "/" + ad + ".jpg"})
    return {"kaynak": kaynak, "referanslar": adaylar, "model_tahmini": False}


def _kamera(klasor, dosya):
    manifest = _oku(KOYRUK / klasor / "manifest.json", {})
    sahne = _oku(KOYRUK / klasor / "sahne_kaydi.json", {})
    kamera = manifest.get("kamera")
    kaynak = None
    for satir in sahne.get("kareler") or []:
        if satir.get("frame_id") == dosya or satir.get("kare") == dosya:
            kaynak = satir.get("kaynak")
            if kamera is None and isinstance(satir.get("kamera"), int):
                kamera = satir.get("kamera")
    if kamera is None and isinstance(kaynak, str):
        ad = Path(kaynak).name
        if len(ad) >= 3 and ad.startswith("c") and ad[1:3].isdigit():
            kamera = int(ad[1:3])
        klasor_adi = Path(kaynak).parent.name
        if kamera is None and len(klasor_adi) >= 3 and klasor_adi.startswith("c") and klasor_adi[1:3].isdigit():
            kamera = int(klasor_adi[1:3])
    return kamera, kaynak, sahne


def _yolo_kutu(etiket_yolu, sinif):
    if not etiket_yolu.is_file():
        return None
    for satir in etiket_yolu.read_text(encoding="utf-8").splitlines():
        parca = satir.split()
        if len(parca) < 5:
            continue
        try:
            if int(float(parca[0])) != sinif:
                continue
            cx, cy, w, h = (float(parca[1]), float(parca[2]), float(parca[3]), float(parca[4]))
        except ValueError:
            continue
        return cx, cy, w, h
    return None


def _kirp_kaydet(kaynak, hedef, kutu, normalize=True):
    try:
        import cv2
    except ImportError:
        return None
    goruntu = cv2.imread(str(kaynak))
    if goruntu is None:
        return None
    h, w = goruntu.shape[:2]
    if normalize:
        cx, cy, bw, bh = kutu
        x1 = int(max(0, (cx - bw / 2.0) * w - 18))
        y1 = int(max(0, (cy - bh / 2.0) * h - 18))
        x2 = int(min(w, (cx + bw / 2.0) * w + 18))
        y2 = int(min(h, (cy + bh / 2.0) * h + 18))
    else:
        x, y, bw, bh = kutu
        x1 = int(max(0, x - 18))
        y1 = int(max(0, y - 18))
        x2 = int(min(w, x + bw + 18))
        y2 = int(min(h, y + bh + 18))
    if x2 <= x1 or y2 <= y1:
        return None
    hedef.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(hedef), goruntu[y1:y2, x1:x2]):
        return None
    return hedef


def _k03_kutu(sahne, ad):
    for satir in sahne.get("kareler") or []:
        kutu = satir.get(ad)
        if isinstance(kutu, list) and len(kutu) == 4:
            return kutu
    return None


def parca_referans(klasor, dosya):
    """Pul, segman ve rulman referanslarini ayri gosterir. Model tahmini degildir."""
    if kare_yolu(klasor, dosya) is None:
        return {"ok": False, "neden": "kare_yok", "model_tahmini": False}
    kamera, kaynak, sahne = _kamera(klasor, dosya)
    parcalar = {}
    notlar = []
    if isinstance(kaynak, str) and kaynak.startswith("gelistirme/v21/"):
        dolu = KOK / "gelistirme" / "v21" / "sabit-roi" / "kalibrasyon" / "k03_pul_dolu_L0.jpg"
        kutular = {
            "pul": _k03_kutu(sahne, "pul_blender_kutusu"),
            "segman": _k03_kutu(sahne, "segman_blender_kutusu"),
            "rulman": _k03_kutu(sahne, "rulman_blender_kutusu"),
        }
        for ad, kutu in kutular.items():
            hedef = PARCA_REF / "k03_{0}.jpg".format(ad)
            if kutu and dolu.is_file():
                yazilan = hedef if hedef.is_file() else _kirp_kaydet(dolu, hedef, kutu, normalize=False)
                if yazilan:
                    parcalar[ad] = {
                        "ad": ad,
                        "yol": str(yazilan.relative_to(KOK)).replace("\\", "/"),
                        "kaynak": "gelistirme/v21/sabit-roi/kalibrasyon/k03_pul_dolu_L0.jpg",
                    }
        if "pul" not in parcalar:
            bos = "gelistirme/v21/sabit-roi/kalibrasyon/k03_pul_bos_L0.jpg"
            if (KOK / bos).is_file():
                parcalar["pul"] = {"ad": "pul", "yol": bos, "kaynak": bos}
        if "segman" not in parcalar:
            bos = "gelistirme/v21/sabit-roi/kalibrasyon/k03_segman_bos_L0.jpg"
            if (KOK / bos).is_file():
                parcalar["segman"] = {"ad": "segman", "yol": bos, "kaynak": bos}
        notlar.append("K03 kalibrasyon goruntusunden parca kirpimi. Karar girdisi degildir.")
    elif isinstance(kamera, int) and 0 <= kamera < len(ACILAR):
        kok = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t17" / ACILAR[kamera]
        goruntu = kok / "dolu.jpg"
        etiket = kok / "dolu.txt"
        for sinif, ad in SINIF_PARCA.items():
            kutu = _yolo_kutu(etiket, sinif)
            hedef = PARCA_REF / "t17_c{0:02d}_{1}.jpg".format(kamera, ad)
            if kutu and goruntu.is_file():
                yazilan = hedef if hedef.is_file() else _kirp_kaydet(goruntu, hedef, kutu, normalize=True)
                if yazilan:
                    parcalar[ad] = {
                        "ad": ad,
                        "yol": str(yazilan.relative_to(KOK)).replace("\\", "/"),
                        "kaynak": str(goruntu.relative_to(KOK)).replace("\\", "/"),
                    }
        if isinstance(kaynak, str) and "v26-senaryo" in kaynak.replace("\\", "/"):
            notlar.append("t29 cekim icin ayri referans klasoru yok. t17 ayni kamera acisi gorunum referansidir.")
        else:
            notlar.append("t17 ayni kamera acisi parca referansi. Karar girdisi degildir.")
    return {
        "ok": True,
        "klasor": klasor,
        "dosya": dosya,
        "pul": parcalar.get("pul"),
        "segman": parcalar.get("segman"),
        "rulman": parcalar.get("rulman"),
        "not": notlar,
        "model_tahmini": False,
        "karar_girdisi": False,
    }
