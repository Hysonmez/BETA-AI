"""Görsel envanter ve V19 toplu test. Resmî Micro F1 değildir.

Üretim reçetesi bu dosyada VERIFIED yapılmaz. min_conf 0.5 korunur.
Aynı görüntü ikinci kanıt diye kopyalanmaz.

    py -3 src/evaluation/gorsel_dogrulama.py
"""

import hashlib
import html
import json
import statistics
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from vision.adapter import uyarla
from vision.modul import GorselModul
from vision.olcum import bellek_bayt
from vision.runtime import detect, observe, oturum_al, son_sure, tespit

SINIFLAR = ("shaft", "bearing", "washer", "circlip", "cover")
ADLAR = {"shaft": "Mil", "bearing": "Rulman", "washer": "Pul", "circlip": "Segman", "cover": "Kapak"}
UZANTI = {".jpg", ".jpeg", ".png"}
ESIK = 0.5


def envanter():
    kokler = [
        ("egitim", KOK / "training" / "v19" / "veri" / "images" / "train", "uretilmis_veya_fotograf"),
        ("dogrulama", KOK / "training" / "v19" / "veri" / "images" / "val", "uretilmis_veya_fotograf"),
        ("test", KOK / "training" / "v19" / "veri" / "images" / "test", "uretilmis_veya_fotograf"),
        ("ek_kirpim", KOK / "training" / "v19" / "ek" / "images", "kirpim"),
        ("kare119", KOK / "training" / "v19" / "kare119", "video_karesi"),
        ("test_seti_kopya", KOK / "test-seti" / "goruntuler", "test_kopyasi"),
        ("sentetik_gri", KOK / "sentetik-montaj", "sentetik_yer_tutucu"),
    ]
    kayitlar = []
    for grup, kok, tur in kokler:
        if not kok.is_dir():
            continue
        for yol in kok.rglob("*"):
            if not yol.is_file() or yol.suffix.lower() not in UZANTI:
                continue
            kayitlar.append(_dosya(grup, tur, yol))
    ozetler = {}
    for kayit in kayitlar:
        ozetler.setdefault(kayit["ozet"], []).append(kayit)
    tekrar = [
        {"ozet": ozet, "adet": len(liste), "dosyalar": [k["goreli"] for k in liste]}
        for ozet, liste in ozetler.items()
        if len(liste) > 1
    ]
    sizinti = _sizinti(kayitlar)
    sinif = _sinif_say(kayitlar)
    return {
        "resmi_sonuc": False,
        "toplam": len(kayitlar),
        "gruplar": _say(kayitlar, "grup"),
        "turler": _say(kayitlar, "tur"),
        "etiket_yok": sum(1 for kayit in kayitlar if not kayit["etiket"]),
        "sinif_kutulari": sinif,
        "tekrar_ozet_sayisi": len(tekrar),
        "tekrarlar": tekrar[:40],
        "sizinti": sizinti,
        "senaryo": _senaryo(kayitlar),
        "not": "Fiziksel sıralı redüktör oturumu bu klasörlerde yok. Gri sentetik kareler yer tutucudur.",
    }


def yolo_test():
    """Yalnız ayrılmış test görüntüleri. Eğitim görüntüsü performans diye ölçülmez."""
    kok = KOK / "test-seti" / "goruntuler"
    etiket_kok = KOK / "test-seti" / "etiketler"
    model = KOK / "model" / "v19_best.onnx"
    oturum = oturum_al(str(model), "cpu")
    modul = GorselModul(model)
    uretim = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
    test = test_recetesi()
    import cv2 as cv

    dogru = {ad: 0 for ad in SINIFLAR}
    fazla = {ad: 0 for ad in SINIFLAR}
    kacan = {ad: 0 for ad in SINIFLAR}
    etiket_var = {ad: 0 for ad in SINIFLAR}
    unknown_neden = {"etikette_yok": 0, "esik_alti": 0, "tespit_yok": 0, "gorundu": 0}
    yolo_ms = []
    on_ms = []
    son_ms = []
    karar_ms = []
    toplam_ms = []
    guvenler = {ad: [] for ad in SINIFLAR}
    kareler = []
    kutu_kok = KOK / "cikti" / "gorsel-kutular"
    kutu_kok.mkdir(parents=True, exist_ok=True)
    cizilen = 0
    for yol in sorted(kok.iterdir()):
        if yol.suffix.lower() not in UZANTI:
            continue
        etiket_yol = etiket_kok / (yol.stem + ".txt")
        goruntu = cv.imread(str(yol))
        if goruntu is None or not etiket_yol.is_file():
            kareler.append({"dosya": yol.name, "okundu": False})
            continue
        yukseklik, genislik = goruntu.shape[:2]
        etiket = _yolo_etiket(etiket_yol, genislik, yukseklik)
        for sinif, _kutu in etiket:
            etiket_var[sinif] += 1
        bas = time.perf_counter()
        tahmin = tespit(oturum, goruntu, ESIK)
        parca = son_sure()
        yolo_sure = parca["yolo_ms"]
        eslesme = _esle(etiket, tahmin)
        for aday in tahmin:
            if aday["name"] in guvenler:
                guvenler[aday["name"]].append(float(aday["confidence"]))
        for sinif in SINIFLAR:
            dogru[sinif] += eslesme[sinif]["dogru"]
            fazla[sinif] += eslesme[sinif]["fazla"]
            kacan[sinif] += eslesme[sinif]["kacan"]
        karar_bas = time.perf_counter()
        uc = _tek_kare(modul, yol, uretim, test, genislik, yukseklik, goruntu, tahmin)
        karar_sure = (time.perf_counter() - karar_bas) * 1000
        toplam = (time.perf_counter() - bas) * 1000
        neden = _rulman_neden(oturum, goruntu, etiket, tahmin)
        unknown_neden[neden] += 1
        yolo_ms.append(yolo_sure)
        on_ms.append(parca["on_islem_ms"])
        son_ms.append(parca["son_islem_ms"])
        karar_ms.append(karar_sure)
        toplam_ms.append(toplam)
        kayit = {
            "dosya": yol.name,
            "okundu": True,
            "genislik": genislik,
            "yukseklik": yukseklik,
            "etiket": [{"sinif": sinif, "kutu": [round(v, 1) for v in kutu]} for sinif, kutu in etiket],
            "tespit": [
                {"sinif": aday["name"], "guven": round(float(aday["confidence"]), 4), "kutu": aday["bbox"]}
                for aday in tahmin
            ],
            "dogru": {sinif: eslesme[sinif]["dogru"] for sinif in SINIFLAR},
            "fazla": {sinif: eslesme[sinif]["fazla"] for sinif in SINIFLAR},
            "kacan": {sinif: eslesme[sinif]["kacan"] for sinif in SINIFLAR},
            "rulman_neden": neden,
            "on_islem_ms": round(parca["on_islem_ms"], 2),
            "yolo_ms": round(yolo_sure, 2),
            "son_islem_ms": round(parca["son_islem_ms"], 2),
            "karar_ms": round(karar_sure, 2),
            "toplam_ms": round(toplam, 2),
            "gozlem": uc["gozlem"],
            "uretim": uc["uretim"],
            "test_recetesi": uc["test"],
        }
        kareler.append(kayit)
        if cizilen < 24 and (eslesme["bearing"]["kacan"] or sum(eslesme[s]["kacan"] for s in SINIFLAR) == 0 and cizilen < 6):
            _ciz(cv, goruntu, etiket, tahmin, kutu_kok / (yol.stem + ".jpg"))
            kayit["cizim"] = "gorsel-kutular/" + yol.stem + ".jpg"
            cizilen += 1
    return {
        "resmi_sonuc": False,
        "o1_olcumu": False,
        "olcum_yeri": "gelistirme_bilgisayari",
        "model": "model/v19_best.onnx",
        "esik": ESIK,
        "kare": len(kareler),
        "sinif": {
            ad: _f1(dogru[ad], fazla[ad], kacan[ad], etiket_var[ad]) for ad in SINIFLAR
        },
        "rulman_unknown": unknown_neden,
        "guven": {ad: _guven(guvenler[ad]) for ad in SINIFLAR},
        "sure": {
            "on_islem_ms": _sure(on_ms),
            "yolo_ms": _sure(yolo_ms),
            "son_islem_ms": _sure(son_ms),
            "karar_ms": _sure(karar_ms),
            "toplam_ms": _sure(toplam_ms),
            "cikarim_fps": round(1000 / statistics.fmean(toplam_ms), 2) if toplam_ms else None,
            "oynatma_fps": None,
            "ram_bayt": bellek_bayt(),
            "olcum_yeri": "gelistirme_bilgisayari",
            "o1_olcumu": False,
        },
        "kareler": kareler,
        "not": "Tek kare montaj kararı değildir. Üretim reçetesi doğrulanmadığı için hata kodu beklenmez.",
    }


def html_rapor(env, yolo):
    satirlar = []
    for ad in SINIFLAR:
        sinif = yolo["sinif"][ad]
        satirlar.append(
            "<tr><td>{0}</td><td>{1}</td><td>{2}</td><td>{3}</td><td>{4}</td><td>{5}</td></tr>".format(
                ADLAR[ad], sinif["etiket"], sinif["dogru"], sinif["fazla"], sinif["kacan"], _yazi(sinif["f1"])
            )
        )
    kartlar = []
    for kayit in yolo["kareler"]:
        if not kayit.get("cizim"):
            continue
        kartlar.append(
            "<figure><img src=\"{0}\" alt=\"\"><figcaption>{1}<br>Rulman: {2}</figcaption></figure>".format(
                html.escape(kayit["cizim"]), html.escape(kayit["dosya"]), html.escape(kayit["rulman_neden"])
            )
        )
    govde = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>DUP4 görsel doğrulama</title>
<style>
body {{ font-family: Segoe UI, sans-serif; margin: 1.5rem; background: #f6f3ee; color: #1b1a17; }}
table {{ border-collapse: collapse; background: white; }}
td, th {{ border: 1px solid #ddd; padding: 0.35rem 0.6rem; text-align: left; }}
.galeri {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 0.8rem; }}
figure {{ margin: 0; background: white; padding: 0.4rem; }}
img {{ width: 100%; height: auto; }}
.uyari {{ background: #f8efe4; padding: 0.8rem; }}
</style></head><body>
<h1>Görsel tabanlı doğrulama</h1>
<p class="uyari">Bu sayfa geliştirme bilgisayarındaki V19 testidir. O1 ölçümü ve resmî Micro F1 değildir. Üretim reçetesi doğrulanmamıştır.</p>
<h2>Envanter</h2>
<p>Toplam görüntü: {toplam}. Etiketi olmayan: {etiketsiz}. Tekrarlayan özet: {tekrar}.</p>
<pre>{grup}</pre>
<h2>Test kümesi sınıf performansı</h2>
<p>Eşik 0.5. IoU 0.5. Kare sayısı {kare}.</p>
<table><thead><tr><th>Sınıf</th><th>Etiket</th><th>Doğru</th><th>Fazla</th><th>Kaçan</th><th>F1</th></tr></thead>
<tbody>{satir}</tbody></table>
<h2>Rulman</h2>
<pre>{rulman}</pre>
<h2>Süre</h2>
<pre>{sure}</pre>
<h2>Senaryo uygunluğu</h2>
<pre>{senaryo}</pre>
<h2>Karşılaştırmalı kutular</h2>
<p>Yeşil tahmin, turuncu etiket. Aynı dosya ikinci kanıt olarak çoğaltılmadı.</p>
<div class="galeri">{kart}</div>
</body></html>
""".format(
        toplam=env["toplam"],
        etiketsiz=env["etiket_yok"],
        tekrar=env["tekrar_ozet_sayisi"],
        grup=html.escape(json.dumps({"gruplar": env["gruplar"], "turler": env["turler"], "sizinti": env["sizinti"]}, ensure_ascii=False, indent=2)),
        kare=yolo["kare"],
        satir="".join(satirlar),
        rulman=html.escape(json.dumps(yolo["rulman_unknown"], ensure_ascii=False, indent=2)),
        sure=html.escape(json.dumps(yolo["sure"], ensure_ascii=False, indent=2)),
        senaryo=html.escape(json.dumps(env["senaryo"], ensure_ascii=False, indent=2)),
        kart="".join(kartlar),
    )
    hedef = KOK / "cikti" / "gorsel-rapor.html"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(govde, encoding="utf-8")
    return hedef


def _dosya(grup, tur, yol):
    ozet = hashlib.sha256(yol.read_bytes()).hexdigest()
    etiket = _etiket_yolu(yol)
    siniflar = []
    if etiket is not None and etiket.is_file() and etiket.stat().st_size:
        for satir in etiket.read_text(encoding="utf-8").splitlines():
            if satir.strip():
                siniflar.append(SINIFLAR[int(satir.split()[0])])
    return {
        "grup": grup,
        "tur": _tur(yol, tur),
        "goreli": str(yol.relative_to(KOK)).replace("\\", "/"),
        "govde": yol.stem.lower(),
        "ozet": ozet,
        "etiket": etiket is not None and etiket.is_file(),
        "siniflar": siniflar,
    }


def _tur(yol, varsayilan):
    ad = yol.name.lower()
    if "sentetik-montaj" in str(yol).replace("\\", "/"):
        return "sentetik_yer_tutucu"
    if ad.startswith("s59") or "yesil" in ad:
        return "uretilmis_konsept"
    if ad.startswith("v1_kare"):
        return "video_karesi"
    if ad.startswith("p"):
        return "parca_kolaji"
    return varsayilan


def _etiket_yolu(yol):
    parcalar = list(yol.parts)
    if "images" in parcalar:
        parcalar[parcalar.index("images")] = "labels"
        return Path(*parcalar).with_suffix(".txt")
    if yol.parent.name == "goruntuler":
        return yol.parent.parent / "etiketler" / (yol.stem + ".txt")
    return None


def _say(kayitlar, alan):
    sonuc = {}
    for kayit in kayitlar:
        sonuc[kayit[alan]] = sonuc.get(kayit[alan], 0) + 1
    return sonuc


def _sinif_say(kayitlar):
    sonuc = {ad: 0 for ad in SINIFLAR}
    for kayit in kayitlar:
        if kayit["grup"] in ("test_seti_kopya", "sentetik_gri"):
            continue
        for sinif in kayit["siniflar"]:
            sonuc[sinif] += 1
    return sonuc


def _sizinti(kayitlar):
    bolum = {}
    for kayit in kayitlar:
        if kayit["grup"] not in ("egitim", "dogrulama", "test"):
            continue
        bolum.setdefault(kayit["ozet"], set()).add(kayit["grup"])
        bolum.setdefault("govde:" + kayit["govde"], set()).add(kayit["grup"])
    cakisma = []
    for anahtar, gruplar in bolum.items():
        if len(gruplar) > 1 and not anahtar.startswith("govde:"):
            cakisma.append({"ozet": anahtar, "gruplar": sorted(gruplar)})
    govde = []
    for anahtar, gruplar in bolum.items():
        if anahtar.startswith("govde:") and len(gruplar) > 1:
            govde.append({"govde": anahtar[6:], "gruplar": sorted(gruplar)})
    return {"ozet_cakismasi": cakisma, "govde_cakismasi": govde[:30], "govde_cakisma_sayisi": len(govde)}


def _senaryo(kayitlar):
    fiziksel = [kayit for kayit in kayitlar if kayit["tur"] == "fiziksel_montaj"]
    return {
        "fiziksel_sirali_oturum": len(fiziksel),
        "S01_dogru_montaj": "yok",
        "S02_eksik_mil": "yok",
        "S03_eksik_rulman": "kolajda rulman etiketi olmayan kare var; bu sıralı eksik montaj değildir",
        "S04_eksik_pul": "yok",
        "S05_eksik_segman": "yok",
        "S06_eksik_kapak": "yok",
        "S07_yanlis_konum": "yok",
        "S08_yanlis_sira": "yok",
        "S09_ortulu": "yok",
        "S10_duzeltme": "yok",
        "neden": "Mevcut kareler parça kolajı, üretilmiş konsept veya video karesidir. Aynı redüktörün sıralı montajı yoktur. Görüntü çoğaltılmadı.",
    }


def _yolo_etiket(yol, genislik, yukseklik):
    kutular = []
    for satir in yol.read_text(encoding="utf-8").splitlines():
        if not satir.strip():
            continue
        sinif, x, y, w, h = satir.split()
        cx, cy = float(x) * genislik, float(y) * yukseklik
        bw, bh = float(w) * genislik, float(h) * yukseklik
        kutular.append((SINIFLAR[int(sinif)], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
    return kutular


def _iou(a, b):
    kesisim = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    birlesim = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim else 0


def _esle(etiket, tahmin, esik=0.5):
    kalan = list(etiket)
    sonuc = {ad: {"dogru": 0, "fazla": 0, "kacan": 0} for ad in SINIFLAR}
    for aday in sorted(tahmin, key=lambda kayit: -kayit["confidence"]):
        en_iyi, secilen = 0, None
        for indeks, (sinif, kutu) in enumerate(kalan):
            if sinif != aday["name"]:
                continue
            skor = _iou(aday["bbox"], kutu)
            if skor > en_iyi:
                en_iyi, secilen = skor, indeks
        if secilen is not None and en_iyi >= esik:
            sonuc[aday["name"]]["dogru"] += 1
            kalan.pop(secilen)
        else:
            sonuc[aday["name"]]["fazla"] += 1
    for sinif, _kutu in kalan:
        sonuc[sinif]["kacan"] += 1
    return sonuc


def _rulman_neden(oturum, goruntu, etiket, tahmin):
    if any(aday["name"] == "bearing" for aday in tahmin):
        return "gorundu"
    if not any(sinif == "bearing" for sinif, _kutu in etiket):
        return "etikette_yok"
    zayif = [aday for aday in detect(oturum, goruntu, 0.3) if aday["name"] == "bearing"]
    if zayif:
        return "esik_alti"
    return "tespit_yok"


def _f1(dogru, fazla, kacan, etiket):
    payda = 2 * dogru + fazla + kacan
    return {
        "etiket": etiket,
        "dogru": dogru,
        "fazla": fazla,
        "kacan": kacan,
        "precision": round(dogru / (dogru + fazla), 4) if dogru + fazla else None,
        "recall": round(dogru / (dogru + kacan), 4) if dogru + kacan else None,
        "f1": round(2 * dogru / payda, 4) if payda else None,
    }


def _sure(degerler):
    if not degerler:
        return None
    sirali = sorted(degerler)
    indeks = min(len(sirali) - 1, max(0, int(len(sirali) * 0.95 + 0.999999) - 1))
    return {
        "adet": len(degerler),
        "ortalama_ms": round(statistics.fmean(degerler), 2),
        "p95_ms": round(sirali[indeks], 2),
    }


def _guven(degerler):
    if not degerler:
        return {"adet": 0, "ortalama": None, "en_dusuk": None, "en_yuksek": None}
    return {
        "adet": len(degerler),
        "ortalama": round(statistics.fmean(degerler), 4),
        "en_dusuk": round(min(degerler), 4),
        "en_yuksek": round(max(degerler), 4),
    }


def _tek_kare(modul, yol, uretim, test, genislik, yukseklik, goruntu, tahmin):
    cerceve = {
        "decision_point_id": "T01",
        "source": "representative",
        "image": {"width": genislik, "height": yukseklik, "path": str(yol.resolve())},
        "session_id": "gorsel-" + yol.stem,
        "event_type": "OBSERVE",
        "timestamp_ms": 1000,
        "frame_id": yol.stem,
    }
    cfg = dict(modul.ayar())
    cfg["session_id"] = cerceve["session_id"]
    cfg["min_conf"] = float(cfg.get("min_conf", ESIK))
    satir = observe(goruntu, tahmin, cfg, yol.stem, 1000, "OBSERVE")
    gozlem = uyarla(satir, decision_point_id="T01", source="representative", image=cerceve["image"], session_id=cerceve["session_id"], event_type="OBSERVE", timestamp_ms=1000, frame_id=yol.stem)
    return {
        "gozlem": [
            {
                "part_id": parca["part_id"],
                "visibility": parca["visibility"],
                "confidence": parca["confidence"],
                "bbox": parca["bbox"],
            }
            for parca in gozlem["parts"]
        ],
        "uretim": _karar_ozet(uretim, gozlem),
        "test": _karar_ozet(test, gozlem),
    }


def _karar_ozet(recete, gozlem):
    karar = KararBaglanti(recete).karar(gozlem)
    plan = kurtar(recete, karar, ortam="test" if recete.get("role") == "representative" else "production")
    return {
        "error_codes": list(karar["error_codes"]),
        "risk": karar["risk"],
        "assembly_state": {parca["part_id"]: parca["assembly_state"] for parca in karar["parts"]},
        "plan": None if plan.mesaj is None else plan.mesaj.get("status"),
        "plan_neden": plan.neden,
    }


def _ciz(cv, goruntu, etiket, tahmin, hedef):
    tuval = goruntu.copy()
    for _sinif, kutu in etiket:
        x, y, r, b = [int(round(v)) for v in kutu]
        cv.rectangle(tuval, (x, y), (r, b), (40, 140, 220), 2)
    for aday in tahmin:
        x, y, r, b = aday["bbox"]
        cv.rectangle(tuval, (x, y), (r, b), (40, 160, 70), 2)
        cv.putText(tuval, "{0} {1:.2f}".format(aday["name"], aday["confidence"]), (x, max(12, y - 4)), cv.FONT_HERSHEY_SIMPLEX, 0.4, (40, 160, 70), 1)
    cv.imwrite(str(hedef), tuval)


def _yazi(deger):
    return "yok" if deger is None else str(deger)


def main():
    env = envanter()
    yolo = yolo_test()
    ozet = {
        "resmi_sonuc": False,
        "envanter": {anahtar: env[anahtar] for anahtar in env if anahtar != "tekrarlar"},
        "yolo": {anahtar: yolo[anahtar] for anahtar in yolo if anahtar != "kareler"},
    }
    kok = KOK / "cikti"
    kok.mkdir(parents=True, exist_ok=True)
    (kok / "gorsel-envanter.json").write_text(json.dumps(env, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (kok / "gorsel-yolo.json").write_text(json.dumps(ozet["yolo"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (kok / "gorsel-kareler.jsonl").write_text(
        "".join(json.dumps(kayit, ensure_ascii=False) + "\n" for kayit in yolo["kareler"]),
        encoding="utf-8",
    )
    rapor = html_rapor(env, yolo)
    print(json.dumps({"rapor": str(rapor), "kare": yolo["kare"], "sinif": ozet["yolo"]["sinif"], "rulman": yolo["rulman_unknown"], "sure": yolo["sure"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
