"""Jüri galerisi ve kaynak bağımsızlığı. Veri setini ve modeli değiştirmez.

301 test kaydı cikti/gorsel-kareler.jsonl içindeki V19 çıktısından okunur.
Eğitimdeki sahne fotoğrafları ayrıca çıkarılır ve eğitim kaynağı diye işaretlenir.

    py -3 src/evaluation/galeri_olustur.py
"""

import json
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.gorsel_demo import SENARYOLAR, _gozlem
from evaluation.sizinti_denetimi import AILE, VIDEO
from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.modul import GorselModul

SINIFLAR = ("shaft", "bearing", "washer", "circlip", "cover")
PARCA = {
    "shaft": "shaft_1",
    "bearing": "bearing_1",
    "washer": "washer_1",
    "circlip": "circlip_1",
    "cover": "cover_1",
}
SAHNE = (
    KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_eksik_pul.png",
    KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_eksik_segman.png",
    KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_pul_ve_segman.png",
    KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_v1_kare_0035.jpg",
    KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_v2_kare_0183.jpg",
    KOK / "training" / "v19" / "veri" / "images" / "train" / "extra10_v2_kare_0258.jpg",
)


def kaynak_ailesi(stem):
    es = AILE.search(stem)
    if es:
        parca = es.group(1).lower()
        sahne = re.search(r"(s\d+|h\d+)", parca)
        return sahne.group(1).lower() if sahne else parca
    video = VIDEO.search(stem)
    if video:
        kod = video.group(1).lower()
        dizi = re.match(r"(s\d+_v\d+|v\d+)", kod)
        return (dizi.group(1) if dizi else kod) + "_video"
    if stem.lower().startswith("extra"):
        return "extra10_sahne"
    return "tek_" + stem.lower()


def uygunluk(dosya, aile, bolum):
    if bolum == "egitim":
        return {
            "uygun": False,
            "kod": "egitim_kaynagi",
            "metin": "Eğitim görseli. Dosya adı eksik parça iddiası taşısa da tek kare, görünmeyen parçayı eksik montaj yapmaz.",
        }
    if dosya == "yesil.png" or aile.startswith("tek_"):
        return {
            "uygun": False,
            "kod": "ayri_parca",
            "metin": "Parçalar bir arada monte değil. Doğru montaj veya eksik parça senaryosu değil.",
        }
    if aile.startswith("h"):
        return {
            "uygun": False,
            "kod": "tek_parca",
            "metin": "Tek parça fotoğrafı. Diğer parçaların yokluğu eksik montaj kanıtı değildir.",
        }
    if "video" in aile:
        return {
            "uygun": False,
            "kod": "video_kare",
            "metin": "Tek video karesi. Hedef redüktörün sıralı montajı değil. Aynı kare çoğaltılmaz.",
        }
    return {
        "uygun": False,
        "kod": "kolaj",
        "metin": "Aynı kolaj ailesinin ayrı duran parça düzeni. Montaj aşaması değildir.",
    }


def _tespitler(kayit):
    return [
        {
            "sinif": aday["sinif"],
            "guven": round(float(aday["guven"]), 4),
            "kutu": aday["kutu"],
        }
        for aday in kayit.get("tespit", [])
    ]


def _gorunmeyen(tespitler):
    bulunan = {aday["sinif"] for aday in tespitler}
    return [sinif for sinif in SINIFLAR if sinif not in bulunan]


def _kart(kayit, bolum, yakin, aile_yakin, video_egitim):
    dosya = kayit["dosya"]
    aile = kaynak_ailesi(Path(dosya).stem)
    tespitler = _tespitler(kayit)
    karar = uygunluk(dosya, aile, bolum)
    nedenler = []
    adi_temiz = bolum != "egitim"
    if bolum == "egitim":
        nedenler.append("eğitim bölümünde")
    if dosya in yakin:
        adi_temiz = False
        nedenler.append("bu dosyanın algısal yakın eşleşmesi: " + yakin[dosya])
    elif aile in aile_yakin:
        adi_temiz = False
        nedenler.append("ailenin bir karesinde algısal yakın eşleşme var: " + aile_yakin[aile])
    if "video" in aile or aile.startswith("v1"):
        adi_temiz = False
        nedenler.append("aynı video dizisi eğitimde var")
    if aile.startswith("s59"):
        adi_temiz = False
        nedenler.append("s59 video dizisinin başka kareleri eğitimde var")
    if aile in {"s16", "s17", "s18", "s19"}:
        nedenler.append("kolaj kardeşleri aynı kaynaktır; bağımsız oturum değildir")
    if not nedenler:
        nedenler.append("dosya adı ailesi eğitimde yok; yine de montaj oturumu sayılmaz")
    return {
        "dosya": dosya,
        "bolum": bolum,
        "yol": kayit["yol"],
        "genislik": kayit.get("genislik"),
        "yukseklik": kayit.get("yukseklik"),
        "aile": aile,
        "yolo": tespitler,
        "gorunmeyen": _gorunmeyen(tespitler),
        "gorunmeyen_anlam": "Tespit edilmedi. UNKNOWN. Eksik parça değildir.",
        "uygunluk": karar,
        "bagimsizlik": {"bagimsiz_oturum": False, "kaynak_adi_temiz": adi_temiz, "neden": nedenler},
    }


def _zincir(yollar):
    recete = test_recetesi()
    modul = GorselModul()
    kayitlar = []
    for indeks, yol in enumerate(yollar):
        _goruntu, kutular, gozlem = _gozlem(modul, yol, indeks)
        if gozlem is None:
            continue
        bag = KararBaglanti(recete)
        karar = bag.karar(gozlem)
        plan = kurtar(recete, karar, ortam="test", plan_id="juri-" + yol.stem)
        _g2, _k2, yeniden = _gozlem(modul, yol, indeks, "RECHECK")
        yeniden_karar = KararBaglanti(recete).karar(yeniden)
        dogrulama = None
        if plan.mesaj is not None:
            dogrulama = dogrula_plani(recete, plan.mesaj, [yeniden], yeniden_karar, ortam="test")
        kayitlar.append(
            {
                "dosya": yol.name,
                "yol": str(yol.resolve().relative_to(KOK)).replace("\\", "/"),
                "bolum": "egitim" if "images/train" in str(yol).replace("\\", "/") else "test",
                "aile": kaynak_ailesi(yol.stem),
                "siralama": "bagimsiz_kare",
                "yolo": [
                    {
                        "sinif": aday["name"],
                        "guven": round(float(aday["confidence"]), 4),
                        "kutu": aday["bbox"],
                        "yontem": aday.get("method"),
                    }
                    for aday in kutular
                ],
                "gozlem": [
                    {
                        "part_id": parca["part_id"],
                        "visibility": parca["visibility"],
                        "confidence": None if parca["confidence"] is None else round(float(parca["confidence"]), 4),
                    }
                    for parca in gozlem["parts"]
                ],
                "karar": {
                    "decision_point_id": karar["decision_point_id"],
                    "error_codes": list(karar["error_codes"]),
                    "risk": karar["risk"],
                    "assembly_state": {parca["part_id"]: parca["assembly_state"] for parca in karar["parts"]},
                },
                "kurtarma": {
                    "neden": plan.neden,
                    "status": None if plan.mesaj is None else plan.mesaj.get("status"),
                    "adimlar": [] if plan.mesaj is None else plan.mesaj.get("ordered_actions", []),
                },
                "yeniden": {
                    "frame_id": yeniden["frame_id"],
                    "event_type": yeniden["event_type"],
                    "ayni_kare": True,
                    "ikinci_kanit": False,
                    "error_codes": list(yeniden_karar["error_codes"]),
                    "dogrulama": None
                    if dogrulama is None
                    else {
                        "neden": dogrulama.neden,
                        "result": None if dogrulama.mesaj is None else dogrulama.mesaj.get("result"),
                    },
                },
            }
        )
    return kayitlar


def _alt_kume(kartlar, yakin):
    elenen_aile = set()
    for kart in kartlar:
        if kart["bolum"] != "test":
            continue
        if kart["dosya"] in yakin or "video" in kart["aile"] or kart["aile"].startswith("s59"):
            elenen_aile.add(kart["aile"])
    secilen = []
    gorulen = set()
    for kart in kartlar:
        if kart["bolum"] != "test" or kart["aile"] in elenen_aile or kart["aile"] in gorulen:
            continue
        if kart["aile"].startswith("tek_") or kart["aile"].startswith("h") or kart["aile"] in {"s18", "s19"}:
            secilen.append(kart["dosya"])
            gorulen.add(kart["aile"])
    return {
        "resmi_sonuc": False,
        "amac": "Kaynak adı eğitimde olmayan ve algısal yakını bulunmayan ailelerden birer kare. Montaj değerlendirmesi değildir.",
        "elenen_aile": sorted(elenen_aile),
        "eleme_nedeni": [
            "v1 kareleri eğitimdeki v1 videosuyla aynı dizi.",
            "s59 test karelerinin kardeş klipleri eğitimde.",
            "s16 ailesinde p11_s16_2 algısal olarak doğrulamaya yakın.",
            "s17 ailesinde p13_s17_2 algısal olarak eğitime yakın.",
            "Aynı kolaj ailesinden yalnız bir temsil kare alındı.",
        ],
        "kare": secilen,
        "adet": len(secilen),
    }


def _cekim():
    ortak = "Aynı fiziksel redüktör. Parça yuvası kadrajda görünür. İki kare farklı frame_id taşır. Aynı dosya ikinci kanıt sayılmaz. Görünmeyen parça UNKNOWN kalır, eksik yazılmaz."
    return [
        {
            "senaryo": "dogru_montaj",
            "kare": 2,
            "gorunur": list(SINIFLAR),
            "kadrajda_bos": [],
            "not": ortak + " Beş parça yuvasına oturmuş ve görünür olur.",
        },
        {
            "senaryo": "eksik_pul",
            "kare": 2,
            "gorunur": ["shaft", "bearing", "circlip"],
            "kadrajda_bos": ["washer"],
            "not": ortak + " Pul yuvası boş ve görünür olur. Kapak gerçekten kadrajdaysa ayrıca görünür.",
        },
        {
            "senaryo": "eksik_segman",
            "kare": 2,
            "gorunur": ["shaft", "bearing", "washer"],
            "kadrajda_bos": ["circlip"],
            "not": ortak + " Segman yuvası boş ve görünür olur.",
        },
        {
            "senaryo": "eksik_rulman",
            "kare": 2,
            "gorunur": ["shaft"],
            "kadrajda_bos": ["bearing"],
            "not": ortak + " Rulman yuvası boş ve görünür olur. Diğer parçalar gerçekten takılıysa görünür.",
        },
        {
            "senaryo": "eksik_kapak",
            "kare": 2,
            "gorunur": ["shaft", "bearing", "washer", "circlip"],
            "kadrajda_bos": ["cover"],
            "not": ortak + " Kapak yuvası boş ve görünür olur.",
        },
        {
            "senaryo": "duzeltme_sonrasi_tam_montaj",
            "kare": 4,
            "gorunur": list(SINIFLAR),
            "kadrajda_bos": ["onceki iki karede bir yuva boş", "sonraki iki karede aynı yuva dolu"],
            "not": ortak + " Önce hatalı durumun iki ayrı karesi, sonra düzeltmenin iki ayrı karesi. Hatalı kare yeniden kullanılmaz.",
        },
    ]


def olustur():
    satirlar = (KOK / "cikti" / "gorsel-kareler.jsonl").read_text(encoding="utf-8").splitlines()
    kayitlar = [json.loads(satir) for satir in satirlar if satir.strip()]
    sizinti = json.loads((KOK / "cikti" / "sizinti-denetimi.json").read_text(encoding="utf-8"))
    yakin = {
        kayit["test"]: kayit["diger"]
        for kayit in sizinti["bagimsizligi_kanitlanamayan"]["algisal_yakin_hamming_5"]
    }
    aile_yakin = {}
    for dosya, diger in yakin.items():
        aile_yakin[kaynak_ailesi(Path(dosya).stem)] = dosya + " ~ " + diger
    video_egitim = set()
    for ad in sizinti["bagimsizligi_kanitlanamayan"]["egitim_video_veya_aktarma"]:
        video_egitim.add(kaynak_ailesi(Path(ad).stem))
    kartlar = []
    for kayit in kayitlar:
        kayit = dict(kayit)
        kayit["yol"] = "test-seti/goruntuler/" + kayit["dosya"]
        kartlar.append(_kart(kayit, "test", yakin, aile_yakin, video_egitim))
    modul = GorselModul()
    for indeks, yol in enumerate(SAHNE):
        if not yol.is_file():
            continue
        import cv2 as cv

        goruntu = cv.imread(str(yol))
        _g, kutular, _gozlem_kaydi = _gozlem(modul, yol, indeks)
        kartlar.append(
            _kart(
                {
                    "dosya": yol.name,
                    "yol": str(yol.resolve().relative_to(KOK)).replace("\\", "/"),
                    "genislik": None if goruntu is None else goruntu.shape[1],
                    "yukseklik": None if goruntu is None else goruntu.shape[0],
                    "tespit": [
                        {"sinif": aday["name"], "guven": float(aday["confidence"]), "kutu": aday["bbox"]}
                        for aday in kutular
                    ],
                },
                "egitim",
                yakin,
                aile_yakin,
                video_egitim,
            )
        )
    aileler = {}
    for kart in kartlar:
        aileler.setdefault(kart["aile"], []).append(kart["dosya"])
    alt = _alt_kume(kartlar, yakin)
    cekim = _cekim()
    ornek_yollar = [
        KOK / "test-seti" / "goruntuler" / ad
        for ad in (
            "p00_s16_0.jpg",
            "p00_s16_1.jpg",
            "p09_h00.png",
            "s59_v4_kare_0013.jpg",
            "s59_v8_kare_0055.jpg",
            "v1_kare_0003.jpg",
            "yesil.png",
        )
    ] + list(SAHNE[:3])
    zincir = _zincir([yol for yol in ornek_yollar if yol.is_file()])
    galeri = {
        "resmi_sonuc": False,
        "model": "model/v19_best.onnx",
        "min_conf": 0.5,
        "kare": len([kart for kart in kartlar if kart["bolum"] == "test"]),
        "uygun_senaryo": 0,
        "aile": {ad: dosyalar for ad, dosyalar in sorted(aileler.items())},
        "kart": kartlar,
    }
    demo = {
        "resmi_sonuc": False,
        "o1_olcumu": False,
        "yolo": True,
        "min_conf": 0.5,
        "recete": "dup4-test-recetesi",
        "recete_rol": "representative",
        "recete_uyari": "Temsilî test reçetesi. Fiziksel doğrulama değildir. Üretim reçetesi değildir.",
        "siralama": "yok",
        "siralama_nedeni": "Aynı fiziksel montajın aşamalı ve farklı kareleri yok. Kolaj, tek parça ve eğitim sahnesi senaryoya bağlanmadı.",
        "senaryolar": {
            ad: {"sonuc": "yetersiz_kanit", "neden": "Uygun sıralı görüntü yok."}
            for ad in ("dogru_montaj", "eksik_pul", "eksik_segman", "eksik_rulman", "eksik_kapak", "duzeltme_sonrasi_tam_montaj")
        },
        "diger_senaryolar": {ad: {"sonuc": "yetersiz_kanit"} for ad in SENARYOLAR},
        "kare": zincir,
        "cekim": cekim,
        "alt_kume_adet": alt["adet"],
    }
    (KOK / "cikti").mkdir(exist_ok=True)
    (KOK / "ui").mkdir(exist_ok=True)
    (KOK / "ui" / "galeri.json").write_text(json.dumps(galeri, ensure_ascii=False) + "\n", encoding="utf-8")
    (KOK / "ui" / "demo-oturum.json").write_text(json.dumps(demo, ensure_ascii=False) + "\n", encoding="utf-8")
    (KOK / "cikti" / "bagimsiz-alt-kume.json").write_text(json.dumps(alt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (KOK / "cikti" / "cekim-listesi.json").write_text(json.dumps(cekim, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (KOK / "cikti" / "kaynak-aileleri.json").write_text(
        json.dumps({"aile": galeri["aile"], "uygun_senaryo": 0}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"kart": len(kartlar), "alt_kume": alt["adet"], "zincir": len(zincir)}


def main():
    print(json.dumps(olustur(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
