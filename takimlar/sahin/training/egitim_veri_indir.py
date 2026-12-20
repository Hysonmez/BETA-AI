"""XFeat ince ayar (fine-tuning) icin test bolgesinden TAMAMEN UZAK 8 bolgeden 3'er yillik
SWISSIMAGE 0.5 m/px (2000x2000 px) piksel-hizali ortofoto indirir. Ham .tif aninda silinir.
Lisans: swisstopo acik veri (© swisstopo). Test bolgesi (x=2595-2596, y=1196-1197) HARIC.
"""
import json, os, pathlib, time, urllib.request
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2

BOLGELER = [
    ("bern_orman_tarla_1", 2590, 1202, [2018, 2021, 2024]),
    ("bern_tarla_yol",     2605, 1200, [2018, 2021, 2024]),
    ("emmental_orman",     2612, 1194, [2018, 2021, 2024]),
    ("seeland_duz_tarla",  2582, 1206, [2020, 2021, 2024]),
    ("thun_vadi",          2613, 1178, [2018, 2021, 2024]),
    ("solothurn_tarla",    2606, 1226, [2018, 2021, 2024]),
    ("valais_kuru_1",      2595, 1119, [2017, 2020, 2023]),
    ("valais_kuru_2",      2603, 1122, [2017, 2020, 2023]),
]

KAYNAK = "https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10"
UA = {"User-Agent": "Mozilla/5.0 (research-client)"}
CIKTI = pathlib.Path("veri/egitim_ft")
CIKTI.mkdir(parents=True, exist_ok=True)
GECICI = CIKTI / "_ham"
GECICI.mkdir(exist_ok=True)
KENAR = 2000  # 1000 m / 0.5 m/px = 2000x2000 px

toplam_mb = 0.0
for ad, x, y, yillar in BOLGELER:
    assert not (2594 <= x <= 2597 and 1195 <= y <= 1198), f"VERI SIZINTISI ENGELI: {x}-{y}"
    bdir = CIKTI / ad
    bdir.mkdir(exist_ok=True)
    for yil in yillar:
        hedef = bdir / f"{yil}.jpg"
        if hedef.exists() and hedef.stat().st_size > 100_000:
            toplam_mb += hedef.stat().st_size / 1e6
            print(f"[VAR] {ad}/{yil}.jpg ({hedef.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        dosya = f"swissimage-dop10_{yil}_{x}-{y}_0.1_2056.tif"
        yol = GECICI / dosya
        t0 = time.time()
        try:
            url = f"{KAYNAK}/swissimage-dop10_{yil}_{x}-{y}/{dosya}"
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(yol, "wb") as f:
                while True:
                    p = r.read(1 << 20)
                    if not p:
                        break
                    f.write(p)
            ham_mb = yol.stat().st_size / 1e6
            img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"okunamadi: {dosya}")
            kucuk = cv2.resize(img, (KENAR, KENAR), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(hedef), kucuk, [cv2.IMWRITE_JPEG_QUALITY, 92])
            mb = hedef.stat().st_size / 1e6
            toplam_mb += mb
            print(f"[OK] {ad}/{yil}.jpg: ham {ham_mb:.0f} MB -> {mb:.1f} MB ({time.time()-t0:.1f} sn)", flush=True)
        finally:
            if yol.exists():
                yol.unlink()

if GECICI.exists() and not any(GECICI.iterdir()):
    GECICI.rmdir()
meta = dict(bolgeler=[dict(ad=a, x=x, y=y, yillar=ys) for a, x, y, ys in BOLGELER],
            gsd=0.5, kenar_px=KENAR, atif="© swisstopo", test_kesisim=False)
(CIKTI / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print(f"BITTI: {len(BOLGELER)} bolge, toplam {toplam_mb:.1f} MB -> {CIKTI}", flush=True)
