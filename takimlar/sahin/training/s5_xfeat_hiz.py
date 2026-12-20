"""16.12: hizlandirilmis xfeat_np (takimlar/sahin/src) eski surumle (deney/xfeat_np.py) BIT BIT ayni mi + ne kadar hizli?

Ag her karede bir kez calisir (ONNX, CPU); ayni ham ciktidan eski ve yeni son islem calistirilir,
noktalar / tanimlar / puanlar np.array_equal ile karsilastirilir (yaklasik degil, birebir).
Ayrica tepe bastirmanin en buyuk suzgeci rastgele dizilerde (esitlikler ve kenarlar dahil) karsilastirilir.

kullanim: python deney/s5_xfeat_hiz.py <test_seti> [<test_seti> ...]   (her setten ilk 5 kare)
"""
import csv, importlib.util, pathlib, sys, time
import cv2
import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # takim klasorundeki src/
import konum  # noqa: E402
import xfeat_np as yeni  # noqa: E402

sp = importlib.util.spec_from_file_location("xfeat_eski", pathlib.Path(__file__).with_name("xfeat_np_eski.py"))
eski = importlib.util.module_from_spec(sp); sp.loader.exec_module(eski)
assert pathlib.Path(yeni.__file__).resolve() != pathlib.Path(eski.__file__).resolve()

# 1) en buyuk suzgec: rastgele diziler, bol esitlik, farkli boyutlar
rng = np.random.default_rng(0)
for boy in [(1024, 1024), (37, 53), (5, 5), (3, 8)]:
    for tur in ("surekli", "esitlikli"):
        x = rng.random(boy, dtype=np.float32) if tur == "surekli" else rng.integers(0, 4, boy).astype(np.float32) / 4
        assert np.array_equal(eski._max_suz(x, 5), yeni._max_suz_cv(x, 5)), (boy, tur)
print("en buyuk suzgec: 8 rastgele dizide BIT BIT AYNI")

a = konum.secenekler(["--test-seti", "x", "--cikti", "/dev/null", "--arka", "cpu"])
z = np.load(a.harita); gsd = float(z["gsd"])
ag = konum.Ag(a.model, a.derlenmis, "cpu")
te, ty, n = [], [], 0
for ts in map(pathlib.Path, sys.argv[1:]):
    for e in list(csv.DictReader(open(ts / "etiketler.csv")))[:5]:
        img = cv2.imread(str(ts / "ornekler" / e["dosya_adi"]))
        hazir, maske, _ = konum.sorgu_hazirla(img, float(e["yon_tahmin_derece"]), float(e["yer_izi_tahmin_m"]), gsd, a.tuval)
        assert np.array_equal(eski.on_isle(hazir, maske), yeni.on_isle(hazir, maske))
        ham = ag(yeni.on_isle(hazir, maske))
        t0 = time.perf_counter(); E = eski.nokta_ve_tanim(*ham, top_k=a.top_k); te.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); Y = yeni.nokta_ve_tanim(*ham, top_k=a.top_k); ty.append(time.perf_counter() - t0)
        ayni = all(np.array_equal(p, q) and p.dtype == q.dtype for p, q in zip(E, Y))
        print(f"  {ts.name}/{e['dosya_adi']}: {len(E[0])} nokta | {'BIT BIT AYNI' if ayni else 'FARKLI!'}")
        assert ayni
        n += 1
print(f"{n} kare: hepsi bit bit ayni | son islem medyan: eski {1e3*np.median(te):.0f} ms -> yeni {1e3*np.median(ty):.0f} ms")
