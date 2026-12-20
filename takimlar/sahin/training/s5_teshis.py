"""16.12: on elemenin (yerel) yanlis-ama-emin karelerini teshis. YALNIZ dogrulama karelerinde (test-seti degil).

Soru 1: genis'in dogru buldugu modelin oylari yerel eslerde de var mi? (yerel eslerde o modele uyan es sayisi)
Soru 2: oylama (MAGSAC) daha cok deneme / baska tohumla dogru yeri buluyor mu? (sans mi, yapisal mi)
Soru 3: yanlis modellerin ortak izi: donme acisi (kare zaten kuzey-yukari -> ~0 beklenir), olcek, oylarin kareye yayilimi.

kullanim: python deney/s5_teshis.py <test_seti> <kare> [<kare> ...]
"""
import csv, math, pathlib, sys
import cv2
import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # takim klasorundeki src/
import konum  # noqa: E402
import xfeat_np  # noqa: E402

ts = pathlib.Path(sys.argv[1]); kareler = sys.argv[2:]
a = konum.secenekler(["--test-seti", str(ts), "--cikti", "/dev/null", "--arka", "cpu"])
z = np.load(a.harita)
H_nokta = z["nokta"].astype(np.float32); H_tanim = z["tanim"].astype(np.float32); gsd = float(z["gsd"])
kh = konum.KaroluHarita(H_nokta, H_tanim, a.karo)
ag = konum.Ag(a.model, a.derlenmis, "cpu")
et = {r["dosya_adi"]: r for r in csv.DictReader(open(ts / "etiketler.csv"))}
W, Hh = konum.IMG_W, konum.IMG_H


def model_bilgi(H, Aff3, kp_s, gx, gy):
    """H: sorgu tuvali -> harita pikseli. Merkez hatasi (m), donme (derece), olcek."""
    Htop = H @ Aff3
    m = Htop @ [W / 2, Hh / 2, 1]; m = m[:2] / m[2]
    hata = math.hypot(m[0] * gsd - gx, m[1] * gsd - gy)
    # tuval merkezinde yerel dogrusal kisim: donme ve olcek (kare kuzey-yukari ve harita olceginde -> ~0 derece, ~1)
    c = Aff3 @ [W / 2, Hh / 2, 1]
    p0 = H @ [c[0], c[1], 1]; p1 = H @ [c[0] + 50, c[1], 1]
    p0 = p0[:2] / p0[2]; p1 = p1[:2] / p1[2]
    v = p1 - p0
    return hata, math.degrees(math.atan2(v[1], v[0])), float(np.hypot(*v) / 50)


def yayilim(p):
    """oylarin kapladigi alan / kare alani (tuval uzerinde)."""
    if len(p) < 3:
        return 0.0
    return cv2.contourArea(cv2.convexHull(p.astype(np.float32))) / 1.0


for ad in kareler:
    e = et[ad]; gx, gy = float(e["x_m"]), float(e["y_m"])
    img = cv2.imread(str(ts / "ornekler" / ad))
    hazir, maske, Aff3 = konum.sorgu_hazirla(img, float(e["yon_tahmin_derece"]), float(e["yer_izi_tahmin_m"]), gsd, a.tuval)
    kare_alan = cv2.contourArea(cv2.perspectiveTransform(np.float32([[[0, 0]], [[W, 0]], [[W, Hh]], [[0, Hh]]]), Aff3))
    kp, d, _ = xfeat_np.nokta_ve_tanim(*ag(xfeat_np.on_isle(hazir, maske)), top_k=a.top_k)
    dar = cv2.erode(maske, np.ones((17, 17), np.uint8))
    gec = dar[kp[:, 1].astype(int), kp[:, 0].astype(int)] > 0
    kp, d = kp[gec], d[gec]
    o = np.array([float(e["onceki_x_m"]), float(e["onceki_y_m"])]) / gsd
    yp = a.pencere / 2 / gsd
    ic = np.nonzero((H_nokta[:, 0] >= o[0] - yp) & (H_nokta[:, 0] < o[0] + yp) &
                    (H_nokta[:, 1] >= o[1] - yp) & (H_nokta[:, 1] < o[1] + yp))[0]
    es_g = konum.mnn_genis(d, H_tanim[ic]); nk_g = H_nokta[ic]
    R_m = konum.yaricap_m(a, float(e["yer_izi_tahmin_m"]))
    es_y = konum.mnn_yerel(kp, d, kh, o, a.tuval, R_m / gsd, a.grup); nk_y = kh.nokta
    print(f"\n{ad}  onceki hata {math.hypot(o[0]*gsd-gx, o[1]*gsd-gy):.1f} m  R {R_m:.0f} m  es: genis {len(es_g)} yerel {len(es_y)}")
    sonuc = {}
    for etiket, es, nk in (("genis", es_g, nk_g), ("yerel", es_y, nk_y)):
        ps = kp[es[:, 0]].astype(np.float32); ph = nk[es[:, 1]].astype(np.float32)
        for it in (5000, 50000):
            H, inl = cv2.findHomography(ps, ph, cv2.USAC_MAGSAC, a.esik_px, maxIters=it, confidence=0.999)
            if H is None:
                print(f"  {etiket:5s} it {it:5d}: model yok"); continue
            hata, don, olc = model_bilgi(H, Aff3, kp, gx, gy)
            yay = yayilim(ps[inl.ravel() > 0]) / kare_alan
            sonuc[(etiket, it)] = H
            print(f"  {etiket:5s} it {it:5d}: oy {int(inl.sum()):4d} hata {hata:7.1f} m  donme {don:6.1f} der  olcek {olc:.3f}  "
                  f"oy yayilimi %{100*yay:4.0f}")
    # Soru 1: genis'in (50000) modeli yerel eslerde kac oy alir?
    Hg = sonuc.get(("genis", 50000))
    if Hg is not None:
        ps = kp[es_y[:, 0]].astype(np.float32); ph = nk_y[es_y[:, 1]].astype(np.float32)
        pr = cv2.perspectiveTransform(ps[:, None], Hg)[:, 0]
        uy = np.linalg.norm(pr - ph, axis=1) < a.esik_px
        print(f"  genis modelinin yerel eslerdeki oyu: {int(uy.sum())}")
