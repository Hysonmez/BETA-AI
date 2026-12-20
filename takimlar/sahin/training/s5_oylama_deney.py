"""16.12: oylama (MAGSAC) yontemlerini ayni eslerde karsilastir. YALNIZ dogrulama / zor kareler (test-seti degil).

Her kare icin ag + yerel esler bir kez hesaplanir; genis esler yalniz bir yontem yerel ile kabul edemezse hesaplanir (yedek).
Yontemler:
  m5k   : su anki (USAC_MAGSAC, 4 px, 5000 deneme)
  m50k  : USAC_MAGSAC, 50000 deneme
  iki16 : once benzerlik (kaydirma+donme+olcek, 2 noktali ornek, RANSAC 16 px), sonra yalniz onun oylarindan homografi
  iki32 : ayni, 32 px
Son oy sayisi her yontemde AYNI tanimla: bulunan homografiye 4 px icinde uyan tum esler.

kullanim: python deney/s5_oylama_deney.py <cikti.csv> <test_seti> [<test_seti> ...]
"""
import csv, math, pathlib, sys, time
import cv2
import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # takim klasorundeki src/
import konum  # noqa: E402
import xfeat_np  # noqa: E402

cikti = sys.argv[1]; setler = [pathlib.Path(p) for p in sys.argv[2:]]
a = konum.secenekler(["--test-seti", str(setler[0]), "--cikti", "/dev/null", "--arka", "cpu"])
z = np.load(a.harita)
H_nokta = z["nokta"].astype(np.float32); H_tanim = z["tanim"].astype(np.float32); gsd = float(z["gsd"])
kh = konum.KaroluHarita(H_nokta, H_tanim, a.karo)
ag = konum.Ag(a.model, a.derlenmis, "cpu")
W, Hh = konum.IMG_W, konum.IMG_H
KOSE = np.float32([[[0, 0]], [[W, 0]], [[W, Hh]], [[0, Hh]]])


def degerlendir(H, ps, ph, Aff3):
    """-> (oy, olcek, merkez_px) konum.oylama ile ayni tanim."""
    if H is None:
        return 0, 0.0, None
    pr = cv2.perspectiveTransform(ps[:, None], H)[:, 0]
    oy = int((np.linalg.norm(pr - ph, axis=1) < a.esik_px).sum())
    Htop = H @ Aff3
    bulunan = cv2.perspectiveTransform(KOSE, Htop); beklenen = cv2.perspectiveTransform(KOSE, Aff3)
    oran = cv2.contourArea(bulunan) / max(cv2.contourArea(beklenen), 1e-6)
    olcek = math.sqrt(oran) if (cv2.isContourConvex(bulunan.astype(np.float32)) and oran > 0) else 0.0
    m = Htop @ [W / 2, Hh / 2, 1]
    return oy, olcek, (m[:2] / m[2]).tolist()


def magsac(ps, ph, it):
    H, _ = cv2.findHomography(ps, ph, cv2.USAC_MAGSAC, a.esik_px, maxIters=it, confidence=0.999)
    return H


def iki_asama(ps, ph, esik1):
    A, inl = cv2.estimateAffinePartial2D(ps, ph, method=cv2.RANSAC, ransacReprojThreshold=esik1,
                                         maxIters=5000, confidence=0.999)
    if A is None or inl is None or inl.sum() < 8:
        return None
    sec = inl.ravel() > 0
    H, _ = cv2.findHomography(ps[sec], ph[sec], cv2.USAC_MAGSAC, a.esik_px, maxIters=5000, confidence=0.999)
    return H


YONTEM = {"m5k": lambda ps, ph: magsac(ps, ph, 5000), "m50k": lambda ps, ph: magsac(ps, ph, 50000),
          "iki16": lambda ps, ph: iki_asama(ps, ph, 16.0), "iki32": lambda ps, ph: iki_asama(ps, ph, 32.0)}

alanlar = ["set", "dosya_adi", "onceki_hata_m"] + [f"{y}_{k}" for y in YONTEM for k in ("yontem", "oy", "olcek", "hata_m", "ms")]
with open(cikti, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=alanlar); w.writeheader()
    for ts in setler:
        et = list(csv.DictReader(open(ts / "etiketler.csv")))
        for i, e in enumerate(et):
            gx, gy = float(e["x_m"]), float(e["y_m"])
            img = cv2.imread(str(ts / "ornekler" / e["dosya_adi"]))
            hazir, maske, Aff3 = konum.sorgu_hazirla(img, float(e["yon_tahmin_derece"]), float(e["yer_izi_tahmin_m"]),
                                                    gsd, a.tuval)
            kp, d, _ = xfeat_np.nokta_ve_tanim(*ag(xfeat_np.on_isle(hazir, maske)), top_k=a.top_k)
            dar = cv2.erode(maske, np.ones((17, 17), np.uint8))
            gec = dar[kp[:, 1].astype(int), kp[:, 0].astype(int)] > 0
            kp, d = kp[gec], d[gec]
            o = np.array([float(e["onceki_x_m"]), float(e["onceki_y_m"])]) / gsd
            satir = dict(set=ts.name, dosya_adi=e["dosya_adi"], onceki_hata_m=round(math.hypot(o[0] * gsd - gx, o[1] * gsd - gy), 1))
            es_y = konum.mnn_yerel(kp, d, kh, o, a.tuval, konum.yaricap_m(a, float(e["yer_izi_tahmin_m"])) / gsd, a.grup)
            genis = None
            for y, fn in YONTEM.items():
                for yontem in ("yerel", "genis"):
                    if yontem == "yerel":
                        es, nk = es_y, kh.nokta
                    else:
                        if genis is None:
                            yp = a.pencere / 2 / gsd
                            ic = np.nonzero((H_nokta[:, 0] >= o[0] - yp) & (H_nokta[:, 0] < o[0] + yp) &
                                            (H_nokta[:, 1] >= o[1] - yp) & (H_nokta[:, 1] < o[1] + yp))[0]
                            genis = (konum.mnn_genis(d, H_tanim[ic]), H_nokta[ic])
                        es, nk = genis
                    ps = kp[es[:, 0]].astype(np.float32); ph = nk[es[:, 1]].astype(np.float32)
                    t0 = time.perf_counter()
                    H = fn(ps, ph) if len(es) >= 8 else None
                    ms = (time.perf_counter() - t0) * 1e3
                    oy, olcek, m = degerlendir(H, ps, ph, Aff3)
                    hata = math.hypot(m[0] * gsd - gx, m[1] * gsd - gy) if m is not None else ""
                    satir.update({f"{y}_yontem": yontem, f"{y}_oy": oy, f"{y}_olcek": round(olcek, 3),
                                  f"{y}_hata_m": hata if hata == "" else round(hata, 2), f"{y}_ms": round(ms, 1)})
                    if m is not None and oy >= a.min_inlier and 0.6 < olcek < 1.6:
                        break
            w.writerow(satir); f.flush()
            if (i + 1) % 25 == 0:
                print(f"{ts.name}: {i + 1}/{len(et)}", flush=True)
print("BITTI", flush=True)
