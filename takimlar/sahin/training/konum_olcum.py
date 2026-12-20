"""GNSS'siz gorsel konum - "tutar mi" olcumu (bilgisayarda, kartsiz).

Fikir: Harita yili A (karta yuklenecek harita). Kamera goruntusu yili B'den yapay olarak uretilir:
rastgele yer, rastgele yon (yaw), rastgele yukseklik (yer izi genisligi), hafif egiklik, gurultu.
Her yontem bu kareyi haritada bulmaya calisir; bulunan merkez ile gercek merkez arasindaki fark = hata (m).

Yontemler: xfeat (ogrenilmis, karttaki hizlandiriciya gidecek aday), sift ve orb (klasik, kontrol grubu).
Kipler:
  yerel  : yaklasik konum biliniyor (onceki kareden / ataletten), +-SAPMA m icinde; arama penceresi PENCERE m.
  kuresel: hic bilgi yok, butun haritada ara (soguk baslangic).
Yon: --yon bilinir  -> pusuladan (IMU) gelen yaw, +-YON_HATA derece gurultulu.
     --yon bilinmez -> 0,45,...,315 derece denenir, en cok ici-uyumlu (inlier) veren secilir.
Olcek: barometreden gelen yukseklik +-OLCEK_HATA kadar hatali kabul edilir.

Kullanim ornegi:
  python deney/konum_olcum.py --harita 2021 --kamera 2018 --yontem xfeat sift orb --n 150
"""
import argparse, json, math, os, pathlib, sys, time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

KOK = pathlib.Path(__file__).resolve().parent.parent
AN = argparse.ArgumentParser()
AN.add_argument("--harita", default="2021")
AN.add_argument("--kamera", default="2018")
AN.add_argument("--alan", default="x2595-2596_y1196-1197")
AN.add_argument("--yontem", nargs="+", default=["xfeat", "sift", "orb"])
AN.add_argument("--n", type=int, default=150)
AN.add_argument("--tohum", type=int, default=1)
AN.add_argument("--kip", choices=["yerel", "kuresel"], default="yerel")
AN.add_argument("--yon", choices=["bilinir", "bilinmez"], default="bilinir")
AN.add_argument("--harita-gsd", type=float, default=0.5, help="haritanin karttaki cozunurlugu, m/piksel")
AN.add_argument("--sapma", type=float, default=75.0, help="yerel kipte onceki konum hatasi, m")
AN.add_argument("--pencere", type=float, default=600.0, help="yerel kipte arama penceresi kenari, m")
AN.add_argument("--yon-hata", type=float, default=10.0, help="derece")
AN.add_argument("--olcek-hata", type=float, default=0.10)
AN.add_argument("--esik-px", type=float, default=4.0, help="RANSAC esigi, harita pikseli")
AN.add_argument("--min-inlier", type=int, default=15)
AN.add_argument("--harita-ozellik", choices=["tum", "pencere"], default="tum",
                help="tum: haritanin noktalari bir kez, butun haritadan; pencere: her sorguda arama penceresinden yeniden")
AN.add_argument("--eslestirici", choices=["mnn", "lighterglue"], default="mnn",
                help="xfeat icin: mnn = karsilikli en yakin es; lighterglue = ogrenilmis eslestirici (pencere ozelligi ister)")
AN.add_argument("--yer-izi", type=float, nargs=2, default=[150, 300], help="karenin yerdeki genisligi araligi, m")
AN.add_argument("--cihaz", default="cuda", help="xfeat icin: cuda / cpu")
AN.add_argument("--ornek-kaydet", type=int, default=0, help="ilk K sorgunun gorselini kaydet")
AN.add_argument("--cikti", default=str(KOK / "deney" / "sonuclar"))
A = AN.parse_args()

KAYNAK_GSD = 0.25  # veri/harita mozaiklerinin cozunurlugu
IMG_W, IMG_H = 640, 480


def oku(yil):
    yol = KOK / "veri" / "harita" / f"swissimage_{yil}_{A.alan}_{KAYNAK_GSD:g}m.jpg"
    im = cv2.imread(str(yol))
    if im is None:
        sys.exit(f"HATA: harita okunamadi {yol}")
    return im


# ---------------------------------------------------------------- sorgu (kamera karesi) uretimi
def sorgu_uret(kaynak, rng):
    H_m = kaynak.shape[0] * KAYNAK_GSD
    W_m = kaynak.shape[1] * KAYNAK_GSD
    yer_izi = rng.uniform(*A.yer_izi)          # kare genisligi yerde (m) ~ 110-215 m irtifa, 70 derece FOV
    yaw = rng.uniform(0, 360)
    kenar = 0.75 * A.yer_izi[1]
    cx, cy = rng.uniform(kenar, W_m - kenar), rng.uniform(kenar, H_m - kenar)  # metre, sol-ust koseden
    w, h = yer_izi / 2, yer_izi * 3 / 8
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[c, -s], [s, c]])
    yerel = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    zemin = (yerel @ R.T) + [cx, cy]
    zemin += rng.normal(0, 0.02 * yer_izi, zemin.shape)   # hafif egiklik (perspektif)
    src = (zemin / KAYNAK_GSD).astype(np.float32)
    dst = np.float32([[0, 0], [IMG_W, 0], [IMG_W, IMG_H], [0, IMG_H]])
    M = cv2.getPerspectiveTransform(src, dst)
    # asiri kuculturken ortusme (aliasing) olmasin diye once hafif bulaniklik
    img = cv2.warpPerspective(kaynak, M, (IMG_W, IMG_H),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    gurultu = rng.normal(0, 3, img.shape)
    img = np.clip(img.astype(np.float32) + gurultu, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    merkez_kaynak = cv2.perspectiveTransform(np.float32([[[IMG_W / 2, IMG_H / 2]]]), np.linalg.inv(M))[0, 0]
    merkez_m = merkez_kaynak * KAYNAK_GSD
    return img, dict(yaw=yaw, yer_izi=yer_izi, merkez_m=merkez_m.tolist())


# ---------------------------------------------------------------- ozellik cikaricilar
class XFeatCikarici:
    def __init__(self, cihaz):
        sys.path.insert(0, str(KOK / "harici" / "accelerated_features"))
        import torch
        from modules.xfeat import XFeat
        self.torch = torch
        if cihaz == "cpu":
            torch.set_num_threads(4)
        self.xf = XFeat(top_k=4096)
        self.xf.dev = torch.device(cihaz)
        self.xf.net = self.xf.net.to(cihaz)
        self.cihaz = cihaz

    def cikar(self, gri, top_k):
        t = self.torch.from_numpy(gri)[None, None].float()
        out = self.xf.detectAndCompute(t, top_k=top_k)[0]
        if self.cihaz == "cuda":
            self.torch.cuda.synchronize()
        self.son_boyut = (gri.shape[1], gri.shape[0])
        return out["keypoints"].cpu().numpy(), out["descriptors"]  # tanimlar cihazda kalir

    def esle_lg(self, kp0, d0, boy0, kp1, d1, boy1):
        t = self.torch
        if len(kp0) < 2 or len(kp1) < 2:
            return np.zeros((0, 2), int)
        _, _, idx = self.xf.match_lighterglue(
            dict(keypoints=t.from_numpy(kp0).float().to(self.xf.dev), descriptors=d0, image_size=boy0),
            dict(keypoints=t.from_numpy(kp1).float().to(self.xf.dev), descriptors=d1, image_size=boy1))
        return idx.astype(int).reshape(-1, 2)

    def esle(self, d_sorgu, d_harita):
        if len(d_sorgu) == 0 or len(d_harita) == 0:
            return np.zeros((0, 2), int)
        i0, i1 = self.xf.match(d_sorgu, d_harita, min_cossim=-1)
        return np.stack([i0.cpu().numpy(), i1.cpu().numpy()], 1)

    def sec(self, d, idx):
        return d[self.torch.from_numpy(idx).to(d.device)]


class OpenCVCikarici:
    def __init__(self, ad):
        self.ad = ad
        if ad == "sift":
            self.det_sorgu = cv2.SIFT_create(nfeatures=4096)
            self.det_harita = cv2.SIFT_create(nfeatures=0)
            self.bf = cv2.BFMatcher(cv2.NORM_L2)
        else:
            self.det_sorgu = cv2.ORB_create(nfeatures=4096, fastThreshold=10)
            self.det_harita = None
            self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def cikar(self, gri, top_k):
        det = self.det_sorgu
        if top_k > 4096:
            det = self.det_harita if self.ad == "sift" else cv2.ORB_create(nfeatures=top_k, fastThreshold=10)
        kp, d = det.detectAndCompute(gri, None)
        if d is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32 if self.ad == "orb" else 128), np.uint8)
        return np.float32([k.pt for k in kp]), d

    def esle(self, d_sorgu, d_harita):
        if len(d_sorgu) < 2 or len(d_harita) < 2:
            return np.zeros((0, 2), int)
        eslesmeler = self.bf.knnMatch(d_sorgu, d_harita, k=2)
        iyi = [(m.queryIdx, m.trainIdx) for m, n in (p for p in eslesmeler if len(p) == 2) if m.distance < 0.85 * n.distance]
        return np.array(iyi, int).reshape(-1, 2)

    def sec(self, d, idx):
        return d[idx]


# ---------------------------------------------------------------- konum bulma
def sorgu_hazirla(img, yaw_tahmin, yer_izi_tahmin):
    """Kareyi kuzey-yukari ve harita cozunurlugune getir. A: orijinal piksel -> hazir piksel."""
    s = (yer_izi_tahmin / IMG_W) / A.harita_gsd
    c, sn = math.cos(math.radians(yaw_tahmin)), math.sin(math.radians(yaw_tahmin))
    R = np.array([[c, -sn], [sn, c]]) * s
    kose = np.array([[0, 0], [IMG_W, 0], [IMG_W, IMG_H], [0, IMG_H]], float) - [IMG_W / 2, IMG_H / 2]
    don = kose @ R.T
    gw = int(math.ceil((don[:, 0].max() - don[:, 0].min()) / 32) * 32)
    gh = int(math.ceil((don[:, 1].max() - don[:, 1].min()) / 32) * 32)
    t = np.array([gw / 2, gh / 2]) - R @ [IMG_W / 2, IMG_H / 2]
    Aff = np.hstack([R, t[:, None]])
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hazir = cv2.warpAffine(gri, Aff, (gw, gh), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    maske = cv2.warpAffine(np.full((IMG_H, IMG_W), 255, np.uint8), Aff, (gw, gh), flags=cv2.INTER_NEAREST)
    maske = cv2.erode(maske, np.ones((17, 17), np.uint8))   # kenardaki sahte koseleri at
    return hazir, maske, np.vstack([Aff, [0, 0, 1]])


def konum_bul(cik, hazir, maske, Aff3, harita_kp, harita_d, pencere):
    kp, d = cik.cikar(hazir, 4096)
    if len(kp):
        xi = np.clip(kp[:, 0].round().astype(int), 0, maske.shape[1] - 1)
        yi = np.clip(kp[:, 1].round().astype(int), 0, maske.shape[0] - 1)
        gec = np.nonzero(maske[yi, xi] > 0)[0]
        kp, d = kp[gec], cik.sec(d, gec)
    if pencere is not None and A.harita_ozellik == "pencere":
        x0, y0, x1, y1 = [int(round(v)) for v in pencere]
        x0, y0 = max(x0, 0), max(y0, 0)
        kirp = HARITA_GRI[y0:y1, x0:x1]
        kirp = kirp[:kirp.shape[0] // 32 * 32, :kirp.shape[1] // 32 * 32]
        hkp, hd = cik.cikar(kirp, 4096 if A.eslestirici == "lighterglue" else 16384)
        if A.eslestirici == "lighterglue":
            es = cik.esle_lg(kp, d, (hazir.shape[1], hazir.shape[0]), hkp, hd, (kirp.shape[1], kirp.shape[0]))
        hkp = hkp + [x0, y0]
    elif pencere is not None:
        x0, y0, x1, y1 = pencere
        icinde = np.nonzero((harita_kp[:, 0] >= x0) & (harita_kp[:, 0] < x1) & (harita_kp[:, 1] >= y0) & (harita_kp[:, 1] < y1))[0]
        hkp, hd = harita_kp[icinde], cik.sec(harita_d, icinde)
    else:
        hkp, hd = harita_kp, harita_d
    if not (A.eslestirici == "lighterglue" and pencere is not None and A.harita_ozellik == "pencere"):
        es = cik.esle(d, hd)
    sonuc = dict(n_sorgu=len(kp), n_harita=len(hkp), n_esle=len(es), inlier=0, merkez_px=None)
    if len(es) < 8:
        return sonuc
    p_s = kp[es[:, 0]].astype(np.float32)
    p_h = hkp[es[:, 1]].astype(np.float32)
    H, inl = cv2.findHomography(p_s, p_h, cv2.USAC_MAGSAC, A.esik_px, maxIters=5000, confidence=0.999)
    if H is None:
        return sonuc
    sonuc["inlier"] = int(inl.sum())
    Htop = H @ Aff3
    # akil kontrolu: bulunan dortgen dis bukey mi ve alani beklenene yakin mi
    # (hazir kare harita olcegine getirildi -> beklenen alan = Aff3 ile donusmus karenin alani)
    kose = np.float32([[[0, 0]], [[IMG_W, 0]], [[IMG_W, IMG_H]], [[0, IMG_H]]])
    bulunan = cv2.perspectiveTransform(kose, Htop)
    beklenen = cv2.perspectiveTransform(kose, Aff3)
    dis_bukey = cv2.isContourConvex(bulunan.astype(np.float32))
    oran = cv2.contourArea(bulunan) / max(cv2.contourArea(beklenen), 1e-6)
    sonuc["olcek"] = math.sqrt(oran) if (dis_bukey and oran > 0) else 0.0
    m = Htop @ [IMG_W / 2, IMG_H / 2, 1]
    sonuc["merkez_px"] = (m[:2] / m[2]).tolist()
    return sonuc


def kabul(s):
    return s["merkez_px"] is not None and s["inlier"] >= A.min_inlier and 0.6 < s.get("olcek", 0) < 1.6


# ---------------------------------------------------------------- ana akis
def main():
    global BULANIK_KAYNAK
    rng = np.random.default_rng(A.tohum)
    harita_kaynak = oku(A.harita)
    kamera_kaynak = oku(A.kamera)
    BULANIK_KAYNAK = cv2.GaussianBlur(kamera_kaynak, (0, 0), 0.8)
    oran = KAYNAK_GSD / A.harita_gsd
    harita = cv2.resize(harita_kaynak, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)
    harita_gri = cv2.cvtColor(harita, cv2.COLOR_BGR2GRAY)
    global HARITA_GRI
    HARITA_GRI = harita_gri
    del harita_kaynak
    print(f"harita {A.harita} -> {harita.shape[1]}x{harita.shape[0]} px @ {A.harita_gsd} m/px; kamera yili {A.kamera}; "
          f"kip {A.kip}, yon {A.yon}, n={A.n}", flush=True)

    # sorgular once uretilir: her yontem AYNI karelerle sinanir
    sorgular = []
    for i in range(A.n):
        img, gercek = sorgu_uret(BULANIK_KAYNAK, rng)
        gercek["yaw_tahmin"] = gercek["yaw"] + rng.uniform(-A.yon_hata, A.yon_hata)
        gercek["yer_izi_tahmin"] = gercek["yer_izi"] * (1 + rng.uniform(-A.olcek_hata, A.olcek_hata))
        aci = rng.uniform(0, 2 * math.pi); r = A.sapma * math.sqrt(rng.uniform())
        gercek["onceki_m"] = [gercek["merkez_m"][0] + r * math.cos(aci), gercek["merkez_m"][1] + r * math.sin(aci)]
        sorgular.append((img, gercek))
    del kamera_kaynak, BULANIK_KAYNAK

    ozet = {}
    for yontem in A.yontem:
        cik = XFeatCikarici(A.cihaz) if yontem == "xfeat" else OpenCVCikarici(yontem)
        t0 = time.time()
        hkp, hd = cik.cikar(harita_gri, top_k=400000)
        print(f"[{yontem}] harita ozellikleri: {len(hkp)} nokta, {time.time()-t0:.1f} sn", flush=True)
        kayitlar = []
        for i, (img, g) in enumerate(sorgular):
            gercek_px = np.array(g["merkez_m"]) / A.harita_gsd
            if A.kip == "yerel":
                o = np.array(g["onceki_m"]) / A.harita_gsd
                yp = A.pencere / 2 / A.harita_gsd
                pencere = (o[0] - yp, o[1] - yp, o[0] + yp, o[1] + yp)
            else:
                pencere = None
            # yon bilinmezse gercek yaw bilgisi hic kullanilmaz: 0,45,...,315 denenir
            yawlar = [g["yaw_tahmin"]] if A.yon == "bilinir" else [k * 45.0 for k in range(8)]
            t1 = time.time()
            en_iyi = None
            for yw in yawlar:
                hazir, maske, Aff3 = sorgu_hazirla(img, yw, g["yer_izi_tahmin"])
                s = konum_bul(cik, hazir, maske, Aff3, hkp, hd, pencere)
                s["yaw_denenen"] = yw
                if en_iyi is None or (kabul(s) and (not kabul(en_iyi) or s["inlier"] > en_iyi["inlier"])) \
                        or (not kabul(en_iyi) and s["inlier"] > en_iyi["inlier"]):
                    en_iyi = s
            sure = time.time() - t1
            s = en_iyi
            hata = float(np.linalg.norm(np.array(s["merkez_px"]) - gercek_px) * A.harita_gsd) if s["merkez_px"] else None
            kayitlar.append(dict(i=i, kabul=kabul(s), hata_m=hata, inlier=s["inlier"], n_esle=s["n_esle"], olcek=s.get("olcek"),
                                 yaw=g["yaw"], merkez_m=g["merkez_m"],
                                 n_sorgu=s["n_sorgu"], n_harita=s["n_harita"], sure_sn=sure, yer_izi=g["yer_izi"]))
            if i < A.ornek_kaydet:
                ornek_ciz(yontem, i, img, harita, gercek_px, s, pencere)
        ozet[yontem] = ozetle(yontem, kayitlar)
        ozet[yontem]["kayitlar"] = kayitlar
        del cik
    cikti = pathlib.Path(A.cikti); cikti.mkdir(parents=True, exist_ok=True)
    ad = f"{A.harita}_{A.kamera}_{A.kip}_{A.yon}_g{A.harita_gsd:g}_{A.harita_ozellik}_{A.eslestirici}_iz{A.yer_izi[0]:g}-{A.yer_izi[1]:g}_n{A.n}"
    (cikti / f"{ad}.json").write_text(json.dumps(dict(ayar=vars(A), ozet=ozet), indent=1, ensure_ascii=False))
    print("YAZILDI", cikti / f"{ad}.json")


def ozetle(yontem, k):
    n = len(k)
    kab = [r for r in k if r["kabul"]]
    hatalar = np.array([r["hata_m"] for r in kab]) if kab else np.array([])
    o = dict(
        n=n,
        kabul_orani=len(kab) / n,
        basari_5m=sum(1 for r in kab if r["hata_m"] < 5) / n,
        basari_10m=sum(1 for r in kab if r["hata_m"] < 10) / n,
        basari_20m=sum(1 for r in kab if r["hata_m"] < 20) / n,
        yanlis_ama_emin=sum(1 for r in kab if r["hata_m"] >= 20) / n,   # en tehlikelisi
        medyan_hata_m=float(np.median(hatalar)) if len(hatalar) else None,
        p90_hata_m=float(np.percentile(hatalar, 90)) if len(hatalar) else None,
        medyan_inlier=float(np.median([r["inlier"] for r in k])),
        medyan_sure_ms=float(np.median([r["sure_sn"] for r in k]) * 1000),
        medyan_harita_nokta=float(np.median([r["n_harita"] for r in k])),
    )
    print(f"[{yontem}] kabul %{o['kabul_orani']*100:.0f} | <5m %{o['basari_5m']*100:.0f} | <10m %{o['basari_10m']*100:.0f} | "
          f"<20m %{o['basari_20m']*100:.0f} | YANLIS-AMA-EMIN %{o['yanlis_ama_emin']*100:.1f} | "
          f"medyan hata {o['medyan_hata_m']} m | p90 {o['p90_hata_m']} | inlier medyan {o['medyan_inlier']:.0f} | "
          f"sure medyan {o['medyan_sure_ms']:.0f} ms", flush=True)
    return o


def ornek_ciz(yontem, i, img, harita, gercek_px, s, pencere):
    klasor = pathlib.Path(A.cikti) / "ornek"; klasor.mkdir(parents=True, exist_ok=True)
    g = gercek_px.astype(int)
    r = 400
    x0, y0 = max(g[0] - r, 0), max(g[1] - r, 0)
    parca = harita[y0:y0 + 2 * r, x0:x0 + 2 * r].copy()
    cv2.circle(parca, (g[0] - x0, g[1] - y0), 10, (0, 255, 0), 3)
    if s["merkez_px"]:
        m = np.array(s["merkez_px"]).astype(int)
        cv2.drawMarker(parca, (m[0] - x0, m[1] - y0), (0, 0, 255) if not kabul(s) else (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
    sag = cv2.resize(parca, (480, 480))
    sol = cv2.resize(img, (640, 480))
    cv2.imwrite(str(klasor / f"{yontem}_{i:03d}.jpg"), np.hstack([sol, sag]), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
