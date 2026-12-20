"""Sahin - GNSS'siz gorsel konum. KARTTA (T3 Gemstone O1) calisan program.

Ne yapar: asagi bakan kameranin karesini, kartta saklanan hava fotografi haritasinin noktalariyla eslestirip
karenin haritadaki merkezini (metre) bulur. Ag (XFeat) kartin hizlandiricisinda (C7x, TIDL), geri kalan her
sey islemcide numpy + OpenCV ile calisir (torch yok).

Girdi : test-seti/ornekler/*.jpg ve test-seti/etiketler.csv'nin YALNIZ IPUCU sutunlari
        (pusula yonu, barometreden yer izi, onceki konum). Bunlar gercek ucusta da elde olan bilgilerdir.
        Cevap sutunlari (x_m, y_m) bu programda OKUNMAZ: asagidaki IPUCU_SUTUNLARI disindaki her sutun
        satir okunur okunmaz atilir. Puanlama ayri programda (puanla.py), tahminler yazildiktan SONRA yapilir.
Cikti : <cikti>/tahminler.csv (kare basina bulunan konum + guven + sureler), <cikti>/calisma.json

Adimlar (kare basina):
  1. Hazirlik : kare pusulaya gore kuzey-yukari dondurulur, barometreye gore harita olcegine (0,5 m/piksel)
                getirilir, 1024x1024 tuvalin ortasina konur (hizlandirici sabit boyut ister).
  2. Ag       : XFeat, hizlandiricida -> ham cikti (hucre basina tanim + nokta olasiligi + guven).
  3. Son islem: nokta secimi ve 64 sayilik tanimlar (xfeat_np.py).
  4. Eslestirme: karsilikli en iyi es (MNN). ON ELEME: pusula, barometre ve onceki konum sayesinde her kare
                noktasinin haritada asagi yukari nereye dusecegi biliniyor; her nokta yalniz o civardaki harita
                noktalariyla karsilastirilir (yaricap sensor hatalarindan hesaplanir). Bulunamazsa genis pencereyle
                yeniden denenir (yedek).
  5. Oylama   : MAGSAC++ homografi; birbirini dogrulayan es sayisi (inlier) = guven.
  6. Karar    : inlier >= --min-inlier ve olcek makulse KABUL, degilse "bilmiyorum".
"""
import argparse, csv, ctypes, json, math, os, pathlib, sys, time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

BURASI = pathlib.Path(__file__).resolve().parent
TAKIM = BURASI.parent
sys.path.insert(0, str(BURASI))
import xfeat_np  # noqa: E402

IMG_W, IMG_H = 640, 480
IPUCU_SUTUNLARI = ("dosya_adi", "yon_tahmin_derece", "yer_izi_tahmin_m", "onceki_x_m", "onceki_y_m")


def secenekler(argv=None):
    an = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    an.add_argument("--test-seti", required=True)
    an.add_argument("--cikti", required=True)
    an.add_argument("--model", default=str(TAKIM / "model/xfeat_1024.onnx"))
    an.add_argument("--derlenmis", default=str(TAKIM / "model/tidl_xfeat_1024"), help="TIDL derleme ciktisi")
    an.add_argument("--harita", default=str(TAKIM / "model/harita_2021_0.5m.npz"), help="haritanin hazir noktalari")
    an.add_argument("--arka", choices=["otomatik", "tidl", "cpu"], default="otomatik",
                    help="otomatik: hizlandirici varsa onu, yoksa CPU (yuksek sesle uyarir)")
    an.add_argument("--tuval", type=int, default=1024)
    an.add_argument("--pencere", type=float, default=1000.0, help="genis arama penceresi kenari (m)")
    an.add_argument("--on-eleme", choices=["acik", "kapali"], default="acik")
    an.add_argument("--yedek", choices=["acik", "kapali"], default="kapali",
                    help="on elemeli arama kabul edilmezse genis pencereyle yeniden dene. Varsayilan kapali: iki asamali "
                         "oylamayla 500 dogrulama karesinde (onceki konum 150 m hatali olanlar dahil) hic ek kare bulmadi, "
                         "kartta en pahali adim. Onceki konum cok bayatladiginda (uzun sure bulunamayinca) acilir.")
    an.add_argument("--onceki-hata", type=float, default=75.0, help="onceki konumun en buyuk hatasi (m)")
    an.add_argument("--yon-hata", type=float, default=10.0, help="pusulanin en buyuk hatasi (derece)")
    an.add_argument("--olcek-hata", type=float, default=0.10, help="barometre/yer izi en buyuk bagil hatasi")
    an.add_argument("--egiklik-payi", type=float, default=30.0, help="kamera egikligi icin ek pay (m)")
    an.add_argument("--guvenlik-payi", type=float, default=25.0, help="modellenmeyen hatalar icin ek pay (m)")
    an.add_argument("--karo", type=int, default=None,
                    help="on elemede harita karosu kenari (piksel); verilmezse C++ cekirdekle 32, numpy yedegiyle 128")
    an.add_argument("--grup", type=int, default=None,
                    help="on elemede kare noktasi grubu kenari (piksel); verilmezse C++ cekirdekle 64, numpy yedegiyle 128")
    an.add_argument("--esik-px", type=float, default=4.0)
    an.add_argument("--oylama", choices=["iki", "magsac"], default="iki",
                    help="iki: once benzerlik (2 noktali ornek), sonra onun oylarindan homografi; magsac: dogrudan homografi")
    an.add_argument("--benzerlik-esik-px", type=float, default=32.0,
                    help="iki asamali oylamada ilk asamanin esigi (kamera egikliginin kenarda yaptigi 25-40 px sapmayi kapsar)")
    an.add_argument("--duzeltme-ceza", type=float, default=1.0,
                    help="oylamadan sonra merkezi butun oylardan yeniden hesaplarken egiklik ve kesmeye verilen ceza; 0 = duzeltme kapali")
    an.add_argument("--min-inlier", type=int, default=60, help="kabul icin gereken en az oy")
    an.add_argument("--top-k", type=int, default=4096)
    an.add_argument("--sure-siniri", type=float, default=1650.0,
                    help="bu kadar saniye gecince kalan kareler islenmez (juri siniri 1800 sn)")
    an.add_argument("--n", type=int, default=0, help="yalniz ilk n kare (0 = hepsi)")
    an.add_argument("--surec", type=int, default=1,
                    help="kareleri paylasan surec sayisi. Kareler birbirinden bagimsiz (onceki konum ipucudan gelir), "
                         "bu yuzden sonuc surec sayisindan etkilenmez; harita bir kez yuklenir, surecler ortak kullanir")
    a = an.parse_args(argv)
    # Kartta olculdu (20.12, kare basina eslestirme): karo/grup 128/128 1575 ms, 64/64 1350 ms, 32/64 1254 ms.
    # numpy yedeginde kucuk karo Python dongusunu uzatir -> orada 128/128 kalir.
    hizli = xfeat_np.HIZLI is not None
    a.karo = a.karo or (32 if hizli else 128)
    a.grup = a.grup or (64 if hizli else 128)
    return a


def log(*a):
    print(*a, file=sys.stderr, flush=True)


class Ag:
    """XFeat agi. Kartta TIDLExecutionProvider ile hizlandiricida; bilgisayarda TI'nin taklidi ya da CPU."""

    def __init__(self, model, derlenmis, arka):
        import onnxruntime as rt
        self.mevcut = rt.get_available_providers()
        self.hizlandirici = False
        if arka != "cpu" and "TIDLExecutionProvider" in self.mevcut:
            sec = {"artifacts_folder": str(derlenmis), "debug_level": 0}
            if os.environ.get("TIDL_TOOLS_PATH"):        # yalniz bilgisayardaki taklitte gerekir
                sec["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
            self.s = rt.InferenceSession(str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                         provider_options=[sec, {}])
            self.hizlandirici = "TIDLExecutionProvider" in self.s.get_providers()
        elif arka == "tidl":
            sys.exit(f"HATA: --arka tidl istendi ama TIDLExecutionProvider yok. Mevcut: {self.mevcut}")
        else:
            if arka == "otomatik":
                log("UYARI: TIDLExecutionProvider YOK -> ag CPU'da calisacak (cok yavas). Mevcut:", self.mevcut,
                    "| Kartta /opt/t3-edgeai-env yuklu mu? (sudo ortam degiskenlerini siler)")
            self.s = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.saglayicilar = self.s.get_providers()
        log("ag:", "HIZLANDIRICI (TIDL)" if self.hizlandirici else "CPU", "| saglayicilar:", self.saglayicilar)
        self.giris = self.s.get_inputs()[0].name
        self.adlar = [o.name for o in self.s.get_outputs()]

    def __call__(self, x):
        o = dict(zip(self.adlar, self.s.run(None, {self.giris: x})))
        return o["tanimlar"], o["nokta_logit"], o["guven"]


def sorgu_hazirla(img, yaw, yer_izi, gsd, S):
    """Kareyi kuzey-yukari, harita cozunurlugune, SxS tuvalin ortasina koy. Aff3: kare pikseli -> tuval pikseli."""
    s = (yer_izi / IMG_W) / gsd
    c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[c, -sn], [sn, c]]) * s
    t = np.array([S / 2, S / 2]) - R @ [IMG_W / 2, IMG_H / 2]
    Aff = np.hstack([R, t[:, None]])
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hazir = cv2.warpAffine(gri, Aff, (S, S), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    maske = cv2.warpAffine(np.full((IMG_H, IMG_W), 255, np.uint8), Aff, (S, S), flags=cv2.INTER_NEAREST)
    return hazir, maske, np.vstack([Aff, [0, 0, 1]])


def mnn_genis(dq, dh, parca=16384):
    """Karsilikli en iyi es, penceredeki BUTUN harita noktalariyla. C++/NEON int8 hazirsa onu kullanir."""
    nq = len(dq)
    if nq == 0 or len(dh) == 0:
        return np.zeros((0, 2), np.int64)
    if xfeat_np.HIZLI is not None:
        dq8 = xfeat_np.nicemle_i8(dq) if dq.dtype != np.int8 else np.ascontiguousarray(dq)
        dh8 = xfeat_np.nicemle_i8(dh) if dh.dtype != np.int8 else np.ascontiguousarray(dh)
        out = np.empty((nq, 2), dtype=np.int32)
        i8p = ctypes.POINTER(ctypes.c_int8)
        n = xfeat_np.HIZLI.sahin_mnn_genis_i8(
            dq8.ctypes.data_as(i8p), nq,
            dh8.ctypes.data_as(i8p), len(dh8),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out[:n].astype(np.int64)
    en_iyi = np.full(nq, -np.inf, np.float32)
    arg_q = np.zeros(nq, np.int64)
    for s in range(0, len(dh), parca):
        c = dq @ dh[s:s + parca].T
        j = c.argmax(1)
        v = c[np.arange(nq), j]
        daha = v > en_iyi
        en_iyi[daha], arg_q[daha] = v[daha], j[daha] + s
    J, ters = np.unique(arg_q, return_inverse=True)
    geri = (dh[J] @ dq.T).argmax(1)
    i0 = np.arange(nq)
    ok = geri[ters] == i0
    return np.stack([i0[ok], arg_q[ok]], 1)


class KaroluHarita:
    """Harita noktalari bir kez, G x G piksellik karolara gore siralanir: her karonun noktalari bellekte yan yana
    durur, on elemede kopyalanmadan dilim olarak okunur (16.12 olculdu: kopyalamali surum kazancin cogunu yiyordu)."""

    def __init__(self, nokta, tanim, G):
        self.G = G
        tx, ty = (nokta[:, 0] // G).astype(np.int64), (nokta[:, 1] // G).astype(np.int64)
        self.ntx, self.nty = int(tx.max()) + 1, int(ty.max()) + 1
        anahtar = ty * self.ntx + tx
        sira = np.argsort(anahtar, kind="stable")
        self.nokta, self.tanim = nokta[sira], np.ascontiguousarray(tanim[sira])
        self.bas = np.searchsorted(anahtar[sira], np.arange(self.ntx * self.nty + 1))
        self.bas_i32 = np.ascontiguousarray(self.bas, dtype=np.int32)
        self.tanim_i8 = xfeat_np.nicemle_i8(self.tanim) if xfeat_np.HIZLI is not None else None


def mnn_yerel(kp, dq, kh, o_px, S, R_px, QB):
    """On elemeli karsilikli en iyi es. Kare noktasi q'nun haritada BEKLENEN yeri = kp - tuval merkezi + onceki konum.
    Kare noktalari QB x QB'lik gruplara ayrilir; bir grup, beklenen yerlerinin kutusu R_px genisletilerek ulasilan
    harita karolariyla karsilastirilir (bu kutu, gruptaki her noktanin R_px yaricapli dairesini kapsar). Harita karolari
    satir satir bellekte yan yana durdugu icin her karsilastirma kopyasiz dilimle yapilir. Her (q, m) cifti tek bir kez
    degerlendirilir; iki yonun en iyisi ayni izinli ciftler uzerinden -> tutarli karsilikli es.
    Donen es: (kare noktasi sirasi, kh icindeki harita noktasi sirasi)."""
    G, nq = kh.G, len(kp)
    if nq == 0:
        return np.zeros((0, 2), np.int64)
    if xfeat_np.HIZLI is not None and kh.tanim_i8 is not None:
        kp_f = np.ascontiguousarray(kp, dtype=np.float32)
        dq8 = xfeat_np.nicemle_i8(dq)
        out = np.empty((nq, 2), dtype=np.int32)
        i8p = ctypes.POINTER(ctypes.c_int8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        n = xfeat_np.HIZLI.sahin_mnn_yerel_i8(
            kp_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dq8.ctypes.data_as(i8p), nq,
            kh.tanim_i8.ctypes.data_as(i8p), len(kh.nokta),
            kh.bas_i32.ctypes.data_as(i32p),
            int(G), int(kh.ntx), int(kh.nty),
            float(o_px[0]), float(o_px[1]), float(S), float(R_px), int(QB),
            out.ctypes.data_as(i32p),
        )
        return out[:n].astype(np.int64)
    bek = kp.astype(np.float64) + (o_px - S / 2)
    anahtar = (bek[:, 1] // QB).astype(np.int64) * 100000 + (bek[:, 0] // QB).astype(np.int64)
    sira = np.argsort(anahtar, kind="stable")
    bek, dqs, anahtar = bek[sira], np.ascontiguousarray(dq[sira]), anahtar[sira]
    _, basl = np.unique(anahtar, return_index=True)
    sonl = np.append(basl[1:], nq)
    q_en = np.full(nq, -np.inf, np.float32); q_arg = np.full(nq, -1, np.int64)
    m_en = np.full(len(kh.nokta), -np.inf, np.float32); m_arg = np.full(len(kh.nokta), -1, np.int64)
    for s0, s1 in zip(basl, sonl):
        lo, hi = bek[s0:s1].min(0) - R_px, bek[s0:s1].max(0) + R_px
        tx0, tx1 = max(0, int(lo[0] // G)), min(kh.ntx - 1, int(hi[0] // G))
        ty0, ty1 = max(0, int(lo[1] // G)), min(kh.nty - 1, int(hi[1] // G))
        if tx0 > tx1 or ty0 > ty1:
            continue
        dqb, qe, qa = dqs[s0:s1], q_en[s0:s1], q_arg[s0:s1]
        for ty in range(ty0, ty1 + 1):
            a, b = kh.bas[ty * kh.ntx + tx0], kh.bas[ty * kh.ntx + tx1 + 1]
            if a == b:
                continue
            c = dqb @ kh.tanim[a:b].T                              # (grup x harita satir dilimi), kopyasiz
            j = c.argmax(1)
            v = c[np.arange(s1 - s0), j]
            iyi = v > qe
            qe[iyi] = v[iyi]; qa[iyi] = j[iyi] + a
            i = c.argmax(0)
            w = c[i, np.arange(b - a)]
            me, ma = m_en[a:b], m_arg[a:b]
            iyi = w > me
            me[iyi] = w[iyi]; ma[iyi] = i[iyi] + s0
    t = np.nonzero(q_arg >= 0)[0]
    ok = m_arg[q_arg[t]] == t
    return np.stack([sira[t[ok]], q_arg[t[ok]]], 1)


def yaricap_m(a, yer_izi_tahmin):
    """On eleme yaricapi: bir kare noktasinin haritadaki gercek yeri, beklenen yerinden en cok ne kadar uzak olabilir.
    = onceki konum hatasi + (pusula ve olcek hatasinin kenardaki noktayi kaydirmasi) + egiklik payi + guvenlik payi."""
    e, t = a.olcek_hata, math.radians(a.yon_hata)
    iz_en_cok = yer_izi_tahmin / (1 - e)                       # gercek yer izi en cok bu kadar
    yarim_kosegen = 0.5 * math.hypot(1.0, IMG_H / IMG_W) * iz_en_cok   # 640x480 karenin merkezden en uzak noktasi
    kayma = max(abs(complex(k * math.cos(t), k * math.sin(t)) - 1) for k in (1 - e, 1 + e))
    return a.onceki_hata + kayma * yarim_kosegen + a.egiklik_payi + a.guvenlik_payi


def merkez_duzelt(p_s, p_h, H, S, ceza, tur=8, esik=4.0):
    """Oylamanin buldugu H'yi, yakinindaki butun eslerle agirlikli en kucuk karelerle iyilestir.
    Neden: oylar karenin bir kosesinde toplaninca serbest homografi oradaki kucuk hatayi egiklik sanip kare merkezine
    uzatiyor (cok oylu ama 10-30 m kayik sonuclar). Kamera asagi baktigi icin egiklik ve kesme kucuktur -> bu 4 terime
    ceza verilir: oylar kareye yayilmissa veri baskin cikar, bir kosedeyse donusum benzerlige yaklasir.
    Ceza 500 dogrulama/zor karede secildi (0,3-3 arasi benzer): en buyuk hata 32,5 -> 10,4 m, ortalama 1,68 -> 1,39 m."""
    p_s, p_h = p_s.astype(np.float64), p_h.astype(np.float64)
    uzak = lambda M, s, h: np.linalg.norm(cv2.perspectiveTransform(s[:, None], M)[:, 0] - h, axis=1)
    yakin = uzak(H, p_s, p_h) < 3 * esik
    if yakin.sum() < 8:
        return H
    s, h = p_s[yakin], p_h[yakin]
    o, b = h.mean(0), 400.0                                     # sayisal denge icin merkezle ve olcekle
    T1 = np.array([[1 / b, 0, -S / 2 / b], [0, 1 / b, -S / 2 / b], [0, 0, 1]])
    T2 = np.array([[1 / b, 0, -o[0] / b], [0, 1 / b, -o[1] / b], [0, 0, 1]])
    X, Y = ((s - S / 2) / b).T
    U, V = ((h - o) / b).T
    P = T2 @ H @ np.linalg.inv(T1)
    P /= P[2, 2]
    w, bir, sifir = np.ones(len(s)), np.ones(len(s)), np.zeros(len(s))
    L = np.diag([1e-9, 1e-9, ceza, ceza, 1e-9, 1e-9, ceza, ceza])
    T2i, M = np.linalg.inv(T2), H
    for _ in range(tur):
        # A = [[a, -b], [b, a]] (benzerlik) + [[c, d], [d, -c]] (kesme); g = egiklik. Payda bir onceki turdan alinir.
        pay = 1 + P[2, 0] * X + P[2, 1] * Y
        Z = np.concatenate([np.stack([X, -Y, X, Y, bir, sifir, -U * X, -U * Y], 1) / pay[:, None],
                            np.stack([Y, X, -Y, X, sifir, bir, -V * X, -V * Y], 1) / pay[:, None]])
        q = np.concatenate([U / pay, V / pay])
        ZW = Z * np.concatenate([w, w])[:, None]
        c = np.linalg.solve(ZW.T @ Z + L, ZW.T @ q)
        P = np.array([[c[0] + c[2], -c[1] + c[3], c[4]], [c[1] + c[3], c[0] - c[2], c[5]], [c[6], c[7], 1.0]])
        M = T2i @ P @ T1
        w = np.clip(1 - (uzak(M, s, h) / (2 * esik)) ** 2, 0, None) ** 2      # uzak es yumusakca agirliksizlasir
        if w.sum() < 8 or not np.isfinite(M).all():
            log("UYARI: merkez duzeltmesi dagildi -> oylamanin homografisi kullaniliyor")
            return H
    return M


def oylama(kp, H_nokta_ic, es, Aff3, a):
    """Eslerden homografi (MAGSAC++, istege bagli once benzerlik).
    -> (inlier, olcek, merkez_px, Htop) ya da (0, 0, None, None). Htop: kare pikseli -> harita pikseli (demo yonu buradan okur)."""
    if len(es) < 8:
        return 0, 0.0, None, None
    p_s = kp[es[:, 0]].astype(np.float32)
    p_h = H_nokta_ic[es[:, 1]].astype(np.float32)
    if a.oylama == "iki":
        # Kare pusulayla kuzey-yukari, barometreyle harita olcegine getirildi -> gercek donusum kaydirma + kucuk donme/olcek
        # (benzerlik) arti biraz egiklik. Benzerlik 2 esten kurulur: dogru es orani %5 iken rastgele bir ornegin dogru olma
        # olasiligi %0,25 (homografinin 4 esinde %0,0006) -> 5000 denemede dogru yer kacmaz. Sonra yalniz benzerligin
        # oylarindan homografi kurulur, oylar TUM esler uzerinde ayni 4 px tanimiyla sayilir.
        A, inl1 = cv2.estimateAffinePartial2D(p_s, p_h, method=cv2.RANSAC, ransacReprojThreshold=a.benzerlik_esik_px,
                                              maxIters=5000, confidence=0.999)
        if A is None or inl1 is None or int(inl1.sum()) < 8:
            return 0, 0.0, None, None
        sec = inl1.ravel() > 0
        H, _ = cv2.findHomography(p_s[sec], p_h[sec], cv2.USAC_MAGSAC, a.esik_px, maxIters=5000, confidence=0.999)
        if H is None:
            return 0, 0.0, None, None
        inl = np.linalg.norm(cv2.perspectiveTransform(p_s[:, None], H)[:, 0] - p_h, axis=1) < a.esik_px
    else:
        H, inl = cv2.findHomography(p_s, p_h, cv2.USAC_MAGSAC, a.esik_px, maxIters=5000, confidence=0.999)
        if H is None:
            return 0, 0.0, None, None
    oy = int(inl.sum())                                        # guven = oylamanin kendi oyu (duzeltme kabulu degistirmez)
    if a.duzeltme_ceza > 0 and oy >= a.min_inlier:
        H = merkez_duzelt(p_s, p_h, H, a.tuval, a.duzeltme_ceza, esik=a.esik_px)
    Htop = H @ Aff3
    kose = np.float32([[[0, 0]], [[IMG_W, 0]], [[IMG_W, IMG_H]], [[0, IMG_H]]])
    bulunan = cv2.perspectiveTransform(kose, Htop)
    beklenen = cv2.perspectiveTransform(kose, Aff3)
    oran = cv2.contourArea(bulunan) / max(cv2.contourArea(beklenen), 1e-6)
    olcek = math.sqrt(oran) if (cv2.isContourConvex(bulunan.astype(np.float32)) and oran > 0) else 0.0
    m = Htop @ [IMG_W / 2, IMG_H / 2, 1]
    return oy, olcek, (m[:2] / m[2]).tolist(), Htop


def kabul_mu(inlier, olcek, merkez, a):
    return merkez is not None and inlier >= a.min_inlier and 0.6 < olcek < 1.6


def konum_bul(ag, img, ipucu, harita, a):
    H_nokta, H_tanim, gsd, kh = harita
    S = a.tuval
    t0 = time.perf_counter()
    hazir, maske, Aff3 = sorgu_hazirla(img, float(ipucu["yon_tahmin_derece"]), float(ipucu["yer_izi_tahmin_m"]), gsd, S)
    t1 = time.perf_counter()
    ham = ag(xfeat_np.on_isle(hazir, maske))
    t2 = time.perf_counter()
    kp, d, _ = xfeat_np.nokta_ve_tanim(*ham, top_k=a.top_k)
    dar = cv2.erode(maske, np.ones((17, 17), np.uint8))       # kenardaki sahte koseleri at
    if len(kp):
        gec = dar[kp[:, 1].astype(int), kp[:, 0].astype(int)] > 0
        kp, d = kp[gec], d[gec]
    t3 = time.perf_counter()
    o = np.array([float(ipucu["onceki_x_m"]), float(ipucu["onceki_y_m"])]) / gsd
    yp = a.pencere / 2 / gsd
    s = dict(n_sorgu=len(kp), n_harita=0, yontem="", n_esle=0, inlier=0, olcek=0.0, merkez_px=None, donusum=None,
             yaricap_m=None, hazirlik_ms=(t1 - t0) * 1e3, ag_ms=(t2 - t1) * 1e3, son_islem_ms=(t3 - t2) * 1e3)
    esle_s = oy_s = 0.0
    denemeler = (["yerel", "genis"] if a.yedek == "acik" else ["yerel"]) if a.on_eleme == "acik" else ["genis"]
    for yontem in denemeler:
        if not len(kp):
            break
        u0 = time.perf_counter()
        if yontem == "yerel":
            R_m = yaricap_m(a, float(ipucu["yer_izi_tahmin_m"]))
            s["yaricap_m"] = R_m
            es, noktalar = mnn_yerel(kp, d, kh, o, S, R_m / gsd, a.grup), kh.nokta
        else:
            ic = np.nonzero((H_nokta[:, 0] >= o[0] - yp) & (H_nokta[:, 0] < o[0] + yp) &
                            (H_nokta[:, 1] >= o[1] - yp) & (H_nokta[:, 1] < o[1] + yp))[0]
            s["n_harita"] = len(ic)
            if not len(ic):
                break
            Hn, Ht = H_nokta[ic], H_tanim[ic]
            es, noktalar = mnn_genis(d, Ht), Hn
        u1 = time.perf_counter()
        inlier, olcek, merkez, Hbul = oylama(kp, noktalar, es, Aff3, a)
        u2 = time.perf_counter()
        esle_s += u1 - u0; oy_s += u2 - u1
        s.update(yontem=yontem, n_esle=len(es), inlier=inlier, olcek=olcek, merkez_px=merkez, donusum=Hbul)
        if kabul_mu(inlier, olcek, merkez, a):
            break
    s["esle_ms"], s["oylama_ms"] = esle_s * 1e3, oy_s * 1e3
    s["kabul"] = kabul_mu(s["inlier"], s["olcek"], s["merkez_px"], a)
    s["sure_ms"] = (time.perf_counter() - t0) * 1e3
    return s


def ipuclarini_oku(test_seti):
    """etiketler.csv'den YALNIZ ipucu sutunlari. Cevap sutunlari burada atilir, programin geri kalanina girmez."""
    with open(pathlib.Path(test_seti) / "etiketler.csv", newline="") as f:
        return [{k: satir[k] for k in IPUCU_SUTUNLARI} for satir in csv.DictReader(f)]


_ORT = {}     # main() doldurur; --surec > 1 iken catallanan surecler bunu miras alir


def _ag_ac():
    a = _ORT["a"]
    return Ag(a.model, a.derlenmis, a.arka)


def _ag_kapat(ag):
    """Cip oturumunu ACIKCA kapat. Kapatilmadan cikan surec (os._exit) cipte kaynak birakiyor: 17.12'de kartta
    olculdu, kapatmayan 4 surecli bir kosudan sonra hicbir oturum acilamadi ("Create state function failed"),
    ancak yeniden baslatma duzeltti; elle kapatinca 5 tur x 4 oturum sorunsuz acildi."""
    if ag is not None:
        ag.s = None
    import gc
    gc.collect()


def _isci(k, n, kuyruk):
    """k. surec: k, k+n, k+2n ... karelerini isler, her sonucu kuyruga yazar. Is parcacigi 1 (n surec x 1 = n cekirdek)."""
    cv2.setNumThreads(1)
    ag = None
    try:
        ag = _ORT["ag"] = _ag_ac()
        kuyruk.put(("bilgi", k, (ag.hizlandirici, ag.saglayicilar, ag.mevcut)))
        for i in range(k, len(_ORT["ipuclari"]), n):
            kuyruk.put(("kare", i, _kare_isle(i)))
    except BaseException as e:                       # sessiz olmesin: ana surec bu surecin kalan karelerini kendisi isler
        kuyruk.put(("hata", k, f"{type(e).__name__}: {e}"))
    finally:
        _ORT["ag"] = None
        _ag_kapat(ag)
        kuyruk.put(("bitti", k, None))


def _cok_surec(a, ipuclari, basla):
    """Kareleri a.surec surece paylastirir; sonuclari kare sirasiyla dondurur (liste). Harita, catallanmadan once
    yuklendigi icin kopyalanmaz, ortak kullanilir."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    kuyruk = ctx.Queue()
    surecler = [ctx.Process(target=_isci, args=(k, a.surec, kuyruk), daemon=True) for k in range(a.surec)]
    for s in surecler:
        s.start()
    import queue
    sonuc, bilgi, bitenler = {}, None, set()
    while len(bitenler) < a.surec:
        try:
            tur, k, v = kuyruk.get(timeout=10)
        except queue.Empty:                          # "bitti" demeden olen surec (or. bellek yetmezligi) beklenmesin
            for k, s in enumerate(surecler):
                if k not in bitenler and not s.is_alive():
                    time.sleep(1)
                    if kuyruk.empty():
                        log(f"HATA: surec {k} haber vermeden oldu (cikis kodu {s.exitcode})")
                        bitenler.add(k)
            continue
        if tur == "kare":
            sonuc[k] = v
            if len(sonuc) % 25 == 0:
                log(f"  {len(sonuc)}/{len(ipuclari)} kare, {time.perf_counter() - basla:.0f} sn")
        elif tur == "bilgi":
            bilgi = bilgi or v
            if not v[0]:
                log(f"UYARI: surec {k} agi HIZLANDIRICIDA ACAMADI -> CPU'da (yavas)")
        elif tur == "hata":
            log(f"HATA: surec {k} coktu: {v}")
        else:
            bitenler.add(k)
    for s in surecler:
        s.join()
    kalan = [i for i in range(len(ipuclari)) if i not in sonuc]
    if kalan:
        log(f"UYARI: {len(kalan)} kare surecler tarafindan islenemedi -> ana surecte tek tek isleniyor")
        _ORT["ag"] = _ag_ac()
        try:
            bilgi = bilgi or (_ORT["ag"].hizlandirici, _ORT["ag"].saglayicilar, _ORT["ag"].mevcut)
            for i in kalan:
                sonuc[i] = _kare_isle(i)
        finally:
            _ag_kapat(_ORT.pop("ag"))
    return [sonuc[i] for i in range(len(ipuclari))], bilgi


def _kare_isle(i):
    """Bir kare -> (tahminler.csv satiri, durum). Durum: islendi | islenmedi (sure siniri) | okunamadi."""
    a, ipucu = _ORT["a"], _ORT["ipuclari"][i]
    gsd = _ORT["harita"][2]
    satir = dict(dosya_adi=ipucu["dosya_adi"], islendi=0, kabul=0)
    if time.perf_counter() - _ORT["basla"] > a.sure_siniri:
        return satir, "islenmedi"
    img = cv2.imread(str(pathlib.Path(a.test_seti) / "ornekler" / ipucu["dosya_adi"]))
    if img is None:
        log("UYARI: okunamadi, bulunamadi sayiliyor:", ipucu["dosya_adi"])
        return satir, "okunamadi"
    s = konum_bul(_ORT["ag"], img, ipucu, _ORT["harita"], a)
    m = s.pop("merkez_px")
    s.pop("donusum")                                     # yalniz canli demo kullanir (yon takibi)
    satir.update(islendi=1, kabul=int(s.pop("kabul")),
                 bulunan_x_m="" if m is None else round(m[0] * gsd, 3),
                 bulunan_y_m="" if m is None else round(m[1] * gsd, 3),
                 **{k: (round(v, 3) if isinstance(v, float) else ("" if v is None else v)) for k, v in s.items()})
    return satir, "islendi"


def main(argv=None):
    a = secenekler(argv)
    basla = time.perf_counter()
    ipuclari = ipuclarini_oku(a.test_seti)
    if a.n:
        ipuclari = ipuclari[:a.n]
    z = np.load(a.harita)
    H_nokta = z["nokta"].astype(np.float32)
    H_tanim = z["tanim"].astype(np.float32)        # float16 -> float32 bir kez (kare basina cevirmemek icin)
    gsd = float(z["gsd"])
    kh = KaroluHarita(H_nokta, H_tanim, a.karo) if a.on_eleme == "acik" else None
    log(f"harita: {len(H_nokta)} nokta @ {gsd} m/piksel | {len(ipuclari)} kare | on eleme {a.on_eleme}, yedek {a.yedek}, "
        f"kabul >= {a.min_inlier} oy | oylama {a.oylama}" + (f" ({a.benzerlik_esik_px:g} px)" if a.oylama == "iki" else ""))
    cekirdek = "C++ int8 (src/_hizli.so)" if xfeat_np.HIZLI is not None else "numpy yedegi (YAVAS; once: bash kurulum.sh)"
    log(f"son islem + eslestirme: {cekirdek} | karo {a.karo}, grup {a.grup}")
    global _ORT
    _ORT = dict(a=a, ipuclari=ipuclari, harita=(H_nokta, H_tanim, gsd, kh), basla=basla, ag=None)
    if a.surec > 1:
        sonuclar, ag_bilgi = _cok_surec(a, ipuclari, basla)     # hepsi burada islenir, asagida yalniz yazilir
    else:
        _ORT["ag"] = _ag_ac()
        ag_bilgi = (_ORT["ag"].hizlandirici, _ORT["ag"].saglayicilar, _ORT["ag"].mevcut)
        sonuclar = map(_kare_isle, range(len(ipuclari)))
    hazir_sn = time.perf_counter() - basla
    cikti = pathlib.Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)
    alanlar = ["dosya_adi", "islendi", "kabul", "bulunan_x_m", "bulunan_y_m", "inlier", "olcek", "yontem", "yaricap_m",
               "n_sorgu", "n_harita", "n_esle", "sure_ms", "hazirlik_ms", "ag_ms", "son_islem_ms", "esle_ms", "oylama_ms"]
    islenmeyen = okunamayan = 0
    with open(cikti / "tahminler.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for i, (satir, durum) in enumerate(sonuclar):
            islenmeyen += durum == "islenmedi"
            okunamayan += durum == "okunamadi"
            w.writerow(satir)
            if a.surec == 1 and (i + 1) % 25 == 0:
                log(f"  {i + 1}/{len(ipuclari)} kare, {time.perf_counter() - basla:.0f} sn")
    if a.surec == 1:
        _ag_kapat(_ORT.pop("ag"))
    if islenmeyen:
        log(f"UYARI: sure siniri ({a.sure_siniri:.0f} sn) asildi -> {islenmeyen} kare ISLENMEDI, bulunamadi sayilacak")
    calisma = dict(cekirdek=cekirdek, hizlandirici=ag_bilgi[0], saglayicilar=ag_bilgi[1], mevcut_saglayicilar=ag_bilgi[2], surec=a.surec,
                   hazirlik_sn=hazir_sn, toplam_sn=time.perf_counter() - basla, islenmeyen=islenmeyen,
                   okunamayan=okunamayan, secenekler=vars(a))
    (cikti / "calisma.json").write_text(json.dumps(calisma, indent=1, ensure_ascii=False))
    log(f"bitti: {len(ipuclari)} kare, {calisma['toplam_sn']:.0f} sn -> {cikti / 'tahminler.csv'}")


if __name__ == "__main__":
    main()
