"""XFeat ince ayar (fine-tuning): cok-yilli (2018-2021-2024) farkli bolge hava fotograflariyla
orman/tarla/patika ve bina mevsim/yil dayanikliligini artirma deneyi.

- Test/dogrulama bolgesi (Bern x2595-2596, y1196-1197) egitime ASLA girmez (veri/egitim_ft/ kullanilir).
- Mevcut modele dokunmaz; cikti deney/sonuclar/finetune/ altina yazilir.
- Her dogrulama adiminda 2021 harita ozellikleri yeni agirlikla cikarilip t2_2018 (150) ve t2_2024 (150)
  dogrulama setlerinde birebir konum.py oylama/esigiyle (60 oy) olculur (test seti ASLA kullanilmaz).
"""
import argparse, csv, json, math, os, pathlib, random, sys, time
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "harici/accelerated_features"))
sys.path.insert(0, str(KOK / "challenge-01/takimlar/sahin/src"))
sys.path.insert(0, str(KOK / "deney"))
from modules.model import XFeatModel  # noqa: E402
from modules.xfeat import XFeat  # noqa: E402
import konum as K  # noqa: E402
import xfeat_np  # noqa: E402


def yukle_egitim_bolgeleri(kok):
    bolgeler = []
    for bdir in sorted(kok.iterdir()):
        if not bdir.is_dir() or bdir.name.startswith("_"):
            continue
        resimler = []
        for p in sorted(bdir.glob("*.jpg")):
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                resimler.append((p.stem, im))
        if len(resimler) >= 2:
            bolgeler.append((bdir.name, resimler))
    assert bolgeler, f"Egitim bolgesi bulunamadi: {kok}"
    print(f"Egitim verisi yuklendi: {len(bolgeler)} bolge, {sum(len(r) for _, r in bolgeler)} goruntu", flush=True)
    return bolgeler


def rastgele_cift(bolgeler, S=512, n_ornek=512):
    """Farkli yillardan (veya %15 ayni yil) iki eslesen SxS yama ve kesin (p1, p2) piksel esleri uretir."""
    _, resimler = random.choice(bolgeler)
    if random.random() < 0.85:
        (_, imA), (_, imB) = random.sample(resimler, 2)
    else:
        _, imA = random.choice(resimler)
        imB = imA

    H0, W0 = imA.shape
    M = S + 160  # donme/kayma icin kenar payi
    y0 = random.randint(0, H0 - M)
    x0 = random.randint(0, W0 - M)
    buyukA = imA[y0:y0 + M, x0:x0 + M]
    buyukB = imB[y0:y0 + M, x0:x0 + M]

    # yamaA: buyukA'nin tam ortasindan SxS
    off = (M - S) // 2
    yamaA = buyukA[off:off + S, off:off + S].copy()

    # buyukA -> yamaA koordinati: (u, v) -> (u - off, v - off)
    # yamaA -> yamaB arasinda rastgele gercekci IHA homografisi (donme, olcek, kayma, hafif egiklik)
    aci = random.uniform(-15.0, 15.0)
    olcek = random.uniform(0.88, 1.12)
    tx = random.uniform(-24.0, 24.0)
    ty = random.uniform(-24.0, 24.0)
    cx, cy = S / 2.0, S / 2.0
    c, sn = math.cos(math.radians(aci)) * olcek, math.sin(math.radians(aci)) * olcek
    A = np.array([
        [c, -sn, (1 - c) * cx + sn * cy + tx],
        [sn, c, -sn * cx + (1 - c) * cy + ty],
        [random.uniform(-1.5e-4, 1.5e-4), random.uniform(-1.5e-4, 1.5e-4), 1.0],
    ], dtype=np.float64)

    # buyukB -> yamaB donusumu: T_off_inv sonra A
    T_shift = np.array([[1, 0, -off], [0, 1, -off], [0, 0, 1]], dtype=np.float64)
    H_buyukB_to_yamaB = A @ T_shift
    yamaB = cv2.warpPerspective(buyukB, H_buyukB_to_yamaB, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Fotometrik bozma (parlaklik, kontrast, hafif bulaniklik/gurultu)
    def boz(g):
        x = g.astype(np.float32)
        if random.random() < 0.7:
            x = x * random.uniform(0.82, 1.18) + random.uniform(-18.0, 18.0)
        if random.random() < 0.3:
            k = random.choice([3, 5])
            x = cv2.GaussianBlur(x, (k, k), random.uniform(0.4, 1.1))
        if random.random() < 0.4:
            x = x + np.random.normal(0, random.uniform(1.0, 5.0), x.shape).astype(np.float32)
        return np.clip(x, 0, 255).astype(np.float32)

    yamaA = boz(yamaA)
    yamaB = boz(yamaB)

    # 8x8 hucre merkezleri (kenardan 16 px iceride)
    gs = S // 8
    xs = np.arange(2, gs - 2) * 8 + 4.0
    ys = np.arange(2, gs - 2) * 8 + 4.0
    gx, gy = np.meshgrid(xs, ys)
    p1 = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    p1_h = np.concatenate([p1, np.ones((len(p1), 1))], 1)
    p2_h = (A @ p1_h.T).T
    p2 = p2_h[:, :2] / p2_h[:, 2:3]

    gec = (p2[:, 0] >= 16) & (p2[:, 0] < S - 16) & (p2[:, 1] >= 16) & (p2[:, 1] < S - 16)
    p1, p2 = p1[gec], p2[gec]
    if len(p1) > n_ornek:
        sec = np.random.choice(len(p1), n_ornek, replace=False)
        p1, p2 = p1[sec], p2[sec]
    return yamaA, yamaB, p1.astype(np.float32), p2.astype(np.float32)


def ornekle_grid(feat_map, pts_px, S):
    """feat_map: (1, C, H/8, W/8), pts_px: (N, 2) [x, y] -> (N, C) grid_sample."""
    # [-1, 1] araligina cevir (align_corners=False)
    gx = (pts_px[:, 0] + 0.5) / S * 2.0 - 1.0
    gy = (pts_px[:, 1] + 0.5) / S * 2.0 - 1.0
    grid = torch.stack([gx, gy], -1)[None, None]  # (1, 1, N, 2)
    out = F.grid_sample(feat_map, grid, mode="bilinear", align_corners=False)  # (1, C, 1, N)
    return out[0, :, 0, :].T  # (N, C)


def dual_softmax_cos(m1, m2, temp=20.0):
    X = F.normalize(m1, dim=-1)
    Y = F.normalize(m2, dim=-1)
    sim = (X @ Y.T) * temp
    l12 = F.log_softmax(sim, dim=1)
    l21 = F.log_softmax(sim.T, dim=1)
    with torch.no_grad():
        c12 = l12.exp().max(dim=-1)[0]
        c21 = l21.exp().max(dim=-1)[0]
        conf = c12 * c21
        acc = (sim.argmax(dim=1) == torch.arange(len(X), device=X.device)).float().mean().item()
    tgt = torch.arange(len(X), device=X.device)
    loss = F.nll_loss(l12, tgt) + F.nll_loss(l21, tgt)
    return loss, conf, acc


@torch.no_grad()
def dogrula(net, harita_gri, val_setler, dev, temel_a):
    """Mevcut agirliklarla 2021 harita noktalarini GPU'da cikarir ve t2_2018 & t2_2024'te gercek konum_bul olcer."""
    net.eval()
    t0 = time.time()
    # 1) 2021 harita noktalari (harita_ozellik.py ile ayni XFeat detectAndCompute)
    xf = XFeat(weights=None, top_k=400000)
    xf.dev = dev
    xf.net = net
    o = xf.detectAndCompute(torch.from_numpy(harita_gri)[None, None].float(), top_k=400000)[0]
    H_nokta = o["keypoints"].cpu().numpy().astype(np.float32)
    H_tanim = o["descriptors"].cpu().numpy().astype(np.float16).astype(np.float32)
    gsd = 0.5
    kh = K.KaroluHarita(H_nokta, H_tanim, temel_a.karo)
    harita = (H_nokta, H_tanim, gsd, kh)

    # Ag sarmalayicisi (xfeat_onnx.py XFeatKart ile birebir ayni: on_isle zaten normalize etti, tekrar InstanceNorm YOK!)
    from xfeat_onnx import XFeatKart
    kart_net = XFeatKart(net).eval()
    class GpuAg:
        hizlandirici = False
        def __call__(self, x_np):
            xt = torch.from_numpy(x_np).to(dev)
            f, kp, hm = kart_net(xt)
            return f.cpu().numpy(), kp.cpu().numpy(), hm.cpu().numpy()

    ag = GpuAg()
    sonuclar = {}
    for ad, yol, ipuclari, gercek in val_setler:
        b10 = kab = yan = 0
        hatalar = []
        for ip in ipuclari:
            im = cv2.imread(str(yol / "ornekler" / ip["dosya_adi"]))
            s = K.konum_bul(ag, im, ip, harita, temel_a)
            if s["kabul"]:
                kab += 1
                m = s["merkez_px"]
                gx, gy = gercek[ip["dosya_adi"]]
                d = math.hypot(m[0] * gsd - gx, m[1] * gsd - gy)
                hatalar.append(d)
                if d <= 10.0:
                    b10 += 1
                elif d >= 20.0:
                    yan += 1
        n = len(ipuclari)
        sonuclar[ad] = dict(b10=b10 / n, kab=kab / n, yan=yan / n,
                            med=float(np.median(hatalar)) if hatalar else 999.0, n=n)
    net.train()
    return sonuclar, time.time() - t0


def main():
    an = argparse.ArgumentParser()
    an.add_argument("--adim", type=int, default=2000)
    an.add_argument("--batch", type=int, default=8)
    an.add_argument("--lr", type=float, default=1.2e-4)
    an.add_argument("--dogrula-aralik", type=int, default=400)
    an.add_argument("--cikti", default="deney/sonuclar/finetune")
    an.add_argument("--tohum", type=int, default=42)
    args = an.parse_args()

    random.seed(args.tohum); np.random.seed(args.tohum); torch.manual_seed(args.tohum)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)

    cikti = pathlib.Path(args.cikti); cikti.mkdir(parents=True, exist_ok=True)
    bolgeler = yukle_egitim_bolgeleri(KOK / "veri/egitim_ft")

    # Dogrulama haritasi ve setleri (yalniz veri/dogrulama, test-seti ASLA yok!)
    im_h = cv2.imread(str(KOK / "veri/harita/swissimage_2021_x2595-2596_y1196-1197_0.25m.jpg"))
    harita_gri = cv2.cvtColor(cv2.resize(im_h, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    temel_a = K.secenekler(["--test-seti", "-", "--cikti", "-"])
    val_setler = []
    for ad in ("t2_2018", "t2_2024"):
        yol = KOK / "veri/dogrulama" / ad
        ipuclari = K.ipuclarini_oku(yol)
        with open(yol / "etiketler.csv") as f:
            gercek = {r["dosya_adi"]: (float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(f)}
        val_setler.append((ad, yol, ipuclari, gercek))

    # Model + dondurulmus ogretmen
    w_yol = KOK / "harici/accelerated_features/weights/xfeat.pt"
    net = XFeatModel().to(dev)
    net.load_state_dict(torch.load(w_yol, map_location=dev))
    tea = XFeatModel().to(dev).eval()
    tea.load_state_dict(torch.load(w_yol, map_location=dev))
    for p in tea.parameters():
        p.requires_grad = False

    # keypoint_head ve fine_matcher dondurulur (keskin kose bulucu korunur)
    for p in net.keypoint_head.parameters():
        p.requires_grad = False
    for p in net.fine_matcher.parameters():
        p.requires_grad = False
    # BatchNorm momentum dusuk tutulur ki onceden egitilmis istatistikler sarsilmasin
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.02

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.adim, eta_min=args.lr * 0.05)

    # Adim 0: Baz cizgi olcumu (orijinal xfeat.pt)
    baz, dt = dogrula(net, harita_gri, val_setler, dev, temel_a)
    ort_baz = 0.5 * (baz["t2_2018"]["b10"] + baz["t2_2024"]["b10"])
    print(f"[ADIM    0 | BAZ ] t2_2018={baz['t2_2018']['b10']*100:5.1f}% (yan={baz['t2_2018']['yan']*100:.1f}%) | "
          f"t2_2024={baz['t2_2024']['b10']*100:5.1f}% (yan={baz['t2_2024']['yan']*100:.1f}%) | "
          f"ORT={ort_baz*100:5.2f}% ({dt:.1f} sn)", flush=True)

    en_iyi = ort_baz
    log_kayit = [dict(adim=0, ort=ort_baz, **baz)]
    net.train()
    # Dondurulmus basliklar eval kalsin
    net.keypoint_head.eval(); net.fine_matcher.eval()

    t_bas = time.time()
    s_loss = s_ds = s_rel = s_acc = 0.0
    for adim in range(1, args.adim + 1):
        yA_l, yB_l, p1_l, p2_l = [], [], [], []
        for _ in range(args.batch):
            yA, yB, p1, p2 = rastgele_cift(bolgeler, S=512, n_ornek=512)
            yA_l.append(yA); yB_l.append(yB); p1_l.append(p1); p2_l.append(p2)
        tA = torch.from_numpy(np.stack(yA_l))[:, None].to(dev)
        tB = torch.from_numpy(np.stack(yB_l))[:, None].to(dev)

        opt.zero_grad(set_to_none=True)
        fA, _, hA = net(tA)
        fB, _, hB = net(tB)
        with torch.no_grad():
            fA_tea, _, _ = tea(tA)
            fB_tea, _, _ = tea(tB)

        loss_ds_tot = loss_rel_tot = 0.0
        acc_tot = 0.0
        n_ok = 0
        for b in range(args.batch):
            if len(p1_l[b]) < 64:
                continue
            p1t = torch.from_numpy(p1_l[b]).to(dev)
            p2t = torch.from_numpy(p2_l[b]).to(dev)
            m1 = ornekle_grid(fA[b:b+1], p1t, 512)
            m2 = ornekle_grid(fB[b:b+1], p2t, 512)
            r1 = ornekle_grid(hA[b:b+1], p1t, 512).squeeze(-1)
            r2 = ornekle_grid(hB[b:b+1], p2t, 512).squeeze(-1)
            lds, conf, acc = dual_softmax_cos(m1, m2, temp=20.0)
            lrel = 3.0 * (F.l1_loss(r1, conf) + F.l1_loss(r2, conf))
            loss_ds_tot = loss_ds_tot + lds
            loss_rel_tot = loss_rel_tot + lrel
            acc_tot += acc
            n_ok += 1

        if n_ok == 0:
            continue
        l_ds = loss_ds_tot / n_ok
        l_rel = loss_rel_tot / n_ok
        # Ogretmen koruma: hem bina bilgisini hem 8-bit aktivasyon araligini korur
        l_tea = 0.05 * (F.mse_loss(fA, fA_tea) + F.mse_loss(fB, fB_tea))
        loss = l_ds + l_rel + l_tea

        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()

        s_loss += loss.item(); s_ds += l_ds.item(); s_rel += l_rel.item(); s_acc += acc_tot / n_ok

        if adim % 100 == 0:
            print(f"  adim {adim:4d}/{args.adim} | loss={s_loss/100:.3f} (ds={s_ds/100:.3f} rel={s_rel/100:.3f}) "
                  f"| es_acc={s_acc/100*100:5.1f}% | lr={sch.get_last_lr()[0]:.1e} | {time.time()-t_bas:.0f} sn", flush=True)
            s_loss = s_ds = s_rel = s_acc = 0.0

        if adim % args.dogrula_aralik == 0 or adim == args.adim:
            son, dt = dogrula(net, harita_gri, val_setler, dev, temel_a)
            net.keypoint_head.eval(); net.fine_matcher.eval()
            ort = 0.5 * (son["t2_2018"]["b10"] + son["t2_2024"]["b10"])
            yan_max = max(son["t2_2018"]["yan"], son["t2_2024"]["yan"])
            isaret = ""
            if ort > en_iyi and yan_max == 0.0:
                en_iyi = ort
                torch.save(net.state_dict(), cikti / "xfeat_ft_eniyi.pt")
                isaret = "  <-- EN IYI KAYDEDILDI!"
            print(f"[ADIM {adim:4d} | VAL ] t2_2018={son['t2_2018']['b10']*100:5.1f}% (yan={son['t2_2018']['yan']*100:.1f}%) | "
                  f"t2_2024={son['t2_2024']['b10']*100:5.1f}% (yan={son['t2_2024']['yan']*100:.1f}%) | "
                  f"ORT={ort*100:5.2f}% (fark {(ort-ort_baz)*100:+.2f} puan) ({dt:.1f} sn){isaret}", flush=True)
            log_kayit.append(dict(adim=adim, ort=ort, **son))
            (cikti / "log.json").write_text(json.dumps(log_kayit, indent=1))

    torch.save(net.state_dict(), cikti / "xfeat_ft_son.pt")
    print(f"BITTI: baz={ort_baz*100:.2f}% -> en_iyi={en_iyi*100:.2f}% (kazanc {(en_iyi-ort_baz)*100:+.2f} puan)", flush=True)


if __name__ == "__main__":
    main()
