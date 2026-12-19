"""Eğitim: kayıtlardan pencereler, kayıt bazında bölme, 1D-CNN (gaz girdili) + GBT karşılaştırması, ONNX dışa aktarım,
test-seti/ üretimi.

Adımlar
  1. --veri klasörlerindeki .phr + .cmd.csv kayıtları okunur (veri.py): yalnız sabit gaz adımları, 1 s pencereler.
  2. Test kayıtları bütün olarak ayrılır (--test-gun ya da --test-listesi). Bir kayıt ya eğitimde ya testtedir;
     pencere düzeyinde rastgele bölme yoktur.
  3. Eğitim kayıtları içinde kayıt gruplu 5 katlı çapraz doğrulama: CNN ve GBT (spektral öznitelik + gaz).
  4. Son CNN tüm eğitim kayıtlarıyla eğitilir (isteğe bağlı: önce kamuya açık DronePropA ile ön eğitim).
  5. ONNX FP32 (TIDL derlemesi ve CPU yolu için) ve INT8 QDQ kopyası yazılır; test kayıtlarında üçü de ölçülür.
  6. test-seti/ (sınıflandırma biçimi, en çok 500 pencere) ve model/model.json yazılır.

    python -I training/egit.py --veri <kayit_klasoru> --test-listesi training/test_kayitlari.txt \
        --etiket "X500 v2" --takim .
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import ph_ortak as po  # noqa: E402
from veri import klasor_oku  # noqa: E402

torch.set_num_threads(4)


# ------------------------------------------------------------------ model
class Net(nn.Module):
    """4 evrişim bloğu, (1 x k) çekirdekler, adım (2, 2): TIDL yatay ve dikey adımın eşit olmasını ister; yükseklik 1
    olduğu için (2, 2) adımı yalnız zaman ekseninde küçültür. Global ortalama havuzlama, tek logit. ~26 k parametre."""

    def __init__(self, giris: int = 4):
        super().__init__()

        def blk(i, o, k, s):
            return [nn.Conv2d(i, o, (1, k), stride=(s, s), padding=(0, k // 2), bias=False), nn.BatchNorm2d(o),
                    nn.ReLU()]
        self.f = nn.Sequential(*blk(giris, 16, 7, 2), *blk(16, 32, 5, 2), *blk(32, 64, 5, 2), *blk(64, 64, 3, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, 1)

    def forward(self, x):                      # x: (B, 4, 1, L) -> (B, 1)
        return self.head(torch.flatten(self.pool(self.f(x)), 1))


def egit(X, y, epok=12, tohum=0, net=None, lr=2e-3):
    torch.manual_seed(tohum)
    net = net or Net()
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    pos = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, dtype=torch.float32))
    Xt, yt = torch.from_numpy(X), torch.tensor(y, dtype=torch.float32)
    g = torch.Generator().manual_seed(tohum)
    kazanc_maske = torch.tensor([1.0, 1.0, 1.0, 0.0]).view(1, 4, 1, 1)
    for _ in range(epok):
        net.train()
        for b in torch.randperm(len(Xt), generator=g).split(256):
            xb = Xt[b]
            jitter = 1 + 0.1 * torch.randn(len(b), 1, 1, 1)          # kazanç oynatma, yalnız ivme kanallarına
            xb = xb * (1 + (jitter - 1) * kazanc_maske)
            opt.zero_grad()
            lossf(net(xb).squeeze(1), yt[b]).backward()
            opt.step()
    net.eval()
    return net


def tahmin(net, X):
    with torch.no_grad():
        return torch.cat([net(torch.from_numpy(X[i:i + 2048])).squeeze(1) for i in range(0, len(X), 2048)]).numpy()


# ------------------------------------------------------------------ GBT karşılaştırması
def oznitelik(x, gaz):
    """eksen başına log RMS, basıklık, tepe çarpanı; 0-500 Hz'te 16 bant log enerjisi; baskın tepe; gaz kodu"""
    from scipy.stats import kurtosis
    x = x - x.mean(0)
    rms = np.sqrt((x ** 2).mean(0)) + 1e-9
    f = list(np.log(rms)) + list(kurtosis(x, axis=0)) + list(np.abs(x).max(0) / rms)
    P = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / po.FS_MODEL)
    kenar = np.linspace(0, po.FS_MODEL / 2, 17)
    for k in range(3):
        f += [np.log(P[(fr >= lo) & (fr < hi), k].sum() + 1e-9) for lo, hi in zip(kenar[:-1], kenar[1:])]
    m = P.sum(1)
    band = fr > 20
    f += [fr[band][np.argmax(m[band])], po.gaz_kodu(gaz)]
    return np.asarray(f, np.float32)


def gbt_egit(F, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                          random_state=0).fit(F, y)


def gbt_skor(m, F):
    p = np.clip(m.predict_proba(F)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ veri dizileri
def diziler(kayitlar):
    X, F, y, grup, gaz = [], [], [], [], []
    for gi, k in enumerate(kayitlar):
        for t, a, g, _ in k.pencereler:
            girdi = po.hazirla(a, g)
            X.append(girdi[0])
            F.append(oznitelik(girdi[0, :3, 0, :].T * po.OLCEK, g))
            y.append(k.y)
            grup.append(gi)
            gaz.append(g)
    return (np.stack(X).astype(np.float32), np.stack(F), np.array(y), np.array(grup), np.array(gaz))


def on_egitim_dizileri(harmonised: Path, kaynak: str = "dronepropa"):
    """Kamuya açık, role=train, 1 kHz kaynak (varsayılan DronePropA, CC BY 4.0): aktif bölümlerden 1 s pencere,
    gaz yerine dört motor komutunun ortalaması x 100 (vekil)."""
    import pandas as pd
    d = pd.read_csv(harmonised / "index.csv")
    d = d[(d.dataset == kaynak) & d.aug_of.isna() & (d.role == "train")]
    X, y = [], []
    for r in d.itertuples():
        z = np.load(harmonised / r.file)
        t, acc, act = z["t"], z["acc"].astype(np.float64), z["active"].astype(bool)
        cmd = z["cmd"].mean(1) if "cmd" in z.files else None
        idx = np.flatnonzero(act)
        if len(idx) == 0 or cmd is None:
            continue
        b, s = t[idx[0]] + 2.0, t[idx[-1]] - 2.0
        while b + 1.0 <= s:
            m = (t >= b) & (t < b + 1.0) & act
            if m.sum() > 900:
                X.append(po.hazirla(acc[m], 100 * float(cmd[m].mean()))[0])
                y.append(int(r.fault_type != "healthy"))
            b += 0.5
    return np.stack(X).astype(np.float32), np.array(y)


# ------------------------------------------------------------------ dışa aktarım
def onnx_yaz(net, yol: Path):
    import onnx
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    net = net.eval()
    katmanlar = list(net.f)
    birlesik = []
    i = 0
    while i < len(katmanlar):
        if isinstance(katmanlar[i], nn.Conv2d) and i + 1 < len(katmanlar) and isinstance(katmanlar[i + 1], nn.BatchNorm2d):
            birlesik.append(fuse_conv_bn_eval(katmanlar[i], katmanlar[i + 1]))
            i += 2
        else:
            birlesik.append(katmanlar[i])
            i += 1
    yalin = nn.Sequential(*birlesik, net.pool, nn.Flatten(1), net.head).eval()
    torch.onnx.export(yalin, torch.zeros(1, 4, 1, po.L), str(yol), input_names=["imu"], output_names=["logit"],
                      opset_version=13, dynamo=False, do_constant_folding=True)
    m = onnx.shape_inference.infer_shapes(onnx.load(str(yol)))   # TIDL ara katman boyutlarını grafikte arar
    m.ir_version = 8                          # karttaki onnxruntime 1.15 IR <= 9 okur
    onnx.checker.check_model(m)
    onnx.save(m, str(yol))
    return sorted({n.op_type for n in m.graph.node})


def int8_yaz(f32: Path, i8: Path, kalibrasyon: np.ndarray):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Okuyucu(CalibrationDataReader):
        def __init__(self, X):
            self.it = iter([{"imu": X[i:i + 1]} for i in range(len(X))])

        def get_next(self):
            return next(self.it, None)

    quantize_static(str(f32), str(i8), Okuyucu(kalibrasyon), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
    m = onnx.load(str(i8))
    m.ir_version = 8
    onnx.save(m, str(i8))


def onnx_skor(yol: Path, X):
    import onnxruntime as ort
    s = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
    return np.array([s.run(None, {"imu": X[i:i + 1]})[0].ravel()[0] for i in range(len(X))])


def sha256(yol: Path) -> str:
    return hashlib.sha256(Path(yol).read_bytes()).hexdigest()


# ------------------------------------------------------------------ ana akış
def kayit_metrikleri(y, skor, grup):
    """kayıt başına pencere çoğunluğu"""
    yk, sk = [], []
    for g in np.unique(grup):
        m = grup == g
        yk.append(int(y[m][0]))
        sk.append(float((skor[m] > 0).mean() - 0.5))
    r = po.ikili_metrikler(np.array(yk), np.array(sk))
    return {"kayit_dengeli_dogruluk": r["dengeli_dogruluk"], "kayit_sayisi": len(yk)}


def ozet(y, skor, grup):
    r = po.ikili_metrikler(y, skor)
    r.update(kayit_metrikleri(y, skor, grup))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def capraz_dogrulama(X, F, y, grup, epok, on_net=None):
    from sklearn.model_selection import StratifiedGroupKFold
    gy = {g: y[grup == g][0] for g in np.unique(grup)}
    k = int(min(5, min(sum(1 for v in gy.values() if v == c) for c in (0, 1))))
    if k < 2:
        return None
    sc, sg = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0).split(X, y, grup):
        baslangic = None
        if on_net is not None:
            baslangic = Net()
            baslangic.load_state_dict(on_net.state_dict())
        sc[te] = tahmin(egit(X[tr], y[tr], epok, net=baslangic, lr=1e-3 if baslangic else 2e-3), X[te])
        sg[te] = gbt_skor(gbt_egit(F[tr], y[tr]), F[te])
    return {"kat": k, "cnn": ozet(y, sc, grup), "gbt": ozet(y, sg, grup)}


def test_seti_yaz(hedef: Path, kayitlar, en_cok: int = 500):
    if hedef.exists():
        shutil.rmtree(hedef)
    (hedef / "goruntuler").mkdir(parents=True)
    (hedef / "siniflar.txt").write_text("\n".join(po.SINIFLAR) + "\n", encoding="utf-8")
    toplam = sum(len(k.pencereler) for k in kayitlar)
    oran = min(1.0, en_cok / max(toplam, 1))
    n = 0
    for k in kayitlar:
        sec = np.unique(np.linspace(0, len(k.pencereler) - 1, max(1, int(np.floor(len(k.pencereler) * oran))))
                        .round().astype(int))
        d = hedef / "goruntuler" / po.SINIFLAR[k.y]
        d.mkdir(exist_ok=True)
        for i in sec:
            t, a, g, _ = k.pencereler[i]
            po.pencere_yaz(d / f"{k.ad}_w{i:03d}.csv", t, a, g)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", nargs="+", required=True, help=".phr + .cmd.csv klasörleri")
    ap.add_argument("--test-gun", default="", help="test için bütün olarak ayrılacak gün kodları, ör. 1203")
    ap.add_argument("--test-listesi", type=Path, help="test kayıtlarının adları (satır başına bir ad)")
    ap.add_argument("--on-egitim", action="store_true", help="önce kamuya açık DronePropA ile ön eğitim")
    ap.add_argument("--harmonised", type=Path, default=HERE.parents[2] / "data" / "harmonised")
    ap.add_argument("--epok", type=int, default=12)
    ap.add_argument("--etiket", required=True, help="model.json'a yazılan açıklama (ör. 'STAND-IN pipeline testi')")
    ap.add_argument("--takim", type=Path, help="takım klasörü: model/ ve test-seti/ buraya yazılır")
    ap.add_argument("--rapor", type=Path, required=True, help="eğitim raporu (json)")
    a = ap.parse_args()
    t0 = time.time()

    kayitlar = klasor_oku(a.veri, kaydirma=0.5)
    test_adlari = set()
    if a.test_listesi:
        test_adlari |= {s.strip() for s in a.test_listesi.read_text().splitlines() if s.strip() and not s.startswith("#")}
    gunler = {g for g in a.test_gun.split(",") if g}
    egitim = [k for k in kayitlar if k.ad not in test_adlari and k.gun not in gunler]
    test = [k for k in kayitlar if k.ad in test_adlari or k.gun in gunler]
    if not test or {k.y for k in test} != {0, 1} or {k.y for k in egitim} != {0, 1}:
        sys.exit("eğitim ve test kayıtlarının ikisinde de iki sınıf da bulunmalı")
    # test pencereleri örtüşmesiz (1 s kaydırma)
    test = klasor_oku(a.veri, kaydirma=1.0)
    test = [k for k in test if k.ad in test_adlari or k.gun in gunler]
    print(f"eğitim: {len(egitim)} kayıt, test: {len(test)} kayıt")

    X, F, y, grup, gaz = diziler(egitim)
    Xt, Ft, yt, grupt, gazt = diziler(test)
    print(f"eğitim pencereleri {len(y)} (arızalı oranı {y.mean():.2f}), test pencereleri {len(yt)}")

    on_net, on_bilgi = None, None
    if a.on_egitim:
        Xp, yp = on_egitim_dizileri(a.harmonised)
        on_net = egit(Xp, yp, a.epok)
        on_bilgi = {"kaynak": "DronePropA (Mendeley 10.17632/ftdyxrr3c5.1, CC BY 4.0)", "pencere": int(len(yp))}
        print(f"ön eğitim: DronePropA {len(yp)} pencere")

    cv = capraz_dogrulama(X, F, y, grup, a.epok, on_net)
    print("çapraz doğrulama:", json.dumps(cv))

    baslangic = None
    if on_net is not None:
        baslangic = Net()
        baslangic.load_state_dict(on_net.state_dict())
    net = egit(X, y, a.epok, net=baslangic, lr=1e-3 if baslangic else 2e-3)
    gbt = gbt_egit(F, y)

    cikis = (a.takim / "model") if a.takim else a.rapor.parent / (a.rapor.stem + "_model")
    cikis.mkdir(parents=True, exist_ok=True)
    f32, i8 = cikis / "prop_cnn.onnx", cikis / "prop_cnn_int8.onnx"
    islemler = onnx_yaz(net, f32)
    rng = np.random.default_rng(0)
    kal = X[rng.choice(len(X), min(300, len(X)), replace=False)]
    int8_yaz(f32, i8, kal)
    kal_yolu = a.rapor.with_name(a.rapor.stem + "_kalibrasyon.npy")      # TIDL derlemesi için (eğitim pencereleri)
    a.rapor.parent.mkdir(parents=True, exist_ok=True)
    np.save(kal_yolu, kal[:100])

    s_torch = tahmin(net, Xt)
    s_f32, s_i8 = onnx_skor(f32, Xt), onnx_skor(i8, Xt)
    s_gbt = gbt_skor(gbt, Ft)
    sonuc_test = {"cnn_torch": ozet(yt, s_torch, grupt), "cnn_onnx_fp32": ozet(yt, s_f32, grupt),
                  "cnn_onnx_int8": ozet(yt, s_i8, grupt), "gbt": ozet(yt, s_gbt, grupt),
                  "fp32_int8_karar_uyumu": round(float(np.mean((s_f32 > 0) == (s_i8 > 0))), 4),
                  "fp32_torch_en_buyuk_fark": round(float(np.abs(s_f32 - s_torch).max()), 6)}
    gaz_kirilim = {}
    for g in np.unique(gazt):
        m = gazt == g
        if len(set(yt[m])) == 2:
            gaz_kirilim[f"%{g:.0f}"] = {"cnn_onnx_fp32": ozet(yt[m], s_f32[m], grupt[m])["dengeli_dogruluk"],
                                        "gbt": ozet(yt[m], s_gbt[m], grupt[m])["dengeli_dogruluk"]}
    sonuc_test["gaz_kirilimi_dengeli_dogruluk"] = gaz_kirilim

    n_test_dosya = None
    if a.takim:
        n_test_dosya = test_seti_yaz(a.takim / "test-seti", test)

    bilgi = {
        "aciklama": a.etiket,
        "girdi": {"ad": "imu", "sekil": [1, 4, 1, po.L], "fs_hz": po.FS_MODEL, "pencere_s": 1.0, "olcek_m_s2": po.OLCEK,
                  "gaz_kodu": "(gaz_yuzde - 40) / 10", "kanallar": ["ax", "ay", "az", "gaz_kodu"]},
        "cikti": {"ad": "logit", "sekil": [1, 1], "esik": 0.0, "pozitif_sinif": "arizali"},
        "siniflar": list(po.SINIFLAR),
        "dosyalar": {"prop_cnn.onnx": sha256(f32), "prop_cnn_int8.onnx": sha256(i8)},
        "onnx_islemleri": islemler,
        "parametre_sayisi": int(sum(p.numel() for p in Net().parameters())),
        "egitim_kayitlari": [k.ad for k in egitim],
        "test_kayitlari": [k.ad for k in test],
        "on_egitim": on_bilgi,
    }
    (cikis / "model.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rapor = {"aciklama": a.etiket, "veri": [str(v) for v in a.veri], "egitim_kayit": len(egitim), "test_kayit": len(test),
             "egitim_pencere": int(len(y)), "test_pencere": int(len(yt)), "test_seti_dosya": n_test_dosya,
             "capraz_dogrulama_egitim_icinde": cv, "test": sonuc_test, "on_egitim": on_bilgi,
             "onnx_islemleri": islemler, "sure_s": round(time.time() - t0, 1)}
    a.rapor.parent.mkdir(parents=True, exist_ok=True)
    a.rapor.write_text(json.dumps(rapor, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(sonuc_test, indent=1))
    print(f"yazıldı: {cikis}, {a.rapor}  ({rapor['sure_s']} s)")


if __name__ == "__main__":
    main()
