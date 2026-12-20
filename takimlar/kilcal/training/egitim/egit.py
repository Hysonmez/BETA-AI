"""EfficientAD-S öğrenci + otokodlayıcı eğitimi, quantile normalizasyonu ve VisA test ölçümü.

Algoritma EfficientAD makalesi (Alg. 1) ve nelson1425/EfficientAD (Apache-2.0) train.py ile aynı:
  L_st  = zor özellik kaybı (uzaklığın 0.999 yüzdeliği üstü) + ceza (dağılım dışı görüntüde öğrenci çıkışı^2)
  L_ae  = ||Ö(I') - AE(I')||^2           I' = renk artırımlı görüntü
  L_stae= ||AE(I') - S_ae(I')||^2
  (c) --sentetik L: yapay kusurlu bölgede öğrenci-öğretmen uzaklığına menteşe cezası (öğrenci orada BENZEMESİN)
Ablasyon: --ae 0 -> yalnız öğrenci-öğretmen (a); --ae 1 (b); --sentetik >0 (c).

    python egit.py --veri /veri/visa --kategori pcb1 --ogretmen ciktilar/ogretmen/ogretmen_pdn_s.pth \
        --cikti ciktilar/pcb1 --adim 70000
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from modeller import GIRIS, KANAL, Otokodlayici, parametre_say, pdn_kucuk
from sentetik import SentetikKusur
from veri import (PCB, TUM_KATEGORILER, CezaGoruntu, NormalGoruntu, TestGoruntu, egitim_dogrulama_ayir,
                  satirlar, sonsuz)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "degerlendir"))
import metrikler  # noqa: E402


@torch.no_grad()
def ogretmen_istatistik(ogretmen, yukleyici, cihaz):
    toplam, kare, n = 0.0, 0.0, 0
    for b in yukleyici:
        t = ogretmen(b["x"].to(cihaz))
        toplam = toplam + t.sum((0, 2, 3)); kare = kare + (t ** 2).sum((0, 2, 3)); n += t.numel() // t.shape[1]
    ort = toplam / n
    return ort, (kare / n - ort ** 2).clamp_min(1e-8).sqrt()


@torch.no_grad()
def haritalar(x, ogretmen, ogrenci, ae, ort, std, nicel=None):
    t = (ogretmen(x) - ort.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    s = ogrenci(x)
    a = ae(x) if ae is not None else None
    h_st = ((t - s[:, :KANAL]) ** 2).mean(1, keepdim=True)
    h_ae = ((a - s[:, KANAL:]) ** 2).mean(1, keepdim=True) if a is not None else torch.zeros_like(h_st)
    if nicel is not None:
        h_st = 0.1 * (h_st - nicel["q_st_bas"]) / (nicel["q_st_son"] - nicel["q_st_bas"])
        if a is not None:
            h_ae = 0.1 * (h_ae - nicel["q_ae_bas"]) / (nicel["q_ae_son"] - nicel["q_ae_bas"])
    return h_st, h_ae


def buyut(h):
    """64x64 (dolgusuz 56x56) haritayı 256x256'ya getirir. 56'da özgün koddaki gibi 4 piksel dolgu."""
    if h.shape[-1] == 56:
        h = F.pad(h, (4, 4, 4, 4))
    return F.interpolate(h, size=(GIRIS, GIRIS), mode="bilinear", align_corners=False)


@torch.no_grad()
def nicel_hesapla(yuk, ogretmen, ogrenci, ae, ort, std, cihaz):
    st, aa = [], []
    for b in yuk:
        h_st, h_ae = haritalar(b["x"].to(cihaz), ogretmen, ogrenci, ae, ort, std)
        st.append(h_st.flatten().cpu()); aa.append(h_ae.flatten().cpu())
    st, aa = torch.cat(st).numpy(), torch.cat(aa).numpy()
    q = lambda v, p: float(np.quantile(v, p))  # noqa: E731
    return {"q_st_bas": q(st, 0.9), "q_st_son": q(st, 0.995), "q_ae_bas": q(aa, 0.9), "q_ae_son": q(aa, 0.995)}


@torch.no_grad()
def test_et(yuk, ogretmen, ogrenci, ae, ort, std, nicel, cihaz):
    skor, etiket, hrt, msk = [], [], [], []
    for x, m, y in yuk:
        h_st, h_ae = haritalar(x.to(cihaz), ogretmen, ogrenci, ae, ort, std, nicel)
        h = buyut(0.5 * h_st + 0.5 * h_ae if ae is not None else h_st)
        for i in range(h.shape[0]):
            hrt.append(h[i, 0].cpu().numpy().astype(np.float32)); msk.append(m[i].numpy())
            skor.append(float(h[i].max())); etiket.append(int(y[i]))
    return metrikler.hepsi(skor, etiket, hrt, msk)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a.add_argument("--kategori", default="pcb1", help="virgüllü: pcb1,pcb2 (birlikte eğitilir)")
    a.add_argument("--ogretmen", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--adim", type=int, default=70000)
    a.add_argument("--batch", type=int, default=1, help="özgün yöntem batch=1")
    a.add_argument("--ae", type=int, default=1)
    a.add_argument("--ceza", type=int, default=1, help="dağılım dışı ceza kaybı")
    a.add_argument("--sentetik", type=float, default=0.0, help="(c) sentetik kusur kaybı ağırlığı")
    a.add_argument("--dolgu", type=int, default=1)
    a.add_argument("--isci", type=int, default=4)
    a.add_argument("--en-cok-egitim", type=int, default=0, help="duman testi alt kümesi")
    a.add_argument("--en-cok-test", type=int, default=0)
    a.add_argument("--tohum", type=int, default=0)
    a.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    o = a.parse_args()
    torch.manual_seed(o.tohum); random.seed(o.tohum); np.random.seed(o.tohum)
    o.cikti.mkdir(parents=True, exist_ok=True)
    kat = o.kategori.split(",")
    cihaz = o.cihaz

    normal = satirlar(o.veri, kat, bolum="train", etiket="normal")
    egitim, dogrulama = egitim_dogrulama_ayir(normal, 0.1, o.tohum)
    test = satirlar(o.veri, kat, bolum="test")
    if o.en_cok_egitim:
        egitim, dogrulama = egitim[: o.en_cok_egitim], dogrulama[: max(2, o.en_cok_egitim // 5)]
    if o.en_cok_test:
        rnd = random.Random(o.tohum)
        nrm = [r for r in test if r["label"] == "normal"]; anm = [r for r in test if r["label"] == "anomaly"]
        test = rnd.sample(nrm, o.en_cok_test // 2) + rnd.sample(anm, o.en_cok_test - o.en_cok_test // 2)
    ceza_s = satirlar(o.veri, [k for k in TUM_KATEGORILER if k not in PCB], bolum="train", etiket="normal")
    ceza_s = [r for r in ceza_s if (o.veri / r["image"]).exists()]
    print(f"eğitim {len(egitim)}, doğrulama {len(dogrulama)}, test {len(test)}, ceza {len(ceza_s)}")

    sentetik = SentetikKusur() if o.sentetik > 0 else None
    yk = dict(num_workers=o.isci, pin_memory=cihaz == "cuda")
    egitim_yuk = DataLoader(NormalGoruntu(o.veri, egitim, sentetik), batch_size=o.batch, shuffle=True,
                            drop_last=True, **yk)
    dogr_yuk = DataLoader(NormalGoruntu(o.veri, dogrulama), batch_size=8, **yk)
    test_yuk = DataLoader(TestGoruntu(o.veri, test), batch_size=8, **yk)
    ceza_akis = sonsuz(DataLoader(CezaGoruntu(o.veri, ceza_s), batch_size=o.batch, shuffle=True, drop_last=True,
                                  **yk)) if (o.ceza and ceza_s) else None

    dolgu = bool(o.dolgu)
    ogretmen = pdn_kucuk(KANAL, dolgu).to(cihaz)
    ogretmen.load_state_dict(torch.load(o.ogretmen, map_location=cihaz))
    ogretmen.eval().requires_grad_(False)
    ogrenci = pdn_kucuk(2 * KANAL, dolgu).to(cihaz).train()
    ae = Otokodlayici(KANAL, dolgu).to(cihaz).train() if o.ae else None
    print(f"parametre: öğretmen {parametre_say(ogretmen)/1e6:.2f} M, öğrenci {parametre_say(ogrenci)/1e6:.2f} M, "
          f"AE {parametre_say(ae)/1e6 if ae else 0:.2f} M")

    ort, std = ogretmen_istatistik(ogretmen, DataLoader(NormalGoruntu(o.veri, egitim), batch_size=8, **yk), cihaz)
    parametreler = list(ogrenci.parameters()) + (list(ae.parameters()) if ae else [])
    opt = torch.optim.Adam(parametreler, lr=1e-4, weight_decay=1e-5)
    plan = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(0.95 * o.adim)), gamma=0.1)

    akis, t0, gunluk = sonsuz(egitim_yuk), time.time(), []
    for adim in range(1, o.adim + 1):
        b = next(akis)
        x = b["x"].to(cihaz)
        with torch.no_grad():
            t = (ogretmen(x) - ort.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
        s = ogrenci(x)[:, :KANAL]
        uzak = (t - s) ** 2
        zor = torch.quantile(uzak.flatten(), 0.999) if uzak.numel() < 2 ** 24 else uzak.flatten().kthvalue(
            int(0.999 * uzak.numel())).values
        kayip = uzak[uzak >= zor].mean()
        parca = {"st_zor": kayip.item()}
        if ceza_akis is not None:
            c = ogrenci(next(ceza_akis).to(cihaz))[:, :KANAL]
            ceza = (c ** 2).mean(); kayip = kayip + ceza; parca["ceza"] = ceza.item()
        if ae is not None:
            xa = b["x_ae"].to(cihaz)
            a_c = ae(xa)
            with torch.no_grad():
                ta = (ogretmen(xa) - ort.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
            sa = ogrenci(xa)[:, KANAL:]
            l_ae = ((ta - a_c) ** 2).mean(); l_stae = ((a_c - sa) ** 2).mean()
            kayip = kayip + l_ae + l_stae; parca.update(ae=l_ae.item(), stae=l_stae.item())
        if sentetik is not None:
            xs, ms = b["x_syn"].to(cihaz), b["m_syn"].to(cihaz)
            with torch.no_grad():
                ts = (ogretmen(xs) - ort.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
            us = ((ts - ogrenci(xs)[:, :KANAL]) ** 2).mean(1, keepdim=True)
            m = F.adaptive_max_pool2d(ms, us.shape[-2:])
            if m.sum() > 0:  # kusurlu hücrede uzaklık en az 1 olsun (normalize öğretmen uzayında)
                l_syn = (F.relu(1.0 - us) * m).sum() / m.sum()
                kayip = kayip + o.sentetik * l_syn; parca["syn"] = l_syn.item()
        opt.zero_grad(); kayip.backward(); opt.step(); plan.step()
        if adim % max(1, o.adim // 50) == 0 or adim == o.adim:
            gunluk.append({"adim": adim, "kayip": round(kayip.item(), 5), **{k: round(v, 5) for k, v in parca.items()},
                           "sn": round(time.time() - t0, 1)})
            print(gunluk[-1], flush=True)

    ogrenci.eval()
    if ae is not None:
        ae.eval()
    nicel = nicel_hesapla(dogr_yuk, ogretmen, ogrenci, ae, ort, std, cihaz)
    t1 = time.time()
    sonuc = test_et(test_yuk, ogretmen, ogrenci, ae, ort, std, nicel, cihaz)
    sonuc["test_sn"] = round(time.time() - t1, 1)
    print("TEST", sonuc)
    torch.save({"ogretmen": ogretmen.state_dict(), "ogrenci": ogrenci.state_dict(),
                "ae": ae.state_dict() if ae else None, "ogr_ort": ort.cpu(), "ogr_std": std.cpu(),
                "nicel": nicel, "dolgu": dolgu, "kategori": kat}, o.cikti / "efficientad_s.pth")
    (o.cikti / "sonuc.json").write_text(json.dumps({
        "ayarlar": {k: str(v) for k, v in vars(o).items()}, "sayilar": {
            "egitim": len(egitim), "dogrulama": len(dogrulama), "test": len(test)},
        "nicel": nicel, "test": sonuc, "egitim_sn": round(t1 - t0, 1), "gunluk": gunluk}, indent=1))


if __name__ == "__main__":
    main()
