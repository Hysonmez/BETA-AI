#!/usr/bin/env python3
"""Öğrenciyi eğitir: gerçek etiket (CE) + öğretmen damıtması (KL, sıcaklık T). Yalnız PC/GPU.

Girdi: pencere_cikar.py parçaları (<veri>/ogrenci/pencereler). Model seçimi doğrulama bölmesinin
(Xeno-canto, kayıt bazında ayrık; aynı kaydeden eğitimde de olabilir) makro ROC AUC'sine göre; test seti (iNaturalist Türkiye) seçimde
KULLANILMAZ.

Öğretmen hedefi (51 sınıf): q = softmax([Perch logitleri (50 tür), c] / T). c sabit bir "kuş yok" logitidir:
Perch logiti 0 ≈ %50 olasılık; hiçbir türümüz c'yi geçmiyorsa kütle kus_yok'a gider.
Kayıp = a * CE(etiket, yumuşatma) + (1 - a) * T² * KL(q || softmax(z / T)).

Artırım (GPU'da, log-mel üzerinde): mixup (güç alanında), zaman kaydırma, frekans eğimi (mikrofon
tepkisi farkı), SpecAugment maskeleri.

Örnek (SLURM'da da aynı):
  ~/.cache/gagahertz/venv-egitim/bin/python training/ogrenci/egit.py --cikti ~/.cache/gagahertz/veri/ogrenci/deney1
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TAKIM = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TAKIM / "src"), str(TAKIM / "training" / "veri"), str(Path(__file__).resolve().parent)]
import metrikler  # noqa: E402
from model import Ogrenci  # noqa: E402
from onisleme import DINAMIK_ARALIK, OLCEK  # noqa: E402
from ortak import log, veri_dizini  # noqa: E402

KUS_YOK = 50


def veriyi_yukle(dizin):
    parcalar = sorted(glob.glob(str(Path(dizin) / "parca-[0-9][0-9][0-9][0-9][0-9].npz")))
    if not parcalar:
        raise SystemExit(f"Parça yok: {dizin}. Önce pencere_cikar.py çalıştırın.")
    alanlar = ["mel", "ogretmen", "sinif", "bolum", "kayit"]
    d = {a: [] for a in alanlar}
    for p in parcalar:
        z = np.load(p)
        for a in alanlar:
            d[a].append(z[a])
    d = {a: np.concatenate(v) for a, v in d.items()}
    gecerli = np.isfinite(d["ogretmen"].astype(np.float32)).all(axis=1)   # sessiz pencereler atılır
    log(f"{len(parcalar)} parça, {len(gecerli)} pencere, sessiz {int((~gecerli).sum())} atıldı")
    return {a: v[gecerli] for a, v in d.items()}


def ozellik_torch(lm):
    """src/onisleme.ozellik'in toplu torch karşılığı. lm: [N, M, T] log-mel."""
    tepe = lm.amax(dim=(1, 2), keepdim=True)
    lm = torch.maximum(lm, tepe - DINAMIK_ARALIK)
    return (lm - lm.mean(dim=(1, 2), keepdim=True)) * OLCEK


def ogretmen_hedefi(logit, c, t):
    tam = torch.cat([logit, torch.full_like(logit[:, :1], c)], dim=1)
    return F.softmax(tam / t, dim=1)


def artir(lm, hedef, a, uretec):
    """lm [N, M, T] log-mel (normalleştirilmemiş), hedef [N, C] olasılık. Ikisini de artırır."""
    n, m, t = lm.shape
    dev = lm.device
    # mixup (güç alanında, önce kazançlar eşitlenir; karışım oranı λ hedeflere de uygulanır)
    if a.mixup > 0:
        es = torch.randperm(n, device=dev, generator=uretec)
        lam = torch.distributions.Beta(a.mixup, a.mixup).sample((n,)).to(dev)
        lam = torch.maximum(lam, 1 - lam)                                   # baskın olan asıl örnek
        sec = torch.rand(n, device=dev, generator=uretec) < a.mixup_olasilik
        lam = torch.where(sec, lam, torch.ones_like(lam))
        ortalanmis = lm - lm.mean(dim=(1, 2), keepdim=True)
        lm = torch.logaddexp(ortalanmis + torch.log(lam)[:, None, None],
                             ortalanmis[es] + torch.log1p(-lam.clamp(max=1 - 1e-6))[:, None, None])
        lm = torch.where(sec[:, None, None], lm, ortalanmis)
        hedef = lam[:, None] * hedef + (1 - lam[:, None]) * hedef[es]
    # zaman kaydırma (dairesel)
    kay = torch.randint(0, t, (n,), device=dev, generator=uretec)
    idx = (torch.arange(t, device=dev)[None, :] + kay[:, None]) % t
    lm = torch.gather(lm, 2, idx[:, None, :].expand(n, m, t))
    # frekans eğimi: telefon / yönlü mikrofon tepki farkı (log alanında doğrusal eğim)
    egim = (torch.rand(n, 1, 1, device=dev, generator=uretec) * 2 - 1) * a.egim
    lm = lm + egim * torch.linspace(-0.5, 0.5, m, device=dev)[None, :, None]
    x = ozellik_torch(lm)
    # SpecAugment: 2 frekans + 2 zaman maskesi (0 = ortalama)
    for boyut, en_cok in ((1, a.frekans_maske), (2, a.zaman_maske)):
        uzun = x.shape[boyut]
        for _ in range(2):
            gen = torch.randint(0, en_cok + 1, (n,), device=dev, generator=uretec)
            bas = (torch.rand(n, device=dev, generator=uretec) * (uzun - gen)).long()
            ar = torch.arange(uzun, device=dev)[None, :]
            maske = (ar >= bas[:, None]) & (ar < (bas + gen)[:, None])
            x = x.masked_fill(maske[:, :, None] if boyut == 1 else maske[:, None, :], 0.0)
    return x, hedef


@torch.no_grad()
def tahmin_et(model, mel, parti=512):
    model.eval()
    cikti = []
    for i in range(0, len(mel), parti):
        x = ozellik_torch(mel[i:i + parti].float())
        cikti.append(F.softmax(model(x[:, None]), dim=1).float().cpu())
    return torch.cat(cikti).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri", help="parça dizini (varsayılan <veri>/ogrenci/pencereler)")
    p.add_argument("--cikti", required=True, help="checkpoint/log dizini")
    p.add_argument("--donem", type=int, default=40)
    p.add_argument("--parti", type=int, default=128)
    p.add_argument("--oran", type=float, default=3e-3, help="öğrenme oranı (AdamW, kosinüs)")
    p.add_argument("--agirlik-cokme", type=float, default=0.02)
    p.add_argument("--kanallar", default="48,96,192,384")
    p.add_argument("--tekrar", default="1,2,2,1")
    p.add_argument("--alfa", type=float, default=0.5, help="CE payı; 1-alfa damıtma")
    p.add_argument("--sicaklik", type=float, default=2.0)
    p.add_argument("--kus-yok-logit", type=float, default=0.0, help="öğretmen hedefinde kus_yok sabit logiti")
    p.add_argument("--yumusatma", type=float, default=0.05)
    p.add_argument("--mixup", type=float, default=0.4, help="Beta(a,a); 0 kapalı")
    p.add_argument("--mixup-olasilik", type=float, default=0.5)
    p.add_argument("--egim", type=float, default=3.0, help="frekans eğimi genliği (log birimi)")
    p.add_argument("--frekans-maske", type=int, default=8)
    p.add_argument("--zaman-maske", type=int, default=25)
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()

    cikti = Path(a.cikti).expanduser()
    cikti.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.tohum)
    np.random.seed(a.tohum)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Aygıt: {dev}")

    d = veriyi_yukle(a.veri or veri_dizini() / "ogrenci" / "pencereler")
    egitim = d["bolum"] == "egitim"
    dogru = d["bolum"] == "dogrulama"
    mel_e = torch.from_numpy(d["mel"][egitim]).to(dev)                   # float16 GPU'da
    ogr_e = torch.from_numpy(d["ogretmen"][egitim].astype(np.float32)).to(dev)
    y_e = torch.from_numpy(d["sinif"][egitim].astype(np.int64)).to(dev)
    mel_d = torch.from_numpy(d["mel"][dogru]).to(dev)
    y_d = d["sinif"][dogru].astype(np.int64)
    log(f"Eğitim {len(y_e)} pencere, doğrulama {len(y_d)} pencere")

    # Örnekleme ağırlığı: sınıf 1/sqrt(n_sınıf), kayıt 1/n_pencere (uzun kayıt baskın olmasın)
    sinif_n = np.bincount(d["sinif"][egitim], minlength=51)
    _, ters, kayit_n = np.unique(d["kayit"][egitim], return_inverse=True, return_counts=True)
    agirlik = 1.0 / np.sqrt(sinif_n[d["sinif"][egitim]]) / kayit_n[ters]
    agirlik = torch.from_numpy(agirlik / agirlik.sum()).to(dev)

    model = Ogrenci(51, tuple(map(int, a.kanallar.split(","))), tuple(map(int, a.tekrar.split(",")))).to(dev)
    log(f"Parametre: {sum(x.numel() for x in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.oran, weight_decay=a.agirlik_cokme)
    adim_donem = math.ceil(len(y_e) / a.parti)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, a.oran, total_steps=a.donem * adim_donem, pct_start=0.1)
    uretec = torch.Generator(device=dev).manual_seed(a.tohum)
    olcekleyici = torch.amp.GradScaler(enabled=dev.type == "cuda")

    en_iyi, gecmis = -1.0, []
    for donem in range(1, a.donem + 1):
        model.train()
        bas = time.perf_counter()
        sira = torch.multinomial(agirlik, adim_donem * a.parti, replacement=True, generator=uretec)
        toplam = 0.0
        for i in range(adim_donem):
            idx = sira[i * a.parti:(i + 1) * a.parti]
            sert = F.one_hot(y_e[idx], 51).float() * (1 - a.yumusatma) + a.yumusatma / 51
            yumusak = ogretmen_hedefi(ogr_e[idx], a.kus_yok_logit, a.sicaklik)
            hedef = torch.cat([sert, yumusak], dim=1)                        # birlikte mixup'lanır
            x, hedef = artir(mel_e[idx].float(), hedef, a, uretec)
            sert, yumusak = hedef[:, :51], hedef[:, 51:]
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                z = model(x[:, None]).float()
            ce = -(sert * F.log_softmax(z, 1)).sum(1).mean()
            kl = F.kl_div(F.log_softmax(z / a.sicaklik, 1), yumusak, reduction="batchmean") * a.sicaklik ** 2
            kayip = a.alfa * ce + (1 - a.alfa) * kl
            opt.zero_grad(set_to_none=True)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(opt)
            olcekleyici.update()
            zamanlayici.step()
            toplam += kayip.item()
        olasilik = tahmin_et(model, mel_d)
        m = metrikler.hepsi(olasilik, y_d)
        gecmis.append({"donem": donem, "kayip": toplam / adim_donem, **m, "sure_sn": time.perf_counter() - bas})
        log(f"dönem {donem:3d} kayıp {toplam / adim_donem:.4f} | doğrulama AUC {m['makro_roc_auc']:.4f} "
            f"top1 {m['top1_dogruluk']:.4f} F1 {m['makro_f1']:.4f} | {time.perf_counter() - bas:.0f} sn")
        if m["makro_roc_auc"] > en_iyi:
            en_iyi = m["makro_roc_auc"]
            torch.save({"model": model.state_dict(), "ayar": vars(a), "donem": donem, "dogrulama": m},
                       cikti / "en_iyi.pt")
        (cikti / "gecmis.json").write_text(json.dumps(gecmis, indent=1, ensure_ascii=False))
    torch.save({"model": model.state_dict(), "ayar": vars(a), "donem": a.donem}, cikti / "son.pt")
    log(f"En iyi doğrulama makro AUC {en_iyi:.4f} → {cikti / 'en_iyi.pt'}")


if __name__ == "__main__":
    main()
