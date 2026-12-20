"""Engelsiz Rota modelinin eğitimi (aşama 1: insan etiketli veriyle denetimli eğitim).

Kullanım:
  python egit.py --ad deneme1                 # tam eğitim
  python egit.py --ad kisa --deneme           # 1 epoch, 256 train / 128 val kare (hata kontrolü)
  python egit.py --ad deneme1 --devam         # son.pt'den kaldığı yerden devam

Çıktılar: <cikti_klasoru>/<ad>/ içinde ayarlar.json, gunluk.csv, sinif_iou.json, son.pt, en_iyi.pt
Disk boş alanı 'en_az_bos_disk_gb' altına inerse son durum kaydedilip eğitim durdurulur.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ZeminGozuNet  # noqa: E402
from veri import KAYNAKLAR, ZeminVeri  # noqa: E402

SINIFLAR = ["yaya_zemini", "arac_yolu", "dogal_zemin", "su_camur",
            "kaldirim_kenari_basamak", "cukur", "engel", "gokyuzu_diger"]
NORM = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "veriseti": ((0.3748, 0.3876, 0.3877), (0.2195, 0.2276, 0.2365)),
}


# ---------------------------------------------------------------- kayıplar
def hizala(tahmin, hedef, maske):
    """Her görüntü için tahmine en küçük kareler ölçek+kayma uygular (ters derinlik uzayında).
    Döner: hizalanmış tahmin, geçerli piksel sayısı, çözüm geçerli mi."""
    m = maske.float()
    n = m.sum((1, 2, 3))
    sp = (tahmin * m).sum((1, 2, 3))
    spp = (tahmin * tahmin * m).sum((1, 2, 3))
    st = (hedef * m).sum((1, 2, 3))
    spt = (tahmin * hedef * m).sum((1, 2, 3))
    det = spp * n - sp * sp
    gecerli = (n >= 100) & (det.abs() > 1e-6)
    det = torch.where(gecerli, det, torch.ones_like(det))
    s = (n * spt - sp * st) / det
    b = (spp * st - sp * spt) / det
    return s.view(-1, 1, 1, 1) * tahmin + b.view(-1, 1, 1, 1), n, gecerli


def derinlik_kaybi(tahmin, derinlik_m):
    """Ölçek ve kaymadan bağımsız ters derinlik kaybı (MiDaS tarzı, ortalama mutlak hata).
    Hata, görüntünün ortalama ters derinliğine bölünür; böylece yakın ve uzak sahneler eşit ağırlık alır."""
    maske = derinlik_m > 0
    hedef = torch.where(maske, 1.0 / derinlik_m.clamp(min=1e-3), torch.zeros_like(derinlik_m))
    hiz, n, gecerli = hizala(tahmin, hedef, maske)
    if not gecerli.any():
        return tahmin.sum() * 0.0
    m = maske.float()
    hata = ((hiz - hedef).abs() * m).sum((1, 2, 3)) / n.clamp(min=1)
    olcek = (hedef * m).sum((1, 2, 3)) / n.clamp(min=1)
    return (hata / olcek.clamp(min=1e-6))[gecerli].mean()


@torch.no_grad()
def derinlik_olcutleri(tahmin, derinlik_m):
    """Hizalamadan sonra metre uzayında AbsRel ve δ1 (görüntü başına, toplam ve sayı döner)."""
    maske = derinlik_m > 0
    hedef = torch.where(maske, 1.0 / derinlik_m.clamp(min=1e-3), torch.zeros_like(derinlik_m))
    hiz, n, gecerli = hizala(tahmin, hedef, maske)
    d_tahmin = 1.0 / hiz.clamp(min=1 / 80.0, max=1 / 0.199)
    m = maske.float()
    absrel = ((d_tahmin - derinlik_m).abs() / derinlik_m.clamp(min=1e-3) * m).sum((1, 2, 3)) / n.clamp(min=1)
    oran = torch.maximum(d_tahmin / derinlik_m.clamp(min=1e-3), derinlik_m / d_tahmin)
    delta1 = ((oran < 1.25).float() * m).sum((1, 2, 3)) / n.clamp(min=1)
    return absrel[gecerli].sum().item(), delta1[gecerli].sum().item(), int(gecerli.sum().item())


# ---------------------------------------------------------------- yardımcılar
def tohum_ayarla(t):
    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)


def isci_baslat(isci_id):
    t = torch.initial_seed() % 2**32
    np.random.seed(t)
    random.seed(t)


def bos_disk_gb(yol):
    return shutil.disk_usage(yol).free / 1e9


def guvenli_kaydet(nesne, yol):
    gecici = Path(str(yol) + ".gecici")
    torch.save(nesne, gecici)
    os.replace(gecici, yol)


def iou_hesapla(karisiklik):
    kesisim = np.diag(karisiklik).astype(np.float64)
    birlesim = karisiklik.sum(0) + karisiklik.sum(1) - kesisim
    iou = np.where(birlesim > 0, kesisim / np.maximum(birlesim, 1), np.nan)
    return iou


def ogrenme_orani(adim, toplam, isinma):
    if adim < isinma:
        return (adim + 1) / isinma
    ilerleme = (adim - isinma) / max(1, toplam - isinma)
    return 0.001 + 0.999 * 0.5 * (1 + math.cos(math.pi * ilerleme))


# ---------------------------------------------------------------- doğrulama
@torch.no_grad()
def dogrula(ag, yukleyici, a, cihaz):
    ag.eval()
    C = a["sinif_sayisi"]
    karisiklik = np.zeros((len(KAYNAKLAR), C, C), np.int64)
    absrel_t = delta1_t = 0.0
    der_sayi = 0
    seg_kayip_t = 0.0
    adim = 0
    for x, y, d, _, kaynak in yukleyici:
        x = x.to(cihaz, non_blocking=True)
        y = y.to(cihaz, non_blocking=True)
        d = d.to(cihaz, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seg, der = ag(x)
        seg = seg.float()
        seg_kayip_t += F.cross_entropy(seg, y, ignore_index=a["ignore_index"]).item()
        adim += 1
        tahmin = seg.argmax(1)
        gecerli = y != a["ignore_index"]
        for k in range(len(KAYNAKLAR)):
            sec = (kaynak == k).to(cihaz).view(-1, 1, 1) & gecerli
            if sec.any():
                idx = y[sec] * C + tahmin[sec]
                karisiklik[k] += torch.bincount(idx, minlength=C * C).view(C, C).cpu().numpy()
        ar, d1, n = derinlik_olcutleri(der.float(), d)
        absrel_t += ar
        delta1_t += d1
        der_sayi += n

    genel_iou = iou_hesapla(karisiklik.sum(0))
    kaynak_miou = {}
    for k, ad in enumerate(KAYNAKLAR):
        # Yalnızca o kaynakta gerçekten etiketli olan sınıflar ortalamaya girer
        # (ör. DNIT'te yalnız arac_yolu ve cukur). Etiketi olmayan sınıflar 0 sayılıp ortalamayı düşürmesin.
        iou = iou_hesapla(karisiklik[k])
        etiketli = karisiklik[k].sum(1) > 0
        kaynak_miou[ad] = float(np.nanmean(iou[etiketli])) if etiketli.any() else None
    return {
        "seg_kayip": seg_kayip_t / max(1, adim),
        "miou": float(np.nanmean(genel_iou)),
        "sinif_iou": {s: (None if np.isnan(v) else float(v)) for s, v in zip(SINIFLAR, genel_iou)},
        "kaynak_miou": kaynak_miou,
        "absrel": absrel_t / max(1, der_sayi),
        "delta1": delta1_t / max(1, der_sayi),
    }


# ---------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ayarlar", default=str(Path(__file__).resolve().parent / "ayarlar.json"))
    ap.add_argument("--ad", required=True)
    ap.add_argument("--deneme", action="store_true", help="1 epoch, küçük alt küme")
    ap.add_argument("--devam", action="store_true", help="son.pt'den devam et")
    arg = ap.parse_args()

    a = json.load(open(arg.ayarlar))
    if arg.deneme:
        a["epoch"] = 1
        a["isinma_epoch"] = 0
    cikti = Path(a["cikti_klasoru"]) / arg.ad
    if cikti.exists() and not arg.devam and any(cikti.iterdir()):
        sys.exit(f"HATA: {cikti} zaten var. Başka bir --ad ver ya da --devam kullan.")
    cikti.mkdir(parents=True, exist_ok=True)
    if bos_disk_gb(cikti) < a["en_az_bos_disk_gb"]:
        sys.exit(f"HATA: diskte {bos_disk_gb(cikti):.1f} GB boş yer var, en az {a['en_az_bos_disk_gb']} GB gerekli.")
    json.dump(a, open(cikti / "ayarlar.json", "w"), indent=2, ensure_ascii=False)

    assert torch.cuda.is_available(), "GPU bulunamadı"
    cihaz = torch.device("cuda")
    tohum_ayarla(a["tohum"])
    torch.backends.cudnn.benchmark = True

    ort, std = NORM[a["normalizasyon"]]
    ortak = dict(kok=a["veri_koku"], boyut=tuple(a["boyut"]), ortalama=ort, std=std)
    egitim_veri = ZeminVeri(liste="lists/train.txt", egitim=True, kirpma_alan=a["kirpma_alan"],
                            oran_oynama=a["oran_oynama"], tam_goruntu_olasilik=a["tam_goruntu_olasilik"],
                            renk=a["renk_oynama"], sinir=256 if arg.deneme else None, **ortak)
    # İsteğe bağlı: az kareli kaynakları (ör. kampüs) eğitimde daha sık göster. {"kampus": 10} = her kare 10 kez.
    for kaynak_ad, kat in a.get("kaynak_tekrar", {}).items():
        secilen = [o for o in egitim_veri.ornekler if Path(o[0]).name.split("_")[0] == kaynak_ad]
        egitim_veri.ornekler += secilen * (int(kat) - 1)
        print(f"kaynak tekrarı: {kaynak_ad} {len(secilen)} kare x{kat}", flush=True)
    dogrulama_veri = ZeminVeri(liste="lists/val.txt", egitim=False,
                               sinir=128 if arg.deneme else None, **ortak)
    g = torch.Generator()
    g.manual_seed(a["tohum"])
    egitim_yuk = DataLoader(egitim_veri, batch_size=a["batch"], shuffle=True, drop_last=True,
                            num_workers=a["isci"], pin_memory=True, persistent_workers=True,
                            worker_init_fn=isci_baslat, generator=g)
    dogrulama_yuk = DataLoader(dogrulama_veri, batch_size=a["batch"], shuffle=False,
                               num_workers=a["isci"], pin_memory=True, persistent_workers=True)
    print(f"train {len(egitim_veri)} kare, val {len(dogrulama_veri)} kare, "
          f"epoch başına {len(egitim_yuk)} adım", flush=True)

    ag = ZeminGozuNet(a["sinif_sayisi"], a["fpn_kanal"], a["on_egitimli"]).to(cihaz)
    ag = ag.to(memory_format=torch.channels_last)
    print(f"parametre: {sum(p.numel() for p in ag.parameters()) / 1e6:.2f} M", flush=True)

    # Ağırlık çürümesi yalnızca konvolüsyon ağırlıklarına (BN ve bias hariç)
    omurga_id = {id(p) for p in ag.omurga_parametreleri()}
    gruplar = {(o, c): [] for o in (True, False) for c in (True, False)}
    for p in ag.parameters():
        gruplar[(id(p) in omurga_id, p.ndim > 1)].append(p)
    param_gruplari = [
        {"params": ps, "lr": a["lr"] * (a["omurga_lr_carpani"] if o else 1.0),
         "weight_decay": a["agirlik_curumesi"] if c else 0.0}
        for (o, c), ps in gruplar.items() if ps
    ]
    for pg in param_gruplari:
        pg["temel_lr"] = pg["lr"]
    opt = torch.optim.AdamW(param_gruplari)

    sinif_agirlik = torch.tensor(a["sinif_agirliklari"], device=cihaz)
    toplam_adim = a["epoch"] * len(egitim_yuk)
    isinma_adim = a["isinma_epoch"] * len(egitim_yuk)

    baslangic_epoch, en_iyi = 0, -1.0
    if arg.devam:
        kayit = torch.load(cikti / "son.pt", map_location=cihaz, weights_only=False)
        ag.load_state_dict(kayit["model"])
        opt.load_state_dict(kayit["opt"])
        baslangic_epoch, en_iyi = kayit["epoch"] + 1, kayit["en_iyi_miou"]
        print(f"devam: epoch {baslangic_epoch}, en iyi mIoU {en_iyi:.4f}", flush=True)

    gunluk_yol = cikti / "gunluk.csv"
    yeni_gunluk = not gunluk_yol.exists()
    gunluk = open(gunluk_yol, "a", newline="")
    yazici = csv.writer(gunluk)
    if yeni_gunluk:
        yazici.writerow(["epoch", "lr", "egitim_seg", "egitim_der", "val_seg", "val_miou",
                         "val_absrel", "val_delta1"] + [f"iou_{s}" for s in SINIFLAR]
                        + [f"miou_{k}" for k in KAYNAKLAR] + ["sure_sn"])

    for epoch in range(baslangic_epoch, a["epoch"]):
        ag.train()
        t0 = time.time()
        seg_t = der_t = 0.0
        der_n = 0
        for i, (x, y, d, d_var, _) in enumerate(egitim_yuk):
            adim = epoch * len(egitim_yuk) + i
            carpan = ogrenme_orani(adim, toplam_adim, isinma_adim)
            for pg in opt.param_groups:
                pg["lr"] = pg["temel_lr"] * carpan

            x = x.to(cihaz, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(cihaz, non_blocking=True)
            d = d.to(cihaz, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                seg, der = ag(x)
            seg_kayip = F.cross_entropy(seg.float(), y, weight=sinif_agirlik,
                                        ignore_index=a["ignore_index"])
            kayip = seg_kayip
            if d_var.any():
                dk = derinlik_kaybi(der.float()[d_var.to(cihaz)], d[d_var.to(cihaz)])
                kayip = kayip + a["derinlik_kayip_agirligi"] * dk
                der_t += dk.item()
                der_n += 1
            if not torch.isfinite(kayip):
                sys.exit(f"HATA: kayıp sonsuz/NaN oldu (epoch {epoch}, adım {i}). Eğitim durduruldu.")

            opt.zero_grad(set_to_none=True)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(ag.parameters(), 5.0)
            opt.step()
            seg_t += seg_kayip.item()

            if i % 50 == 0:
                print(f"  epoch {epoch} adım {i}/{len(egitim_yuk)} seg {seg_kayip.item():.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)

        s = dogrula(ag, dogrulama_yuk, a, cihaz)
        sure = time.time() - t0
        n_adim = len(egitim_yuk)
        print(f"epoch {epoch}: egitim seg {seg_t / n_adim:.4f} der {der_t / max(1, der_n):.4f} | "
              f"val mIoU {s['miou']:.4f} AbsRel {s['absrel']:.3f} δ1 {s['delta1']:.3f} | {sure:.0f} sn",
              flush=True)
        print("  sınıf IoU: " + ", ".join(f"{k} {v:.3f}" if v is not None else f"{k} -"
                                           for k, v in s["sinif_iou"].items()), flush=True)
        yazici.writerow([epoch, f"{opt.param_groups[0]['lr']:.3e}", f"{seg_t / n_adim:.4f}",
                         f"{der_t / max(1, der_n):.4f}", f"{s['seg_kayip']:.4f}", f"{s['miou']:.4f}",
                         f"{s['absrel']:.4f}", f"{s['delta1']:.4f}"]
                        + [("" if v is None else f"{v:.4f}") for v in s["sinif_iou"].values()]
                        + [("" if v is None else f"{v:.4f}") for v in s["kaynak_miou"].values()]
                        + [f"{sure:.0f}"])
        gunluk.flush()

        bos = bos_disk_gb(cikti)
        kayit = {"model": ag.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                 "en_iyi_miou": max(en_iyi, s["miou"]), "ayarlar": a, "olcutler": s}
        if bos < a["en_az_bos_disk_gb"]:
            print(f"UYARI: diskte {bos:.1f} GB kaldı. Son durum kaydedilip eğitim durduruluyor.", flush=True)
            guvenli_kaydet(kayit, cikti / "son.pt")
            break
        guvenli_kaydet(kayit, cikti / "son.pt")
        if s["miou"] > en_iyi:
            en_iyi = s["miou"]
            shutil.copyfile(cikti / "son.pt", cikti / "en_iyi.pt")
            json.dump({"epoch": epoch, **s}, open(cikti / "sinif_iou.json", "w"), indent=2, ensure_ascii=False)
            print(f"  yeni en iyi mIoU {en_iyi:.4f}, en_iyi.pt kaydedildi", flush=True)

    gunluk.close()
    print(f"BİTTİ. En iyi val mIoU {en_iyi:.4f}. Çıktılar: {cikti}", flush=True)


if __name__ == "__main__":
    main()
