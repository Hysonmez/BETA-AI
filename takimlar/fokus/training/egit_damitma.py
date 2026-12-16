#!/usr/bin/env python3
"""Aşırı Uyumsuz (Zero-Shot) Çok-Bölgeli DINOv2 Damıtma + Zor Negatifli Simetrik InfoNCE Eğitimi (v2.0).

Overfitting'i (tek harita ezberlemesini) kökünden önleyen 5 mekanizma:
1) Coğrafi Olarak %100 Ayrık Bölünme:
   - Eğitim: 14 farklı ABD şehrinden (USGS Public Domain) 2048x2048 ortofoto
   - Doğrulama: 2 hiç görülmemiş şehir (Sacramento, Nashville) — yalnızca Zero-Shot en iyi model seçimi
   - Test: San Francisco Golden Gate Park (test-seti/) — eğitimde ve doğrulamada ASLA yer almaz!
2) Aynı-Harita Zor Negatif Örnekleme (Same-Map Hard Negative Batching):
   Her batch = 4 şehir × 16 konum = 64 örnek. Böylece model farklı şehir renklerinden kopya çekemez,
   aynı şehir içindeki 15 benzer kavşak/bina arasında ayrım yapmayı öğrenir.
3) Düzenlileştirme (Regularization):
   Eğitim-içi Dropout(0.2) (ONNX aktarımında sıfır maliyetle kalkar) + AdamW weight_decay=1e-2 +
   diferansiyel öğrenme oranı (erken kenar katmanları 0.2x LR) + gradient clipping + yumuşak sıcaklık (0.09).
4) Mat Baskı + USB Kamera Domain-Shift Artırmaları:
   0-360° geniş tampon dönüş, 0.75-1.28 ölçek, perspektif, beyaz dengesi, doygunluk/gamma,
   düzensiz gölge eğimi, hareket bulanıklığı, sensör gürültüsü ve yerel tıkanma (Random Erasing).
5) Zero-Shot Erken Durdurma (Early Stopping):
   Yalnızca hiç görülmemiş doğrulama şehirlerindeki Recall@1 iyileştiğinde ağırlık kaydedilir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BU_DIZIN = Path(__file__).resolve().parent
KOK = BU_DIZIN.parent
for p in (str(BU_DIZIN), str(KOK)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mimari import OgrenciKonumlandirmaAgi
from onnx_aktar import aktar as onnx_aktar
from veri_uret import (
    DOGRULAMA_BOLGELERI,
    EGITIM_BOLGELERI,
    coklu_bolge_indir,
    kamera_gorunumu_uret,
    mat_baski_kamera_bozulmasi,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def bgr_to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    chw = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(chw))


class CokluBolgeZorNegatifVeriSeti(Dataset):
    """Her batch'te (bolge_per_batch × konum_per_bolge) örnek üretir; aynı şehirde zor negatif sağlar."""

    def __init__(
        self,
        haritalar: list[np.ndarray],
        batch_sayisi: int = 50,
        bolge_per_batch: int = 4,
        konum_per_bolge: int = 16,
        karo_boyutu: int = 224,
        tohum: int = 42,
    ) -> None:
        self.haritalar = haritalar
        self.batch_sayisi = batch_sayisi
        self.bolge_per_batch = min(bolge_per_batch, len(haritalar))
        self.konum_per_bolge = konum_per_bolge
        self.karo_boyutu = karo_boyutu
        self.kenar = int(math.ceil(karo_boyutu * 1.22))
        self.tohum = tohum

    def __len__(self) -> int:
        return self.batch_sayisi

    def __getitem__(self, batch_idx: int):
        rng = np.random.default_rng((self.tohum * 100003 + batch_idx * 7919 + int(time.time_ns() % 100000)) & 0xFFFFFFFF)
        secilen_haritalar = rng.choice(len(self.haritalar), size=self.bolge_per_batch, replace=False)

        temizler, gor_a_lar, gor_b_lar, koordlar, harita_idler = [], [], [], [], []
        r = self.karo_boyutu // 2

        for h_id in secilen_haritalar:
            harita = self.haritalar[int(h_id)]
            hh, ww = harita.shape[:2]
            for _ in range(self.konum_per_bolge):
                x = float(rng.uniform(self.kenar, ww - self.kenar))
                y = float(rng.uniform(self.kenar, hh - self.kenar))
                ix, iy = int(round(x)), int(round(y))
                temiz = harita[iy - r : iy - r + self.karo_boyutu, ix - r : ix - r + self.karo_boyutu]

                gor_a = kamera_gorunumu_uret(
                    harita,
                    x,
                    y,
                    aci_derece=float(rng.uniform(0.0, 360.0)),
                    olcek=float(rng.uniform(0.76, 1.26)),
                    rng=rng,
                    hedef_boyut=self.karo_boyutu,
                    perspektif_gucu=0.08,
                )
                gor_b = kamera_gorunumu_uret(
                    harita,
                    x,
                    y,
                    aci_derece=float(rng.uniform(0.0, 360.0)),
                    olcek=float(rng.uniform(0.76, 1.26)),
                    rng=rng,
                    hedef_boyut=self.karo_boyutu,
                    perspektif_gucu=0.08,
                )
                gor_a = mat_baski_kamera_bozulmasi(gor_a, rng)
                gor_b = mat_baski_kamera_bozulmasi(gor_b, rng)

                temizler.append(bgr_to_tensor(temiz))
                gor_a_lar.append(bgr_to_tensor(gor_a))
                gor_b_lar.append(bgr_to_tensor(gor_b))
                koordlar.append([x, y])
                harita_idler.append(int(h_id))

        return (
            torch.stack(temizler, dim=0),
            torch.stack(gor_a_lar, dim=0),
            torch.stack(gor_b_lar, dim=0),
            torch.tensor(koordlar, dtype=torch.float32),
            torch.tensor(harita_idler, dtype=torch.long),
        )


def coklu_harita_simetrik_infonce(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    koordinatlar: torch.Tensor,
    harita_idler: torch.Tensor,
    sicaklik: float = 0.09,
    guvenli_mesafe_px: float = 140.0,
) -> torch.Tensor:
    """Yalnızca AYNI haritada 140 px'den yakın düşen örnekleri sahte negatif olarak maskeler."""
    z_a = F.normalize(z_a, dim=-1)
    z_b = F.normalize(z_b, dim=-1)
    B = z_a.shape[0]

    logit = (z_a @ z_b.T) / sicaklik
    ayni_harita = harita_idler[:, None] == harita_idler[None, :]
    mesafe = torch.cdist(koordinatlar, koordinatlar, p=2.0)
    goz_maske = ~torch.eye(B, dtype=torch.bool, device=z_a.device)
    sahte_negatif = ayni_harita & (mesafe < guvenli_mesafe_px) & goz_maske

    hedef = torch.arange(B, device=z_a.device)
    return 0.5 * (
        F.cross_entropy(logit.masked_fill(sahte_negatif, -1e4), hedef)
        + F.cross_entropy(logit.T.masked_fill(sahte_negatif, -1e4), hedef)
    )


def kosinus_damitma_kaybi(ogrenci_proj: torch.Tensor, ogretmen_vektor: torch.Tensor) -> torch.Tensor:
    s = F.normalize(ogrenci_proj, dim=-1)
    t = F.normalize(ogretmen_vektor, dim=-1)
    return (1.0 - (s * t).sum(dim=-1)).mean()


def ogretmen_yukle(ogretmen_adi: str, cihaz: torch.device) -> tuple[nn.Module, int]:
    ogretmen = torch.hub.load("facebookresearch/dinov2", ogretmen_adi).eval().to(cihaz)
    for p in ogretmen.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        dim = int(ogretmen(torch.zeros(1, 3, 224, 224, device=cihaz)).shape[-1])
    return ogretmen, dim


def zero_shot_dogrulama_hazirla(haritalar: list[tuple[str, np.ndarray]], sorgu_per_harita: int = 80, tohum: int = 999):
    """Hiç görülmemiş doğrulama haritaları için (galeri, zorlu kamera sorgusu) çiftleri hazırlar."""
    paket = []
    karo, adim = 224, 112
    kenar = int(math.ceil(karo * 1.15))

    for idx, (ad, harita) in enumerate(haritalar):
        h, w = harita.shape[:2]
        ys = list(range(0, h - karo + 1, adim))
        xs = list(range(0, w - karo + 1, adim))
        if ys[-1] != h - karo:
            ys.append(h - karo)
        if xs[-1] != w - karo:
            xs.append(w - karo)
        gal_t, gal_xy = [], []
        for y0 in ys:
            for x0 in xs:
                gal_t.append(bgr_to_tensor(harita[y0 : y0 + karo, x0 : x0 + karo]))
                gal_xy.append((x0 + karo * 0.5, y0 + karo * 0.5))

        rng = np.random.default_rng(tohum + idx * 101)
        sor_t, sor_xy = [], []
        for _ in range(sorgu_per_harita):
            x, y = float(rng.uniform(kenar, w - kenar)), float(rng.uniform(kenar, h - kenar))
            yama = kamera_gorunumu_uret(
                harita, x, y, float(rng.uniform(0, 360)), float(rng.uniform(0.82, 1.20)), rng, karo, perspektif_gucu=0.07
            )
            yama = mat_baski_kamera_bozulmasi(yama, rng)
            sor_t.append(bgr_to_tensor(yama))
            sor_xy.append((x, y))

        paket.append(
            (ad, torch.stack(gal_t), np.array(gal_xy, dtype=np.float32), torch.stack(sor_t), np.array(sor_xy, dtype=np.float32))
        )
    return paket


@torch.no_grad()
def zero_shot_dogrulama_olcu(ogrenci: nn.Module, val_paket, cihaz: torch.device, yaricap_px: float = 112.0):
    ogrenci.eval()
    r1ler, r5ler, medyanlar = [], [], []
    for _, gal_t, gal_xy, sor_t, sor_xy in val_paket:
        gv = np.concatenate([F.normalize(ogrenci(gal_t[i : i + 64].to(cihaz)), dim=-1).cpu().numpy() for i in range(0, len(gal_t), 64)])
        sv = np.concatenate([F.normalize(ogrenci(sor_t[i : i + 64].to(cihaz)), dim=-1).cpu().numpy() for i in range(0, len(sor_t), 64)])
        sim = sv @ gv.T
        top5 = np.argsort(sim, axis=1)[:, -5:][:, ::-1]
        h1 = np.linalg.norm(gal_xy[top5[:, 0]] - sor_xy, axis=1)
        h5 = np.min(np.linalg.norm(gal_xy[top5] - sor_xy[:, None, :], axis=2), axis=1)
        r1ler.append(float(np.mean(h1 <= yaricap_px)))
        r5ler.append(float(np.mean(h5 <= yaricap_px)))
        medyanlar.append(float(np.median(h1)))
    return float(np.mean(r1ler)), float(np.mean(r5ler)), float(np.mean(medyanlar))


def diferansiyel_parametre_gruplari(ogrenci: OgrenciKonumlandirmaAgi, damitma_basligi: nn.Module | None, lr: float):
    """Erken kenar/doku filtrelerini korumak için düşük LR (0.2x), üst katmanlara tam LR (1.0x)."""
    erken, ust = [], []
    for ad, p in ogrenci.named_parameters():
        if not p.requires_grad:
            continue
        if any(ad.startswith(k) for k in ("omurga.conv1", "omurga.bn1", "omurga.layer1")):
            erken.append(p)
        else:
            ust.append(p)
    if damitma_basligi is not None:
        ust += [p for p in damitma_basligi.parameters() if p.requires_grad]
    return [
        {"params": erken, "lr": lr * 0.2},
        {"params": ust, "lr": lr},
    ]


def egit(ayarlar: argparse.Namespace) -> None:
    cihaz = torch.device("cuda" if torch.cuda.is_available() and not ayarlar.cpu else "cpu")
    print(f"Eğitim cihazı: {cihaz}")

    egitim_yollari = coklu_bolge_indir(ayarlar.veri_dizini / "egitim", EGITIM_BOLGELERI, boyut=2048)
    val_yollari = coklu_bolge_indir(ayarlar.veri_dizini / "dogrulama", DOGRULAMA_BOLGELERI, boyut=2048)
    if len(egitim_yollari) < 4 or not val_yollari:
        raise RuntimeError(f"Yeterli USGS bölgesi indirilemedi (egitim={len(egitim_yollari)}, val={len(val_yollari)}).")

    egitim_haritalari = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in egitim_yollari]
    val_haritalari = [(p.stem, cv2.imread(str(p), cv2.IMREAD_COLOR)) for p in val_yollari]
    print(f"Yüklendi: {len(egitim_haritalari)} eğitim bölgesi, {len(val_haritalari)} Zero-Shot doğrulama bölgesi.")

    ogrenci = OgrenciKonumlandirmaAgi(
        omurga=ayarlar.omurga,
        vektor_boyutu=ayarlar.vektor_boyutu,
        on_egitimli=True,
        dropout_orani=ayarlar.dropout,
    ).to(cihaz)

    ogretmen, damitma_basligi = None, None
    if not ayarlar.ogretmensiz:
        ogretmen, ogretmen_dim = ogretmen_yukle(ayarlar.ogretmen, cihaz)
        damitma_basligi = nn.Linear(ayarlar.vektor_boyutu, ogretmen_dim, bias=False).to(cihaz)

    val_paket = zero_shot_dogrulama_hazirla(val_haritalari, sorgu_per_harita=80, tohum=999)
    r1_0, r5_0, med_0 = zero_shot_dogrulama_olcu(ogrenci, val_paket, cihaz)
    print(f"[Başlangıç] Zero-Shot Val R@1={r1_0:.4f} | R@5={r5_0:.4f} | Med={med_0:.1f}px", flush=True)

    veri_seti = CokluBolgeZorNegatifVeriSeti(
        haritalar=egitim_haritalari,
        batch_sayisi=ayarlar.batch_per_epoch,
        bolge_per_batch=4,
        konum_per_bolge=16,
        tohum=ayarlar.tohum,
    )
    yukleyici = DataLoader(veri_seti, batch_size=None, num_workers=ayarlar.num_workers, pin_memory=(cihaz.type == "cuda"))

    param_gruplari = diferansiyel_parametre_gruplari(ogrenci, damitma_basligi, ayarlar.lr)
    optim = torch.optim.AdamW(param_gruplari, weight_decay=ayarlar.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=ayarlar.epoch, eta_min=ayarlar.lr * 0.03)
    amp_aktif = cihaz.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_aktif)

    en_iyi_r1, en_iyi_med, iyilesmesiz = -1.0, float("inf"), 0
    gecmis: list[dict] = []

    for ep in range(1, ayarlar.epoch + 1):
        ogrenci.train()
        if damitma_basligi is not None:
            damitma_basligi.train()
        t0 = time.perf_counter()
        tk, tnce, tdam, adim = 0.0, 0.0, 0.0, 0

        for temiz, gor_a, gor_b, koord, h_id in yukleyici:
            temiz = temiz.to(cihaz, non_blocking=True)
            gor_a = gor_a.to(cihaz, non_blocking=True)
            gor_b = gor_b.to(cihaz, non_blocking=True)
            koord = koord.to(cihaz, non_blocking=True)
            h_id = h_id.to(cihaz, non_blocking=True)
            optim.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=cihaz.type, enabled=amp_aktif):
                z_clean = ogrenci(temiz)
                z_a = ogrenci(gor_a)
                z_b = ogrenci(gor_b)
                nce = (
                    0.4 * coklu_harita_simetrik_infonce(z_a, z_b, koord, h_id, sicaklik=ayarlar.sicaklik)
                    + 0.3 * coklu_harita_simetrik_infonce(z_a, z_clean, koord, h_id, sicaklik=ayarlar.sicaklik)
                    + 0.3 * coklu_harita_simetrik_infonce(z_b, z_clean, koord, h_id, sicaklik=ayarlar.sicaklik)
                )
                if ogretmen is not None and damitma_basligi is not None:
                    with torch.no_grad():
                        t_temiz = ogretmen(temiz)
                    dam = (
                        kosinus_damitma_kaybi(damitma_basligi(z_clean), t_temiz)
                        + kosinus_damitma_kaybi(damitma_basligi(z_a), t_temiz)
                        + kosinus_damitma_kaybi(damitma_basligi(z_b), t_temiz)
                    ) / 3.0
                    kayip = ayarlar.lambda_nce * nce + ayarlar.lambda_damitma * dam
                else:
                    dam = torch.tensor(0.0, device=cihaz)
                    kayip = nce

            scaler.scale(kayip).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(ogrenci.parameters(), max_norm=1.0)
            scaler.step(optim)
            scaler.update()
            tk += float(kayip.item())
            tnce += float(nce.item())
            tdam += float(dam.item())
            adim += 1

        sched.step()
        sure = time.perf_counter() - t0
        val_r1, val_r5, val_med = None, None, None
        if ep % 2 == 0 or ep == 1 or ep == ayarlar.epoch:
            val_r1, val_r5, val_med = zero_shot_dogrulama_olcu(ogrenci, val_paket, cihaz)
            if (val_r1 > en_iyi_r1 + 1e-4) or (abs(val_r1 - en_iyi_r1) <= 1e-4 and val_med < en_iyi_med):
                en_iyi_r1, en_iyi_med, iyilesmesiz = val_r1, val_med, 0
                ayarlar.cikti_pt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "omurga": ayarlar.omurga,
                        "vektor_boyutu": ayarlar.vektor_boyutu,
                        "epoch": ep,
                        "val_zeroshot_recall_at_1": val_r1,
                        "val_zeroshot_medyan_px": val_med,
                        "model_state_dict": ogrenci.state_dict(),
                    },
                    ayarlar.cikti_pt,
                )
            else:
                iyilesmesiz += 1

        gecmis.append(
            {
                "epoch": ep,
                "kayip": round(tk / adim, 4),
                "infonce": round(tnce / adim, 4),
                "damitma": round(tdam / adim, 4),
                "val_zeroshot_recall_at_1": round(val_r1, 4) if val_r1 is not None else None,
                "val_zeroshot_medyan_px": round(val_med, 2) if val_med is not None else None,
                "sure_sn": round(sure, 1),
            }
        )
        vtxt = f" | Zero-Shot Val R@1={val_r1:.4f} R@5={val_r5:.4f} Med={val_med:.1f}px" if val_r1 is not None else ""
        print(f"[Epoch {ep:02d}/{ayarlar.epoch}] kayip={tk/adim:.4f} | NCE={tnce/adim:.4f} | Dam={tdam/adim:.4f}{vtxt} | {sure:.1f}s", flush=True)

        if iyilesmesiz >= ayarlar.sabir:
            print(f"Erken durdurma tetiklendi ({ayarlar.sabir} doğrulama turu iyileşme yok).")
            break

    if ayarlar.gecmis_json:
        ayarlar.gecmis_json.parent.mkdir(parents=True, exist_ok=True)
        ayarlar.gecmis_json.write_text(json.dumps(gecmis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if ayarlar.cikti_onnx:
        rapor = onnx_aktar(
            cikti_yolu=ayarlar.cikti_onnx,
            omurga=ayarlar.omurga,
            vektor_boyutu=ayarlar.vektor_boyutu,
            kontrol_noktasi=str(ayarlar.cikti_pt),
            on_egitimli=False,
        )
        print("ONNX aktarım raporu:", json.dumps(rapor, ensure_ascii=False, indent=2))


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Çok-bölgeli Zero-Shot DINOv2 damıtma + InfoNCE eğitimi.")
    ayristirici.add_argument("--veri-dizini", type=Path, default=Path("training/coklu_harita_onbellek"))
    ayristirici.add_argument("--omurga", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    ayristirici.add_argument("--vektor-boyutu", type=int, default=256)
    ayristirici.add_argument("--ogretmen", default="dinov2_vits14", choices=["dinov2_vits14", "dinov2_vitb14"])
    ayristirici.add_argument("--ogretmensiz", action="store_true")
    ayristirici.add_argument("--epoch", type=int, default=45)
    ayristirici.add_argument("--batch-per-epoch", type=int, default=55)
    ayristirici.add_argument("--lr", type=float, default=2.5e-4)
    ayristirici.add_argument("--weight-decay", type=float, default=1e-2)
    ayristirici.add_argument("--dropout", type=float, default=0.2)
    ayristirici.add_argument("--sicaklik", type=float, default=0.09)
    ayristirici.add_argument("--lambda-nce", type=float, default=1.0)
    ayristirici.add_argument("--lambda-damitma", type=float, default=1.8)
    ayristirici.add_argument("--sabir", type=int, default=8)
    ayristirici.add_argument("--num-workers", type=int, default=2)
    ayristirici.add_argument("--tohum", type=int, default=42)
    ayristirici.add_argument("--cpu", action="store_true")
    ayristirici.add_argument("--cikti-pt", type=Path, default=Path("model/damitilmis_zeroshot_v2.pt"))
    ayristirici.add_argument("--cikti-onnx", type=Path, default=Path("model/student_geoloc.onnx"))
    ayristirici.add_argument("--gecmis-json", type=Path, default=Path("training/egitim_gecmisi.json"))
    ayarlar = ayristirici.parse_args()

    egit(ayarlar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
