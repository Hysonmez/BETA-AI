#!/usr/bin/env python3
"""SismoNet-Lite eğitimi (RunPod, GPU). Pencereler her adımda yeniden karıştırılır:
kart gürültüsü + rastgele ölçek/yön/konumda STEAD depremi + yanıltıcı darbeler.

    python3 training/egit.py --veri /workspace/veri --gurultu /workspace/kayitlar/imu_A_*.npz \
        --cikti /workspace/egitim/tam

Çıktılar (<cikti>/): en_iyi.pt (state_dict + ayarlar), gunluk.csv, esik_taramasi.csv, kalibrasyon.npy
(TIDL derlemesi için tepe genliğe göre katmanlı seçilmiş 64 geliştirme penceresi, mg).

Doğrulama, kartta kullanılan aynı karar ve metrik koduyla (src/kuzgun_sismo/karar.py, metrik.py) yapılır.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

# RunPod gibi kapsayıcılarda süreç tüm makinenin çekirdeklerini görür ama CPU kotası küçüktür; her işçi
# süreç onlarca BLAS/OpenMP iş parçacığı açarsa birbirini boğar. numpy içe aktarılmadan önce sınırla.
for _degisken in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_degisken, "1")

import numpy as np
import torch
import torch.nn.functional as F

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training"))
from kuzgun_sismo import ayarlar, karar, metrik, onislem  # noqa: E402
import karisim  # noqa: E402
import sentez  # noqa: E402
from model_tanimi import model_olustur  # noqa: E402


class PencereUretici:
    """Bir pencere üretir: (girdi (3,1,3000) float32, etiket (3,375), bilgi)."""

    def __init__(self, depremler: karisim.DepremHavuzu, gurultu: karisim.GurultuHavuzu, args):
        self.d = depremler
        self.g = gurultu
        self.a = args

    def uret(self, rng):
        a = self.a
        g = self.g.kes(rng)
        if rng.random() < a.faz_orani:
            g = karisim.faz_karistir(g, rng)
        # Ortam çeşitliliği: kartın başka bir yerde (final günü) daha gürültülü olabileceğini öğret
        g = (g - g.mean(0)) * rng.uniform(0.7, a.gurultu_kazanc_ust) + g.mean(0)
        if rng.random() < 0.3:
            g = g + rng.normal(0, rng.uniform(0.2, 1.5), g.shape)
        bilgi = {"deprem": False, "p_sn": None, "s_sn": None, "pga": 0.0}
        if rng.random() < a.deprem_orani:
            i = int(rng.integers(len(self.d)))
            pga = karisim.log_duzgun(rng, a.pga_alt, a.pga_ust)
            # P konumu: pencerenin sonuna yakın P de öğretilir (canlıda P önce pencerenin sağ ucunda görünür)
            p_hedef = rng.uniform(0.5, ayarlar.PENCERE_SN - 0.3)
            x, p_sn, s_sn, pga_w = karisim.deprem_ekle(rng, g, self.d, i, pga, p_hedef)
            bilgi.update(deprem=True, p_sn=p_sn, s_sn=s_sn, pga=pga_w)
        else:
            x = g
        if rng.random() < a.darbe_orani:
            d, _ = sentez.darbe(rng, ayarlar.PENCERE_ORNEK)
            x = x + karisim.log_duzgun(rng, 3, 300) * d
        girdi = onislem.model_girdisi(x)[0]
        return girdi, karisim.etiket(bilgi["p_sn"], bilgi["s_sn"]), bilgi, x


class AkisVeri(torch.utils.data.IterableDataset):
    """Sonsuz pencere akışı. Her işçi bir toplu işin tamamını üretir: örnekleri tek tek süreçler arası
    taşımak (ve birleştirmek) pencere üretiminden pahalıdır."""

    def __init__(self, uretici: PencereUretici, tohum: int, toplu: int):
        self.u = uretici
        self.tohum = tohum
        self.toplu = toplu

    def __iter__(self):
        bilgi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.tohum, bilgi.id if bilgi else 0, int(time.time() * 1e3) % (1 << 30)])
        x = np.empty((self.toplu, 3, 1, ayarlar.PENCERE_ORNEK), np.float32)
        y = np.empty((self.toplu, 3, ayarlar.CIKTI_KARE), np.float32)
        while True:
            for i in range(self.toplu):
                x[i], y[i], *_ = self.u.uret(rng)
            yield torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def sabit_kume(uretici: PencereUretici, adet: int, tohum: int):
    rng = np.random.default_rng(tohum)
    girdiler, bilgiler, hamlar = [], [], []
    for _ in range(adet):
        girdi, _, bilgi, ham = uretici.uret(rng)
        girdiler.append(girdi)
        bilgiler.append(bilgi)
        hamlar.append(ham.astype(np.float32))
    return np.stack(girdiler), bilgiler, np.stack(hamlar)


@torch.no_grad()
def degerlendir(model, girdiler, bilgiler, cihaz, esikler=(0.5,)):
    model.eval()
    olasiliklar = []
    for i in range(0, len(girdiler), 256):
        z = model(torch.from_numpy(girdiler[i:i + 256]).to(cihaz)).float()
        olasiliklar.append(torch.softmax(z, dim=1)[:, :, 0, :].cpu().numpy())
    olasilik = np.concatenate(olasiliklar)
    sonuc = {}
    for esik in esikler:
        p, s = metrik.FazSayaci(), metrik.FazSayaci()
        alarm = gurultu = 0
        for o, b in zip(olasilik, bilgiler):
            ps, ss = karar.pencere_kararlari(o, esik, esik)
            p.ekle(b["p_sn"], ps.zaman_sn if ps else None)
            s.ekle(b["s_sn"], ss.zaman_sn if ss else None)
            if not b["deprem"]:
                gurultu += 1
                alarm += ps is not None
        sonuc[esik] = {"p_f1": p.f1, "p_kesinlik": p.kesinlik, "p_duyarlilik": p.duyarlilik,
                       "p_hata_s": p.ortalama_hata_sn, "s_f1": s.f1, "s_hata_s": s.ortalama_hata_sn,
                       "yanlis_alarm_saat": metrik.yanlis_alarm_saatlik(alarm, gurultu)}
    model.train()
    return sonuc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", required=True, help="veri_hazirla.py çıktı klasörü")
    ap.add_argument("--gurultu", nargs="*", default=[], help="imu_kaydet.py .npz dosyaları (oturum A); glob olabilir")
    ap.add_argument("--gurultu-bolum", default="0:0.8", help="eğitimde her kaydın kullanılacak kesri")
    ap.add_argument("--dev-gurultu-bolum", default="0.8:1",
                    help="geliştirme kümesinin gürültüsü: eğitimde hiç görülmeyen kesir (ezberi yakalamak için)")
    ap.add_argument("--faz-orani", type=float, default=0.8, help="gürültüye faz karıştırma uygulanma olasılığı")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--varyant", default="tam", choices=("tam", "genislemesiz", "bulanik"))
    ap.add_argument("--tutarlilik", type=float, default=0.0,
                    help="kaydırma tutarlılığı kaybının ağırlığı (aday 2; 0 = kapalı): girdi bir örnek kaydırılınca "
                         "olasılıkların değişmesi cezalandırılır")
    ap.add_argument("--donem", type=int, default=40)
    ap.add_argument("--adim", type=int, default=1500, help="dönem başına adım")
    ap.add_argument("--toplu", type=int, default=256)
    ap.add_argument("--oran", type=float, default=2e-3)
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--sinif-agirlik", default="1,3,3")
    ap.add_argument("--deprem-orani", type=float, default=0.6)
    ap.add_argument("--darbe-orani", type=float, default=0.2)
    ap.add_argument("--pga-alt", type=float, default=2.0)
    ap.add_argument("--pga-ust", type=float, default=400.0)
    ap.add_argument("--gurultu-kazanc-ust", type=float, default=2.5)
    ap.add_argument("--dogrulama", type=int, default=3000)
    ap.add_argument("--tohum", type=int, default=11)
    args = ap.parse_args()

    torch.manual_seed(args.tohum)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    dosyalar = sorted({f for desen in args.gurultu for f in glob.glob(desen)})
    a, b = (float(v) for v in args.gurultu_bolum.split(":"))
    gurultu = karisim.GurultuHavuzu(dosyalar, (a, b))
    a, b = (float(v) for v in args.dev_gurultu_bolum.split(":"))
    dev_gurultu = karisim.GurultuHavuzu(dosyalar, (a, b))
    print(f"Gürültü: {len(dosyalar)} dosya, eğitim {gurultu.toplam_sn / 60:.1f} dk, "
          f"geliştirme {dev_gurultu.toplam_sn / 60:.1f} dk (ayrık)"
          + (" (SENTETİK; kart kaydı verilmedi)" if gurultu.sentetik else ""))
    egitim = karisim.DepremHavuzu(str(Path(args.veri) / "stead_train.npz"))
    dev = karisim.DepremHavuzu(str(Path(args.veri) / "stead_dev.npz"))
    print(f"STEAD: eğitim {len(egitim)}, geliştirme {len(dev)} kayıt")

    # Geliştirme kümesi: görülmemiş gürültü, faz karıştırma yok (kartta gelecek gerçek gürültüye en yakın hâli)
    dev_args = argparse.Namespace(**{**vars(args), "faz_orani": 0.0})
    dev_girdi, dev_bilgi, dev_ham = sabit_kume(PencereUretici(dev, dev_gurultu, dev_args), args.dogrulama,
                                               args.tohum + 1)
    np.save(cikti / "kalibrasyon.npy", dev_ham[karisim.genlige_gore_sec(dev_ham, 64)])

    torch.set_num_threads(2)
    yukleyici = torch.utils.data.DataLoader(AkisVeri(PencereUretici(egitim, gurultu, args), args.tohum, args.toplu),
                                            batch_size=None, num_workers=args.isci, prefetch_factor=4 if args.isci else None,
                                            pin_memory=cihaz == "cuda", persistent_workers=args.isci > 0)
    model = model_olustur(args.varyant).to(cihaz)
    agirlik = torch.tensor([float(v) for v in args.sinif_agirlik.split(",")], device=cihaz).view(1, 3, 1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.oran, weight_decay=1e-4)
    toplam_adim = args.donem * args.adim
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.oran, total_steps=toplam_adim, pct_start=0.1)
    if hasattr(torch.amp, "GradScaler"):  # PyTorch >= 2.3
        olcek = torch.amp.GradScaler("cuda", enabled=cihaz == "cuda")
    else:  # RunPod imajındaki PyTorch 2.1
        olcek = torch.cuda.amp.GradScaler(enabled=cihaz == "cuda")

    gunluk = open(cikti / "gunluk.csv", "w", newline="")
    yaz = csv.writer(gunluk)
    yaz.writerow(["donem", "kayip", "p_f1", "p_kesinlik", "p_duyarlilik", "p_hata_s", "s_f1", "yanlis_alarm_saat", "sure_s"])
    en_iyi = -1.0
    akis = iter(yukleyici)
    for donem in range(1, args.donem + 1):
        bas = time.time()
        kayiplar = []
        for _ in range(args.adim):
            x, y = next(akis)
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            with torch.autocast(cihaz, enabled=cihaz == "cuda"):
                z = model(x)
                if args.tutarlilik > 0:
                    # Aynı pencere bir örnek (0.01 s) sağa kaydırılmış; kare 8 örnek olduğundan hedef neredeyse aynı
                    z_kay = model(F.pad(x[..., :-1], (1, 0, 0, 0), mode="replicate"))
            logp = F.log_softmax(z.float(), dim=1)
            kayip = -(agirlik * y[:, :, None, :] * logp).sum(1).mean()
            if args.tutarlilik > 0:
                fark = (logp.exp() - F.softmax(z_kay.float(), dim=1)) ** 2
                kayip = kayip + args.tutarlilik * fark.sum(1)[..., 1:-1].mean()
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            zamanlayici.step()
            kayiplar.append(float(kayip))
        d = degerlendir(model, dev_girdi, dev_bilgi, cihaz)[0.5]
        sure = time.time() - bas
        yaz.writerow([donem, round(float(np.mean(kayiplar)), 5), *(round(d[k], 4) for k in
                      ("p_f1", "p_kesinlik", "p_duyarlilik", "p_hata_s", "s_f1", "yanlis_alarm_saat")), round(sure, 1)])
        gunluk.flush()
        print(f"dönem {donem:3d}  kayıp {np.mean(kayiplar):.4f}  P F1 {d['p_f1']:.3f} "
              f"(K {d['p_kesinlik']:.3f} D {d['p_duyarlilik']:.3f}, hata {d['p_hata_s']:.3f} s)  "
              f"S F1 {d['s_f1']:.3f}  yanlış alarm/sa {d['yanlis_alarm_saat']:.1f}  {sure:.0f} s")
        if d["p_f1"] > en_iyi:
            en_iyi = d["p_f1"]
            torch.save({"model": model.state_dict(), "varyant": args.varyant, "donem": donem, "dev": d,
                        "ayarlar": vars(args)}, cikti / "en_iyi.pt")
    gunluk.close()

    # Eşik taraması (en iyi model): kesinlik/duyarlılık dengesi ve yanlış alarm oranı
    durum = torch.load(cikti / "en_iyi.pt", map_location=cihaz, weights_only=False)
    model.load_state_dict(durum["model"])
    esikler = [round(v, 2) for v in np.arange(0.2, 0.91, 0.05)]
    tarama = degerlendir(model, dev_girdi, dev_bilgi, cihaz, esikler)
    with open(cikti / "esik_taramasi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["esik", *tarama[esikler[0]].keys()])
        for e in esikler:
            w.writerow([e, *(round(v, 4) for v in tarama[e].values())])
    en_iyi_esik = max(esikler, key=lambda e: tarama[e]["p_f1"])
    print(f"En iyi dönem {durum['donem']}, P F1 {en_iyi:.3f}; en iyi eşik {en_iyi_esik} "
          f"(P F1 {tarama[en_iyi_esik]['p_f1']:.3f}). Eşiği src/kuzgun_sismo/ayarlar.py P_ESIK'e yazın.")
    (cikti / "ozet.json").write_text(json.dumps({"en_iyi_donem": durum["donem"], "dev_0.5": durum["dev"],
                                                 "en_iyi_esik": en_iyi_esik, "tarama": tarama[en_iyi_esik]},
                                                indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
