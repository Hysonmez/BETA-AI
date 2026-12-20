"""Kuantizasyona duyarlı eğitim (QAT) — s-lite'ı 8 bitte doğruluğunu koruyarak çalıştırmak için (29.11.2026).

Neden: kartta s-lite tamamı 8 bit 0,880 (30,6 kare/sn), karma hassasiyet 0,935 (20,4 kare/sn). QAT ile model
8 bit yuvarlamaya eğitim sırasında alışır; hedef ~30+ kare/sn'de karma doğruluğu.

Yöntem:
  1. Eğitilmiş ağırlıklardan 9 çıkışlı, sigmoid'siz model (AyriCikisli) → torch.ao FX prepare_qat_fx
     (Conv+BN+ReLU birleşik QAT modülleri; ağırlık tensör başı simetrik int8, aktivasyon tensör başı uint8).
  2. PyTorch'un FakeQuantize'ı MPS'te yok (CPU'ya düşünce batch başına ~9 sn): her FakeQuantize, aynı nicelemeyi
     MPS'in desteklediği işlemlerle (yuvarla, sınırla, düz geçişli gradyan) yapan MpsSahteNiceleme ile değiştirilir.
  3. Kayıp: 9 çıkış YOLOX kafasının eğitim biçimine (reg, obj, cls) çevrilip head.get_losses'a verilir.
  4. Dışa aktarma: MpsSahteNiceleme'nin ölçek/sıfır noktası standart FakeQuantize'a geri yazılır →
     torch.onnx.export (opset 13) QuantizeLinear/DequantizeLinear (QDQ) üretir → TIDL prequantized_model=1.

Kullanım (repo kökünden):
  .venv/bin/python egitim/qat.py --baslangic egitim/cikti/s_lite_v1/en_iyi.pth --cikti egitim/cikti/s_lite_qat_v1 \
     --egitim-seti ... --dogrulama-seti ... --epoch 6 --lr 0.0005 --batch 16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver, QConfig  # noqa: E402
from torch.ao.quantization.qconfig_mapping import QConfigMapping  # noqa: E402
from torch.ao.quantization.quantize_fx import prepare_qat_fx  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit import degerlendir, optimizer_kur, set_coz  # noqa: E402
from model import AyriCikisli, model_agirliktan  # noqa: E402

from yolox.data import COCODataset, MosaicDetection, TrainTransform  # noqa: E402
from yolox.data.datasets.datasets_wrapper import ConcatDataset  # noqa: E402
from yolox.utils import meshgrid  # noqa: E402

ADLAR = [f"{t}{s}" for s in (8, 16, 32) for t in ("kutu", "guven", "sinif")]


class MpsSahteNiceleme(nn.Module):
    """FakeQuantize'ın MPS'te çalışan karşılığı. Gözlem: aktivasyonda hareketli ortalama min/max (0,01),
    ağırlıkta anlık min/max. Simetrik (int8, sıfır noktası 0) ya da afin (uint8). Gradyan düz geçişli,
    sınır dışında sıfır (PyTorch'un FakeQuantize'ı gibi)."""

    def __init__(self, qmin: int, qmax: int, simetrik: bool, agirlik: bool):
        super().__init__()
        self.qmin, self.qmax, self.simetrik, self.agirlik = qmin, qmax, simetrik, agirlik
        self.register_buffer("mn", torch.tensor(float("inf")))
        self.register_buffer("mx", torch.tensor(float("-inf")))
        self.gozlem = True
        # 30.11.2026: "dolu" Python bayrağı — eskiden her çağrıda torch.isfinite(self.mn) Python koşuluna giriyor,
        # her sahte niceleme düğümünde GPU'yu bekletiyordu (ileri geçişte ~150 eşzamanlama).
        self.dolu = False

    def _load_from_state_dict(self, sd, onek, *args, **kw):
        super()._load_from_state_dict(sd, onek, *args, **kw)
        if onek + "mn" in sd:
            self.dolu = bool(torch.isfinite(sd[onek + "mn"]))

    def olcek(self):
        mn, mx = torch.minimum(self.mn, torch.zeros_like(self.mn)), torch.maximum(self.mx, torch.zeros_like(self.mx))
        if self.simetrik:
            s = torch.maximum(-mn, mx) / ((self.qmax - self.qmin) / 2)
            z = torch.zeros_like(s)
        else:
            s = (mx - mn) / (self.qmax - self.qmin)
            s = torch.clamp(s, min=1e-8)
            z = torch.clamp(torch.round(self.qmin - mn / s), self.qmin, self.qmax)
        return torch.clamp(s, min=1e-8), z

    def forward(self, x):
        if self.gozlem and self.training or not self.dolu:
            d = x.detach()
            mn, mx = d.min(), d.max()
            if self.agirlik or not self.dolu:
                self.mn.copy_(mn)
                self.mx.copy_(mx)
                self.dolu = True
            elif getattr(self, "birlesim", False):  # yeniden gözlem: tüm kullanımların birleşik aralığı
                self.mn.copy_(torch.minimum(self.mn, mn))
                self.mx.copy_(torch.maximum(self.mx, mx))
            else:
                self.mn.mul_(0.99).add_(0.01 * mn)
                self.mx.mul_(0.99).add_(0.01 * mx)
        s, z = self.olcek()
        q = torch.round(x / s) + z
        ic = (q >= self.qmin) & (q <= self.qmax)
        y = (torch.clamp(q, self.qmin, self.qmax) - z) * s
        # düz geçişli gradyan, sınır dışında sıfır
        return y.detach() + (x - x.detach()) * ic


def qconfig():
    """TIDL yalnız simetrik nicelemeyi doğru okur (sıfır noktası 0; asimetrik kip YOLOX'ta hatalı, TIDL-12659).
    ReLU sonrası aktivasyonlar uint8 (min 0 → sıfır noktası kendiliğinden 0). Negatif değer üreten çıkış
    evrişimleri (kutu, güven, sınıf logit'i) simetrik int8 — 29.11.2026 duman testinde uint8 afin çıkışlar
    kartta anlamsız sonuç verdi (mAP 0, aday seli)."""
    w = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=-128, quant_max=127,
                               dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    a = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255,
                               dtype=torch.quint8, qscheme=torch.per_tensor_affine)
    a_s = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=-128, quant_max=127,
                                 dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    q = QConfigMapping().set_global(QConfig(activation=a, weight=w))
    for kok in ("reg_preds", "obj_preds", "cls_preds"):
        for k in range(3):
            q.set_module_name(f"head.{kok}.{k}", QConfig(activation=a_s, weight=w))
    return q


def mps_ye_cevir(m: nn.Module, _es: dict | None = None):
    """Tüm FakeQuantize modüllerini MpsSahteNiceleme ile değiştirir (yerinde).

    PAYLAŞIM: FX, cat / maxpool / upsample çıkışında girişle AYNI FakeQuantize nesnesini birden çok adla kullanır
    (ortak ölçek). named_children aynı nesneyi bir kez verdiği için 29.11 sürümü yalnız ilk adı değiştiriyordu →
    13 noktada ortak ölçek bozuldu (kalanlar CPU'da standart FakeQuantize olarak ayrı ölçek öğrendi). Mac/ORT bunu
    sorunsuz hesaplar ama TIDL birleştirmede girişlerin ölçeğini ortak varsayar → kartta 0,8899 (ORT 0,9296).
    Şimdi _modules üzerinden gidilir, aynı nesne aynı yeni modüle eşlenir."""
    es = {} if _es is None else _es
    for ad, c in list(m._modules.items()):
        if isinstance(c, FakeQuantize):
            if id(c) not in es:
                simetrik = c.qscheme in (torch.per_tensor_symmetric, torch.per_channel_symmetric)
                es[id(c)] = MpsSahteNiceleme(c.quant_min, c.quant_max, simetrik, ad == "weight_fake_quant")
            setattr(m, ad, es[id(c)])
        elif c is not None:
            mps_ye_cevir(c, es)


def standarda_cevir(m: nn.Module, _es: dict | None = None):
    """Dışa aktarma için: MpsSahteNiceleme → ölçek/sıfır noktası sabitlenmiş standart FakeQuantize (paylaşım korunur)."""
    es = {} if _es is None else _es
    for ad, c in list(m._modules.items()):
        if isinstance(c, MpsSahteNiceleme) and id(c) in es:
            setattr(m, ad, es[id(c)])
        elif isinstance(c, MpsSahteNiceleme):
            s, z = c.olcek()
            if c.simetrik and c.qmin < 0:
                fq = FakeQuantize(observer=MovingAverageMinMaxObserver, quant_min=c.qmin, quant_max=c.qmax,
                                  dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
            else:
                fq = FakeQuantize(observer=MovingAverageMinMaxObserver, quant_min=c.qmin, quant_max=c.qmax,
                                  dtype=torch.quint8, qscheme=torch.per_tensor_affine)
            fq.scale = s.detach().cpu().reshape(1).float()
            fq.zero_point = z.detach().cpu().reshape(1).int()
            # convert_to_reference_fx ölçeği gözlemcinin min/max'ından yeniden hesaplar: gözlemci boş kalırsa
            # ağırlık ölçekleri saçma olur (29.11.2026: ONNX çıktısı anlamsızdı) → bizim aralığı gözlemciye yaz.
            fq.activation_post_process.min_val = torch.minimum(c.mn, torch.zeros_like(c.mn)).detach().cpu().reshape(())
            fq.activation_post_process.max_val = torch.maximum(c.mx, torch.zeros_like(c.mx)).detach().cpu().reshape(())
            fq.disable_observer()
            es[id(c)] = fq
            setattr(m, ad, fq)
        elif c is not None:
            standarda_cevir(c, es)


def paylasilanlar(m: nn.Module) -> list:
    """Birden çok adla kullanılan (ortak ölçekli) sahte niceleme modülleri."""
    say = {}
    for _, c in m._modules.items():
        if isinstance(c, MpsSahteNiceleme):
            say.setdefault(id(c), [c, 0])[1] += 1
    return [c for c, n in say.values() if n > 1]


def gozlem(m: nn.Module, acik: bool):
    for c in m.modules():
        if isinstance(c, MpsSahteNiceleme) and not c.agirlik:
            c.gozlem = acik


class Egitilir(nn.Module):
    """QAT grafiği + YOLOX kafasının kayıp ve çözme mantığı."""

    def __init__(self, qat: nn.Module, head):
        super().__init__()
        self.qat, self.head = qat, head  # head yalnız kayıp/çözme yardımcıları için (ağırlıkları kullanılmaz)

    def _duzen(self, c):
        return [(c[3 * k], c[3 * k + 1], c[3 * k + 2]) for k in range(3)]

    def forward(self, img, hedef=None):
        c = self.qat(img)
        h = self.head
        if hedef is not None:
            outputs, xs, ys, es = [], [], [], []
            for k, (reg, obj, cls) in enumerate(self._duzen(c)):
                o, grid = h.get_output_and_grid(torch.cat([reg, obj, cls], 1), k, h.strides[k], None)
                xs.append(grid[:, :, 0])
                ys.append(grid[:, :, 1])
                es.append(torch.full((1, grid.shape[1]), float(h.strides[k]), device=img.device, dtype=img.dtype))
                outputs.append(o)
            kayip = h.get_losses(img, xs, ys, es, hedef, torch.cat(outputs, 1), [], dtype=img.dtype)
            return kayip[0]
        cikis = [torch.cat([reg, obj.sigmoid(), cls.sigmoid()], 1) for reg, obj, cls in self._duzen(c)]
        h.hw = [x.shape[-2:] for x in cikis]
        o = torch.cat([x.flatten(start_dim=2) for x in cikis], dim=2).permute(0, 2, 1)
        return h.decode_outputs(o, None)


def onnx_qdq(e: Egitilir, yol: Path, boyut: int):
    import copy
    from torch.ao.quantization.quantize_fx import convert_to_reference_fx
    q = copy.deepcopy(e.qat).cpu().eval()
    standarda_cevir(q)
    # BN evrişime katlanır, sahte niceleme → quantize/dequantize (referans model) → ONNX QDQ
    q = convert_to_reference_fx(q)
    # Referans modüller state_dict'e qscheme/dtype gibi tensör olmayan değerler koyuyor; ONNX izleyicisi
    # (torch.jit._unique_state_dict) bunlarda düşüyor → yalnız tensörleri bırakan sürümle dışa aktar.
    import torch.jit._trace as jt
    ozgun = jt._unique_state_dict

    def yalniz_tensor(module, keep_vars=False):
        d = module.state_dict(keep_vars=True)
        return {k: (v if keep_vars else v.detach()) for k, v in d.items() if isinstance(v, torch.Tensor)}

    jt._unique_state_dict = yalniz_tensor
    import torch.onnx._internal.torchscript_exporter.utils as tu
    tu.torch.jit._unique_state_dict = yalniz_tensor
    try:
        torch.onnx.export(q, torch.zeros(1, 3, boyut, boyut), str(yol), input_names=["images"],
                          output_names=ADLAR, opset_version=13, dynamo=False)
    finally:
        jt._unique_state_dict = ozgun
    # Dışa aktarma her Q/DQ çevresine Cast + Identity koyuyor (195 + 763); onnxsim bunları katlar → yalnız Q/DQ + Conv
    import onnx
    from onnxsim import simplify
    sade, ok = simplify(onnx.load(str(yol)))
    if ok:
        onnx.save(sade, str(yol))
    return yol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baslangic", type=Path, required=True)
    ap.add_argument("--egitim-seti", action="append", required=True)
    ap.add_argument("--dogrulama-seti", action="append", required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--epoch", type=int, default=6)
    ap.add_argument("--boyut", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0005, help="64'lük batch için")
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--sinir", type=int, default=0, help="tur başına en çok bu kadar adım (deneme)")
    ap.add_argument("--deg-sinir", type=int, default=0)
    ap.add_argument("--bn-dondur", type=int, default=2, help="bu turdan sonra BN istatistikleri donar")
    ap.add_argument("--gozlem-dondur", type=int, default=4, help="bu turdan sonra aktivasyon aralıkları donar")
    ap.add_argument("--devam", type=Path, help="önceki QAT en_iyi.pth: ağırlık ve ölçekler oradan (strict=False); "
                    "ortak ölçekli düğümler yeniden gözlenir")
    a = ap.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    cihaz = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    sd = torch.load(a.baslangic, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    model = model_agirliktan(sd)
    model.load_state_dict(sd)
    model.eval()
    qat = prepare_qat_fx(AyriCikisli(model, sigmoid=False).train(), qconfig(),
                         example_inputs=(torch.zeros(1, 3, a.boyut, a.boyut),))
    mps_ye_cevir(qat)
    if a.devam:
        ck = torch.load(a.devam, map_location="cpu", weights_only=False)
        eksik, fazla = qat.load_state_dict(ck["qat"], strict=False)
        print(f"devam: {a.devam} (tur {ck.get('epoch', -1) + 1}); eksik {len(eksik)}, fazla {len(fazla)} anahtar", flush=True)
        for c in paylasilanlar(qat):  # ortak ölçek: tüm kullanımları kapsayacak şekilde yeniden gözlenir
            c.mn.fill_(float("inf"))
            c.mx.fill_(float("-inf"))
            c.dolu = False
    e = Egitilir(qat, model.head).to(cihaz)
    print(f"QAT: {sum(isinstance(m, MpsSahteNiceleme) for m in qat.modules())} sahte niceleme düğümü, "
          f"{len(paylasilanlar(qat))} ortak ölçekli", flush=True)

    # ölçek başlatma: birkaç batch'i gözlemle (eğitimsiz)
    parcalar = []
    for tanim in a.egitim_seti:
        kok, js, klasor, tekrar = set_coz(tanim)
        d = COCODataset(str(kok), js, name=klasor, img_size=(a.boyut, a.boyut),
                        preproc=TrainTransform(max_labels=50, flip_prob=0.5, hsv_prob=1.0))
        print(f"eğitim seti {kok}: {len(d)} görüntü × {tekrar}", flush=True)
        parcalar += [d] * tekrar
    temel = parcalar[0] if len(parcalar) == 1 else ConcatDataset(parcalar)
    # QAT kısa ve son aşama: mozaiksiz (teslim tarifinin son 3 turu gibi), yalnız çevirme ve renk artırma
    ds = MosaicDetection(temel, img_size=(a.boyut, a.boyut), mosaic=False,
                         preproc=TrainTransform(max_labels=120, flip_prob=0.5, hsv_prob=1.0), enable_mixup=False)
    yuk = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.isci, drop_last=True,
                     persistent_workers=a.isci > 0)

    def dogrula(etiket):
        olc = {}
        for tanim in a.dogrulama_seti:
            kok, js, klasor, _ = set_coz(tanim)
            olc[str(kok)] = degerlendir(e, kok, a.boyut, cihaz, a.deg_sinir, js, klasor)
        ort = float(np.mean([m["mAP50"] for m in olc.values()]))
        print(json.dumps({"durum": etiket, "mAP50_ortalama": ort,
                          "setler": {k: round(v["mAP50"], 4) for k, v in olc.items()}}, ensure_ascii=False), flush=True)
        return ort, olc

    e.train()
    if a.devam:  # BN ve diğer ölçekler eğitilmiş hâliyle kalır; yalnız ortak ölçekler birleşik aralıkla gözlenir
        e.qat.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        gozlem(e.qat, False)
        for c in paylasilanlar(e.qat):
            c.gozlem, c.birlesim = True, True
    with torch.no_grad():
        for i, (img, _, _, _) in enumerate(yuk):
            e.qat(img.to(cihaz).float())
            if i == 20:
                break
    for c in paylasilanlar(e.qat):
        c.birlesim = False
    gozlem(e.qat, True)
    ort0, _ = dogrula("QAT öncesi (8 bit taklit, yalnız ölçek gözlemi)")
    if a.epoch == 0:  # yalnız yeniden gözlem + dışa aktarma (--devam ile ölçek düzeltmesi)
        torch.save({"qat": e.qat.state_dict(), "epoch": -1}, a.cikti / "en_iyi.pth")
        print(f"ONNX → {onnx_qdq(e, a.cikti / 's_lite_qat_640_ayri_logit.onnx', a.boyut)}", flush=True)
        return

    lr = a.lr * a.batch / 64
    opt = optimizer_kur(e.qat, lr)
    adim = len(yuk) if not a.sinir else min(a.sinir, len(yuk))
    en_iyi = -1.0
    gunluk = open(a.cikti / "gunluk.jsonl", "a")
    gunluk.write(json.dumps({"durum": "baslangic", "mAP50_ortalama": ort0}) + "\n")
    for ep in range(a.epoch):
        if ep == a.bn_dondur:
            e.qat.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
            print("BN istatistikleri donduruldu", flush=True)
        if ep == a.gozlem_dondur:
            gozlem(e.qat, False)
            print("aktivasyon aralıkları donduruldu", flush=True)
        e.train()
        t0, kayiplar = time.time(), []
        for i, (img, hedef, _, _) in enumerate(yuk):
            if i >= adim:
                break
            it = ep * adim + i
            lr_su_an = 0.5 * lr * (1 + math.cos(math.pi * it / (a.epoch * adim)))
            for g in opt.param_groups:
                g["lr"] = lr_su_an
            kayip = e(img.to(cihaz).float(), hedef.to(cihaz).float())
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            kayiplar.append(float(kayip))
            if i % 50 == 0:
                print(f"epoch {ep + 1}/{a.epoch} adım {i}/{adim} kayıp {np.mean(kayiplar[-50:]):.3f} lr {lr_su_an:.6f} "
                      f"{(i + 1) * a.batch / (time.time() - t0):.0f} görüntü/s", flush=True)
        ort, olc = dogrula(f"epoch {ep + 1}")
        kayit = {"epoch": ep + 1, "kayip": float(np.mean(kayiplar)), "sure_s": time.time() - t0,
                 "mAP50_ortalama": ort, "setler": olc}
        gunluk.write(json.dumps(kayit, ensure_ascii=False) + "\n")
        gunluk.flush()
        torch.save({"qat": e.qat.state_dict(), "epoch": ep}, a.cikti / "son.pth")
        if ort > en_iyi:
            en_iyi = ort
            torch.save({"qat": e.qat.state_dict(), "epoch": ep, "metrik": olc}, a.cikti / "en_iyi.pth")
            yol = onnx_qdq(e, a.cikti / "s_lite_qat_640_ayri_logit.onnx", a.boyut)
            print(f"en iyi → {yol}", flush=True)


if __name__ == "__main__":
    main()
