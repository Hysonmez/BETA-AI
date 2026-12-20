"""Eğitilmiş öğretmen + öğrenciyi, kartta hızlandırıcıya tek parça gidecek TEK ONNX grafiğine çevirir.

Hızlandırıcı için grafik kararları:
  1. Giriş 0–255 aralığında ham RGB. /255 ve ImageNet normalizasyonu iki ağın ilk konvolüsyonuna
     gömülür (dolgu olmadığı için birebir eşdeğer). Kartta CPU'da normalizasyon yapılmaz.
  2. Öğretmen çıktı normalizasyonu ((t − ort) / std) öğretmenin son konvolüsyonuna gömülür.
  3. "Birleşik fark" (varsayılan): t' − s farkı, iki ağın son konvolüsyonları tek bir konvolüsyonda
     birleştirilerek hesaplanır: Conv([W_t' | −W_s]) (Concat(h_t, h_s)). INT8'de t ve s'yi ayrı ayrı
     nicemleyip çıkarmak yerine doğrudan küçük farkı nicemler; nicemleme hatası azalır.
  4. Fark², kanal ortalaması (1×1 konvolüsyon, ağırlık 1/384) grafiğin içinde → karttan yalnızca
     56×56 harita çıkar.
Dışa aktarılan grafik, PyTorch referans hesabıyla sayısal olarak karşılaştırılır (hata > 1e-3 ise durur).

Kullanım:
    python training/onnx_disa_aktar.py --egitim-cikti /content/drive/MyDrive/gemdenetim/v1 --model-dizini model
    python training/onnx_disa_aktar.py --rastgele-ogrenci --model-dizini /tmp/m   # duman testi
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdn import IMAGENET_ORT, IMAGENET_STD, KANAL, PDNKucuk, hazir_ogretmen, imagenet_normalle, mimari_algila  # noqa: E402


def girisi_gom(ag: PDNKucuk) -> PDNKucuk:
    """x/255 ve ImageNet normalizasyonunu conv1'e gömer: conv(W, (x/255 − m)/s) = conv(W/(255 s), x) − ΣW·m/s."""
    ag = copy.deepcopy(ag)
    m = torch.tensor(IMAGENET_ORT).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        w = ag.conv1.weight.clone()
        ag.conv1.bias.copy_(ag.conv1.bias - (w * (m / s)).sum(dim=(1, 2, 3)))
        ag.conv1.weight.copy_(w / (255.0 * s))
    return ag


class GemDenetimGrafi(nn.Module):
    def __init__(self, ogretmen: PDNKucuk, ogrenci: PDNKucuk, ort: torch.Tensor, std: torch.Tensor,
                 cikis: str = "harita", birlesik: bool = True, ortalama: str = "conv"):
        super().__init__()
        self.ogretmen = girisi_gom(ogretmen)
        self.ogrenci = girisi_gom(ogrenci)
        with torch.no_grad():  # öğretmen çıktı normalizasyonu → conv4
            self.ogretmen.conv4.weight.div_(std.view(-1, 1, 1, 1))
            self.ogretmen.conv4.bias.copy_((self.ogretmen.conv4.bias - ort) / std)
        self.cikis, self.birlesik, self.ortalama_turu = cikis, birlesik, ortalama
        if birlesik:
            giris_kanali = self.ogretmen.conv3.out_channels + self.ogrenci.conv3.out_channels
            self.fark = nn.Conv2d(giris_kanali, KANAL, kernel_size=4)
            with torch.no_grad():
                self.fark.weight.copy_(torch.cat([self.ogretmen.conv4.weight, -self.ogrenci.conv4.weight], dim=1))
                self.fark.bias.copy_(self.ogretmen.conv4.bias - self.ogrenci.conv4.bias)
        if ortalama == "conv":
            self.ortalama = nn.Conv2d(KANAL, 1, kernel_size=1, bias=False)
            with torch.no_grad():
                self.ortalama.weight.fill_(1.0 / KANAL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ht, hs = self.ogretmen.govde(x), self.ogrenci.govde(x)
        if self.birlesik:
            d = self.fark(torch.cat([ht, hs], dim=1))
        else:
            d = self.ogretmen.conv4(ht) - self.ogrenci.conv4(hs)
        if self.cikis == "fark":
            return d
        kare = d * d
        return self.ortalama(kare) if self.ortalama_turu == "conv" else kare.mean(dim=1, keepdim=True)


@torch.no_grad()
def referans_harita(ogretmen, ogrenci, ort, std, x255: torch.Tensor) -> torch.Tensor:
    x = imagenet_normalle(x255 / 255.0)
    t = (ogretmen(x) - ort.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)
    return ((t - ogrenci(x)) ** 2).mean(dim=1, keepdim=True)


def islem_sayisi(model: nn.Module, x: torch.Tensor) -> tuple[int, int]:
    """(parametre sayısı, çarpma-toplama sayısı MAC) — yalnızca konvolüsyonlar."""
    mac = [0]

    def kanca(katman, _, cikti):
        k = katman.weight[0].numel()  # giriş kanalı × kh × kw
        mac[0] += cikti.numel() * k

    kancalar = [m.register_forward_hook(kanca) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model(x)
    for k in kancalar:
        k.remove()
    return sum(p.numel() for p in model.parameters()), mac[0]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egitim-cikti", type=Path, help="egitim.py çıktı klasörü (ogrenci.pth, istatistikler, normalizasyon)")
    p.add_argument("--rastgele-ogrenci", action="store_true", help="eğitimsiz öğrenciyle dışa aktar (TIDL duman testi)")
    p.add_argument("--model-dizini", type=Path, default=TAKIM_DIZINI / "model")
    p.add_argument("--ad", default="gemdenetim_s.onnx")
    p.add_argument("--cikis", choices=("harita", "fark"), default="harita",
                   help="harita: fark² ve ortalama grafikte; fark: CPU'da (yedek)")
    p.add_argument("--ayri-fark", action="store_true", help="birleşik fark konvolüsyonu yerine Sub kullan")
    p.add_argument("--ortalama", choices=("conv", "reducemean"), default="conv")
    p.add_argument("--opset", type=int, default=11)
    p.add_argument("--ogretmen-onbellek", type=Path, default=TAKIM_DIZINI / "training" / "onbellek")
    a = p.parse_args()

    ogretmen = hazir_ogretmen(a.ogretmen_onbellek).eval()
    if a.rastgele_ogrenci:
        ogrenci = PDNKucuk().eval()
        ort, std = torch.zeros(KANAL), torch.ones(KANAL)
        normalizasyon = {"q_bas": 0.0, "q_son": 1.0, "esik": 0.1, "not": "DUMAN TESTI - egitimsiz ogrenci"}
    else:
        if not a.egitim_cikti:
            p.error("--egitim-cikti ya da --rastgele-ogrenci gerekli")
        durum = torch.load(a.egitim_cikti / "ogrenci.pth", map_location="cpu")
        ogrenci = PDNKucuk(genislik=mimari_algila(durum)).eval()
        ogrenci.load_state_dict(durum)
        ist = torch.load(a.egitim_cikti / "ogretmen_istatistikleri.pt", map_location="cpu")
        ort, std = ist["ort"].float(), ist["std"].float()
        normalizasyon = json.loads((a.egitim_cikti / "normalizasyon.json").read_text(encoding="utf-8"))

    graf = GemDenetimGrafi(ogretmen, ogrenci, ort, std, a.cikis, not a.ayri_fark, a.ortalama).eval()

    # Sayısal eşdeğerlik denetimi (rastgele "kumaş benzeri" girişler)
    torch.manual_seed(0)
    x = torch.rand(2, 3, 256, 256) * 255
    beklenen = referans_harita(ogretmen, ogrenci, ort, std, x)
    with torch.no_grad():
        elde = graf(x)
        if a.cikis == "fark":
            elde = (elde ** 2).mean(dim=1, keepdim=True)
    goreli_hata = float((elde - beklenen).abs().max() / beklenen.abs().max().clamp(min=1e-12))
    print(f"Gömülü grafik ↔ referans göreli en büyük hata: {goreli_hata:.2e}")
    if goreli_hata > 1e-3:
        raise SystemExit("Grafik referansla uyuşmuyor; dışa aktarma durduruldu")

    a.model_dizini.mkdir(parents=True, exist_ok=True)
    onnx_yolu = a.model_dizini / a.ad
    ornek = torch.rand(1, 3, 256, 256) * 255
    disa_aktar_args = dict(input_names=["giris"], output_names=["harita" if a.cikis == "harita" else "fark"],
                           opset_version=a.opset, do_constant_folding=True)
    try:
        torch.onnx.export(graf, ornek, str(onnx_yolu), dynamo=False, **disa_aktar_args)
    except TypeError:  # eski PyTorch sürümlerinde dynamo parametresi yok
        torch.onnx.export(graf, ornek, str(onnx_yolu), **disa_aktar_args)

    import onnx
    model = onnx.load(str(onnx_yolu))
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, str(onnx_yolu))
    operatorler = Counter(d.op_type for d in model.graph.node)
    print(f"ONNX: {onnx_yolu} ({onnx_yolu.stat().st_size / 2**20:.1f} MB) · düğümler: {dict(operatorler)}")

    try:  # onnxruntime varsa ONNX çıktısını da PyTorch ile karşılaştır
        import onnxruntime as ort_rt
        oturum = ort_rt.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
        onnx_cikti = oturum.run(None, {"giris": ornek.numpy()})[0]
        with torch.no_grad():
            torch_cikti = graf(ornek).numpy()
        print(f"ONNX Runtime ↔ PyTorch en büyük fark: {np.abs(onnx_cikti - torch_cikti).max():.2e}")
    except ImportError:
        print("onnxruntime yok; ONNX Runtime karşılaştırması atlandı")

    _, mac = islem_sayisi(graf, ornek)
    parametre = int(sum(np.prod(b.dims) for b in model.graph.initializer))  # yalnızca grafikte kullanılanlar
    ogrenci_ad = "PDN-Asym " + "x".join(map(str, ogrenci.genislik)) if ogrenci.genislik != (128, 256, 256) else "PDN-S"
    (a.model_dizini / "model_bilgisi.json").write_text(json.dumps({
        "mimari": f"EfficientAD-S (PDN-S ogretmen + {ogrenci_ad} ogrenci), otoenkodersiz",
        "giris": "1x3x256x256 float32, RGB, 0-255",
        "cikis": "1x1x56x56 ham anomali haritasi" if a.cikis == "harita" else "1x384x56x56 fark",
        "parametre_sayisi": parametre,
        "gmac": round(mac / 1e9, 3),
        "gflops": round(2 * mac / 1e9, 3),
        "onnx_dugum_sayisi": len(model.graph.node),
        "onnx_operatorleri": dict(operatorler),
        "opset": a.opset,
        "birlesik_fark": not a.ayri_fark,
        "ortalama": a.ortalama,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    normalizasyon.update({"cikis": a.cikis, "onnx": a.ad,
                          "artifacts": normalizasyon.get("artifacts", "artifacts/int8")})
    (a.model_dizini / "normalizasyon.json").write_text(json.dumps(normalizasyon, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
    print(f"Parametre: {parametre / 1e6:.2f} M · {2 * mac / 1e9:.1f} GFLOPs · normalizasyon.json yazıldı")
    return 0


if __name__ == "__main__":
    sys.exit(main())
