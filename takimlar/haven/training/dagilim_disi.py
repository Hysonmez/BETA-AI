"""Dağılım dışı (desteklenmeyen) görüntü tespiti için modeli ve referans bankasını hazırlar.

Model yalnızca sabit kameradan yakın çekilmiş tek panel görüntüleriyle eğitildi. Havadan
santral fotoğrafı gibi bambaşka görüntülerde tahmin anlamsızdır. Bu betik:

1. Eğitilmiş ağırlıklardan (en_iyi.pt) iki çıktılı bir ONNX üretir:
   "kayip" (güç kaybı, %) ve "ozellik" (1280 boyutlu, havuzlanmış öznitelik vektörü).
   Ağırlıklar değişmez; tahminler eski modelle birebir aynıdır.
2. Eğitim görüntülerinden bir öznitelik bankası çıkarır (model/dagilim.npz).
3. Bankaya alınmayan eğitim karelerinde benzerlik dağılımını ölçüp eşiği belirler.

Kartta: bir görüntünün en yakın 5 banka örneğine ortalama kosinüs benzerliği eşiğin altındaysa
görüntü "desteklenmiyor" sayılır ve temizlik önerisi verilmez.

Kullanım:
    python training/dagilim_disi.py --bolumler C:/veri/haven-calisma/bolumler.csv \
        --agirlik C:/veri/haven-calisma/egitim-tum/en_iyi.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
sys.path.insert(0, str(KLASOR / "training"))
from egit import KayipModeli  # noqa: E402
from onisleme import GIRIS_BOYUTU, goruntu_oku  # noqa: E402

K = 5  # en yakın komşu sayısı


class IkiCiktili(nn.Module):
    def __init__(self, model: KayipModeli) -> None:
        super().__init__()
        self.m = model

    def forward(self, x: torch.Tensor):
        g = self.m.govde
        oz = nn.functional.adaptive_avg_pool2d(g.features(self.m.norm(x)), 1).flatten(1)
        return torch.sigmoid(g.classifier(oz)) * 100.0, oz


@torch.no_grad()
def ozellikler(model: IkiCiktili, yollar: list[str], parti: int = 64) -> tuple[np.ndarray, np.ndarray]:
    ozs, kayiplar = [], []
    for i in range(0, len(yollar), parti):
        x = torch.from_numpy(np.stack([goruntu_oku(y).transpose(2, 0, 1) for y in yollar[i:i + parti]]))
        k, o = model(x.float())
        ozs.append(o.numpy())
        kayiplar.append(k.numpy().ravel())
    return np.concatenate(ozs), np.concatenate(kayiplar)


def normalle(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def benzerlik(sorgu: np.ndarray, banka: np.ndarray) -> np.ndarray:
    s = normalle(sorgu) @ banka.T
    return np.sort(s, axis=1)[:, -K:].mean(axis=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bolumler", type=Path, required=True)
    p.add_argument("--agirlik", type=Path, required=True, help="egit.py çıktısı en_iyi.pt")
    p.add_argument("--model-dizini", type=Path, default=KLASOR / "model")
    p.add_argument("--test-seti", type=Path, default=KLASOR / "test-seti")
    p.add_argument("--banka", type=int, default=2000)
    p.add_argument("--yuzdelik", type=float, default=0.5,
                   help="eşik: bankada olmayan eğitim karelerinin bu yüzdeliği (alt kuyruk)")
    args = p.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    temel = KayipModeli(on_egitimli=False)
    temel.load_state_dict(torch.load(args.agirlik, map_location="cpu"))
    model = IkiCiktili(temel).eval()

    with open(args.bolumler, encoding="utf-8", newline="") as f:
        satirlar = [r for r in csv.DictReader(f) if r["bolum"] in ("egitim", "val")]
    rng = random.Random(7)
    rng.shuffle(satirlar)
    banka_yol = [r["yol"] for r in satirlar[: args.banka]]
    ayri_yol = [r["yol"] for r in satirlar[args.banka: args.banka + 1000]]

    print(f"Banka öznitelikleri ({len(banka_yol)} görüntü)...")
    banka, _ = ozellikler(model, banka_yol)
    banka = normalle(banka).astype(np.float32)
    print(f"Eşik için ayrı eğitim kareleri ({len(ayri_yol)} görüntü)...")
    ayri, _ = ozellikler(model, ayri_yol)
    s_ayri = benzerlik(ayri, banka)
    esik = float(np.percentile(s_ayri, args.yuzdelik))

    with open(args.test_seti / "etiketler.csv", encoding="utf-8", newline="") as f:
        test_yol = [str(args.test_seti / "ornekler" / r["dosya_adi"]) for r in csv.DictReader(f)]
    s_test = benzerlik(ozellikler(model, test_yol)[0], banka)
    reddedilen = float((s_test < esik).mean())

    args.model_dizini.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.model_dizini / "dagilim.npz", banka=banka.astype(np.float16),
                        esik=np.float32(esik), k=np.int32(K))
    onnx_yolu = args.model_dizini / "model.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, GIRIS_BOYUTU, GIRIS_BOYUTU), str(onnx_yolu),
                      input_names=["giris"], output_names=["kayip", "ozellik"], opset_version=11,
                      do_constant_folding=True, dynamo=False)

    ozet = {
        "esik": esik,
        "ayri_egitim_benzerlik_min_medyan": [float(s_ayri.min()), float(np.median(s_ayri))],
        "test_benzerlik_min_medyan": [float(s_test.min()), float(np.median(s_test))],
        "test_reddedilen_orani": reddedilen,
    }
    (args.model_dizini / "dagilim_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    print(f"Güncellendi: {onnx_yolu} (iki çıktı), {args.model_dizini / 'dagilim.npz'}")
    if reddedilen > 0.05:
        print("UYARI: test görüntülerinin %5'ten fazlası desteklenmiyor sayıldı; --yuzdelik değerini düşürün.")


if __name__ == "__main__":
    main()
