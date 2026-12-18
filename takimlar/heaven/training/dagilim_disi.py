"""Dağılım dışı (desteklenmeyen) görüntü tespiti için referans bankasını ve eşiği hazırlar.

Model yalnızca sabit kameradan yakın çekilmiş tek panel görüntüleriyle eğitildi. Havadan
santral fotoğrafı gibi bambaşka görüntülerde tahmin anlamsızdır. Bu betik:

1. (İsteğe bağlı, --agirlik verilirse) eğitilmiş ağırlıklardan iki çıktılı bir ONNX üretir:
   "kayip" (güç kaybı, %) ve "ozellik" (1280 boyutlu öznitelik vektörü). Ağırlıklar değişmez.
   Verilmezse model/model.onnx olduğu gibi kullanılır (iki çıktılı olmalı); PyTorch gerekmez.
2. Eğitim görüntülerinden bir öznitelik bankası çıkarır (model/dagilim.npz).
3. Eşiği gün bazında dışarıda bırakarak belirler: her gün sırayla bankadan çıkarılır ve o günün
   karelerinin kalan günlere benzerliği ölçülür. Art arda kareler neredeyse aynı olduğu için
   kare bazında ayırmak eşiği yapay olarak yükseltir; gün bazında ayırmak "hiç görülmemiş gün"
   senaryosunu taklit eder.

Kartta: bir görüntünün en yakın 5 banka örneğine ortalama kosinüs benzerliği eşiğin altındaysa
görüntü "desteklenmiyor" sayılır ve temizlik önerisi verilmez.

Kullanım:
    python training/dagilim_disi.py --bolumler C:/veri/haven-calisma/bolumler.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
from onisleme import GIRIS_BOYUTU, goruntu_oku  # noqa: E402

K = 5  # en yakın komşu sayısı


def iki_ciktili_onnx_uret(agirlik: Path, onnx_yolu: Path) -> None:
    import torch
    from torch import nn

    sys.path.insert(0, str(KLASOR / "training"))
    from egit import KayipModeli

    class IkiCiktili(nn.Module):
        def __init__(self, model: KayipModeli) -> None:
            super().__init__()
            self.m = model

        def forward(self, x):
            g = self.m.govde
            oz = nn.functional.adaptive_avg_pool2d(g.features(self.m.norm(x)), 1).flatten(1)
            return torch.sigmoid(g.classifier(oz)) * 100.0, oz

    temel = KayipModeli(on_egitimli=False)
    temel.load_state_dict(torch.load(agirlik, map_location="cpu"))
    model = IkiCiktili(temel).eval()
    torch.onnx.export(model, torch.zeros(1, 3, GIRIS_BOYUTU, GIRIS_BOYUTU), str(onnx_yolu),
                      input_names=["giris"], output_names=["kayip", "ozellik"], opset_version=11,
                      do_constant_folding=True, dynamo=False)
    print(f"İki çıktılı ONNX üretildi: {onnx_yolu}")


class Cikarici:
    def __init__(self, onnx_yolu: Path) -> None:
        import onnxruntime as ort

        self.oturum = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
        if len(self.oturum.get_outputs()) < 2:
            sys.exit("HATA: model.onnx tek çıktılı. --agirlik ile iki çıktılı modeli üretin.")
        self.giris = self.oturum.get_inputs()[0].name

    def __call__(self, yollar: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ozs, kayiplar = [], []
        for i, yol in enumerate(yollar):
            x = goruntu_oku(yol).transpose(2, 0, 1)[None].astype(np.float32)
            k, o = self.oturum.run(None, {self.giris: x})
            ozs.append(np.asarray(o).reshape(-1))
            kayiplar.append(float(np.asarray(k).reshape(-1)[0]))
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(yollar)}")
        return np.stack(ozs), np.array(kayiplar)


def normalle(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def benzerlik(sorgu: np.ndarray, banka: np.ndarray) -> np.ndarray:
    s = normalle(sorgu) @ banka.T
    return np.sort(s, axis=1)[:, -K:].mean(axis=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bolumler", type=Path, required=True)
    p.add_argument("--agirlik", type=Path, default=None,
                   help="(isteğe bağlı) egit.py çıktısı en_iyi.pt; verilirse iki çıktılı ONNX yeniden üretilir")
    p.add_argument("--model-dizini", type=Path, default=KLASOR / "model")
    p.add_argument("--test-seti", type=Path, default=KLASOR / "test-seti")
    p.add_argument("--ornek", type=int, default=3000, help="öznitelik çıkarılacak eğitim karesi")
    p.add_argument("--banka", type=int, default=2000)
    p.add_argument("--yuzdelik", type=float, default=1.0,
                   help="eşik: dışarıda bırakılan günlerin benzerliklerinin bu yüzdeliği (alt kuyruk)")
    p.add_argument("--kontrol", type=Path, nargs="*", default=[],
                   help="benzerliği yazdırılacak ek görüntüler (ör. havadan çekim)")
    args = p.parse_args()

    onnx_yolu = args.model_dizini / "model.onnx"
    if args.agirlik:
        iki_ciktili_onnx_uret(args.agirlik, onnx_yolu)
    cikar = Cikarici(onnx_yolu)

    with open(args.bolumler, encoding="utf-8", newline="") as f:
        satirlar = [r for r in csv.DictReader(f) if r["bolum"] in ("egitim", "val")]
    rng = random.Random(7)
    rng.shuffle(satirlar)
    secilen = satirlar[: args.ornek]
    gunler = np.array([r["gun"] for r in secilen])
    print(f"Eğitim öznitelikleri ({len(secilen)} görüntü, {len(set(gunler))} gün)...")
    tum = normalle(cikar([r["yol"] for r in secilen])[0]).astype(np.float32)

    s_ayri = []
    for gun in sorted(set(gunler)):
        s_ayri.append(benzerlik(tum[gunler == gun], tum[gunler != gun]))
        print(f"  {gun}: dışarıda bırakılınca medyan benzerlik {np.median(s_ayri[-1]):.3f}")
    s_ayri = np.concatenate(s_ayri)
    esik = float(np.percentile(s_ayri, args.yuzdelik))
    banka = tum[: args.banka]

    with open(args.test_seti / "etiketler.csv", encoding="utf-8", newline="") as f:
        test_yol = [str(args.test_seti / "ornekler" / r["dosya_adi"]) for r in csv.DictReader(f)]
    print(f"Test öznitelikleri ({len(test_yol)} görüntü)...")
    s_test = benzerlik(cikar(test_yol)[0], banka)
    reddedilen = float((s_test < esik).mean())

    kontrol = {}
    for yol in args.kontrol:
        if not yol.is_file():
            print(f"UYARI: {yol} bulunamadı, atlandı.")
            continue
        o, k = cikar([str(yol)])
        kontrol[yol.name] = {"benzerlik": float(benzerlik(o, banka)[0]), "tahmin": float(k[0])}

    np.savez_compressed(args.model_dizini / "dagilim.npz", banka=banka.astype(np.float16),
                        esik=np.float32(esik), k=np.int32(K))
    ozet = {
        "esik": esik,
        "gun_disi_benzerlik_min_medyan": [float(s_ayri.min()), float(np.median(s_ayri))],
        "test_benzerlik_min_medyan": [float(s_test.min()), float(np.median(s_test))],
        "test_reddedilen_orani": reddedilen,
        "kontrol_goruntuleri": kontrol,
    }
    (args.model_dizini / "dagilim_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    print(f"Kaydedildi: {args.model_dizini / 'dagilim.npz'}")
    if reddedilen > 0.05:
        print("UYARI: test görüntülerinin %5'ten fazlası desteklenmiyor sayıldı; --yuzdelik değerini düşürün.")


if __name__ == "__main__":
    main()
