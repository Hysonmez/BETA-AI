"""Eğitilmiş modeli kart için ONNX'e aktarır ve doğrular.

Örnek: python disari_aktar.py --model kosular/tam_v1_4/en_iyi.pt --cikti ../kart_paketi/model_v04.onnx

ONNX girdisi : "girdi"  float32 [1,3,320,512], RGB, (piksel/255 - ortalama) / std ile normalize
ONNX çıktıları: "sinif"  int64  [1,1,320,512], 0-7 sınıf numarası (argmax ağın içinde)
                "ters_derinlik" float32 [1,1,320,512], göreli ters derinlik (büyük = yakın)
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import model_yukle  # noqa: E402
from egit import NORM, SINIFLAR  # noqa: E402
from model import DisariAktarim  # noqa: E402
from veri import ZeminVeri  # noqa: E402

TIDL_DESTEKLI = {"Conv", "Relu", "Add", "Resize", "ArgMax", "Constant"}


def main():
    kok = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(kok / "kosular/tam_v1/en_iyi.pt"))
    ap.add_argument("--cikti", default=str(kok.parent / "kart_paketi/zemin_gozu.onnx"))
    arg = ap.parse_args()

    ag, a, kayit = model_yukle(arg.model, torch.device("cpu"))
    sarmal = DisariAktarim(ag).eval()
    H, W = a["boyut"]
    cikti = Path(arg.cikti)
    cikti.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(sarmal, torch.zeros(1, 3, H, W), str(cikti), opset_version=11,
                      input_names=["girdi"], output_names=["sinif", "ters_derinlik"],
                      do_constant_folding=True, dynamo=False)

    m = onnx.load(str(cikti))
    onnx.checker.check_model(m)
    islemler = Counter(n.op_type for n in m.graph.node)
    print("ONNX işlemleri:", dict(islemler))
    desteksiz = set(islemler) - TIDL_DESTEKLI
    print("TIDL listesi dışında kalan işlem:", desteksiz or "YOK")

    # Doğrulama: aynı gerçek görüntülerde PyTorch ve ONNX Runtime çıktıları aynı mı?
    ortalama, std = NORM[a["normalizasyon"]]
    veri = ZeminVeri(a["veri_koku"], "lists/val.txt", egitim=False, boyut=(H, W),
                     ortalama=ortalama, std=std)
    oturum = ort.InferenceSession(str(cikti), providers=["CPUExecutionProvider"])
    ayni_piksel, der_fark = [], []
    for i in np.linspace(0, len(veri) - 1, 20).astype(int):
        x = veri[i][0][None]
        with torch.no_grad():
            s_pt, d_pt = sarmal(x)
        s_ox, d_ox = oturum.run(None, {"girdi": x.numpy()})
        ayni_piksel.append((s_ox == s_pt.numpy()).mean())
        der_fark.append(np.abs(d_ox - d_pt.numpy()).max())
    print(f"20 görüntüde sınıf haritası eşleşmesi: en düşük %{min(ayni_piksel) * 100:.3f}, "
          f"derinlikte en büyük fark {max(der_fark):.2e}")

    bilgi = {
        "model_kaynagi": str(arg.model), "epoch": kayit["epoch"],
        "dogrulama_miou": kayit["olcutler"]["miou"],
        "girdi": {"ad": "girdi", "sekil": [1, 3, H, W], "tip": "float32", "renk": "RGB",
                  "normalizasyon": "(piksel/255 - ortalama) / std", "ortalama": ortalama, "std": std},
        "ciktilar": {"sinif": "int64 [1,1,H,W], 0-7", "ters_derinlik": "float32 [1,1,H,W], göreli, büyük = yakın"},
        "siniflar": SINIFLAR, "opset": 11, "islemler": dict(islemler),
    }
    json.dump(bilgi, open(cikti.with_name("model_bilgisi.json"), "w"), indent=2, ensure_ascii=False)
    print(f"Yazıldı: {cikti} ({cikti.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
