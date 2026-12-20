#!/usr/bin/env python3
"""Derlenmiş modeli takım klasörünün model/ dizinine yerleştirir.

  python training/model_paketle.py --onnx derleme/arac_tipi_kesik.onnx --artifacts derleme/artifacts

- ONNX dosyası (~80 MB) GitHub sınırına takılmasın diye 45 MB'lık parçalara bölünür:
  model/parcalar/arac_tipi_yolo26m_640_tidl.onnx.parca00, .parca01, ...
  kurulum.sh kartta parçaları birleştirip SHA256 özetini doğrular.
- --onnx, derlemede (tidl_derle.py) kullanılan dosyanın KENDİSİ olmalıdır: TIDL çalışma zamanı
  düğüm ve çıkış adlarını artifacts/ içindeki kayıtlarla eşleştirir.
- artifacts/ içinden yalnızca kartın ihtiyaç duyduğu dosyalar kopyalanır (tempDir/ hariç).
"""
import argparse
import hashlib
import shutil
from pathlib import Path

MODEL_ADI = "arac_tipi_yolo26m_640_tidl.onnx"
PARCA = 45 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--model-dizini", default=str(Path(__file__).resolve().parent.parent / "model"))
    a = ap.parse_args()

    model = Path(a.model_dizini)
    veri = Path(a.onnx).read_bytes()
    parcalar = model / "parcalar"
    if parcalar.exists():
        shutil.rmtree(parcalar)
    parcalar.mkdir(parents=True)
    for i in range(0, len(veri), PARCA):
        (parcalar / f"{MODEL_ADI}.parca{i // PARCA:02d}").write_bytes(veri[i:i + PARCA])
    ozet = hashlib.sha256(veri).hexdigest()
    (model / f"{MODEL_ADI}.sha256").write_text(f"{ozet}  {MODEL_ADI}\n")

    hedef = model / "artifacts"
    if hedef.exists():
        shutil.rmtree(hedef)
    hedef.mkdir()
    for f in sorted(Path(a.artifacts).iterdir()):
        if f.is_file():
            shutil.copy(f, hedef / f.name)
    if not (hedef / "subgraph_0_tidl_net.bin").exists():
        raise SystemExit("artifacts içinde subgraph_0_tidl_net.bin yok; derleme tamamlanmamış olabilir")

    print(f"{MODEL_ADI}: {len(veri) / 1e6:.1f} MB, {len(list(parcalar.iterdir()))} parça, sha256 {ozet[:16]}...")
    for f in sorted(hedef.iterdir()):
        print(f"  artifacts/{f.name}  {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
