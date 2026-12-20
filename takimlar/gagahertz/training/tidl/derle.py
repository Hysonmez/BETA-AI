#!/usr/bin/env python3
"""Öğrenci ONNX'ini TIDL 8-bit artifact'larına derler (x86, Docker içinde). Kartta derleme yapılmaz.

  kalibrasyon  (eğitim venv'inde) eğitim pencerelerinden sınıf dengeli kalibrasyon girdileri:
               <veri>/ogrenci/kalibrasyon.npy  [N, 1, MEL, KARE] float32 (src/onisleme.ozellik)
  derle        (Docker'da) TIDLCompilationProvider ile model/ogrenci-tidl/ ve model/ogrenci-tidl.tar

Örnek:
  ~/.cache/gagahertz/venv-egitim/bin/python training/tidl/derle.py kalibrasyon
  docker run --rm -u $(id -u):$(id -g) -v $PWD:/is -v ~/.cache/gagahertz/veri/ogrenci:/veri \\
      gagahertz-tidl:11_00_06_00 python3 training/tidl/derle.py derle --kalibrasyon /veri/kalibrasyon.npy
"""
import argparse
import glob
import os
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TAKIM / "src"))


def komut_kalibrasyon(a):
    from onisleme import ozellik
    veri = Path(a.veri or Path.home() / ".cache/gagahertz/veri/ogrenci")
    mel, sinif = [], []
    for p in sorted(glob.glob(str(veri / "pencereler" / "parca-[0-9][0-9][0-9][0-9][0-9].npz"))):
        z = np.load(p)
        sec = (z["bolum"] == "egitim") & np.isfinite(z["ogretmen"].astype(np.float32)).all(axis=1)
        mel.append(z["mel"][sec])
        sinif.append(z["sinif"][sec])
    mel, sinif = np.concatenate(mel), np.concatenate(sinif)
    r = np.random.default_rng(0)
    secilen = []
    for c in range(sinif.max() + 1):                                   # sınıf başına eşit
        aday = np.flatnonzero(sinif == c)
        secilen += list(r.choice(aday, min(len(aday), -(-a.adet // (sinif.max() + 1))), replace=False))
    secilen = r.permutation(secilen)[:a.adet]
    x = np.stack([ozellik(mel[i].astype(np.float32)) for i in secilen])[:, None]
    np.save(veri / "kalibrasyon.npy", x.astype(np.float32))
    print(f"{veri / 'kalibrasyon.npy'}: {x.shape}, aralık [{x.min():.2f}, {x.max():.2f}]")


def komut_derle(a):
    import onnx
    import onnxruntime as ort
    model_dizini = Path(a.model_dizini)
    onnx_yolu = model_dizini / "ogrenci.onnx"
    hedef = model_dizini / "ogrenci-tidl"
    if hedef.exists():
        shutil.rmtree(hedef)
    hedef.mkdir(parents=True)
    # TI örneklerindeki gibi şekil çıkarımı yazılmış kopya üzerinde derlenir
    gecici = hedef.parent / "ogrenci.sekilli.onnx"
    onnx.shape_inference.infer_shapes_path(str(onnx_yolu), str(gecici))
    x = np.load(a.kalibrasyon)[:a.kare]
    secenek = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(hedef),
        "platform": "J7",
        "tensor_bits": a.bit,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "accuracy_level": a.dogruluk_duzeyi,
        "advanced_options:calibration_frames": len(x),
        "advanced_options:calibration_iterations": a.yineleme,
        "advanced_options:add_data_convert_ops": 3,      # giriş float → kartta dönüştürme C7x'te
        "advanced_options:pre_batchnorm_fold": 1,
        "deny_list": "",
    }
    if a.cikis16:                                        # 8-bit son katman kartta (C7x) yanlış sonuç veriyor
        secenek["advanced_options:output_feature_16bit_names_list"] = a.cikis16
    if a.c7x_surumu:                                     # yalnız C7x yazılımı yamalı kart (11_00_08_00)
        secenek["advanced_options:c7x_firmware_version"] = a.c7x_surumu
    oturum = ort.InferenceSession(str(gecici), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenek, {}], sess_options=ort.SessionOptions())
    ad = oturum.get_inputs()[0].name
    for i in range(len(x)):
        oturum.run(None, {ad: x[i:i + 1]})
    del oturum
    gecici.unlink()
    dosyalar = sorted(p.name for p in hedef.iterdir())
    print(f"artifact: {hedef} {dosyalar}")
    with tarfile.open(hedef.parent / "ogrenci-tidl.tar", "w") as t:
        for p in sorted(hedef.iterdir()):
            if p.is_file():
                t.add(p, arcname=p.name)
    print(f"arşiv: {hedef.parent / 'ogrenci-tidl.tar'} {(hedef.parent / 'ogrenci-tidl.tar').stat().st_size / 1e6:.2f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = p.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("kalibrasyon")
    k.add_argument("--veri", help="<veri>/ogrenci dizini")
    k.add_argument("--adet", type=int, default=102)
    d = alt.add_parser("derle")
    d.add_argument("--kalibrasyon", required=True)
    d.add_argument("--kare", type=int, default=102, help="kalibrasyon girdisi sayısı")
    d.add_argument("--yineleme", type=int, default=5)
    d.add_argument("--bit", type=int, default=8)
    d.add_argument("--cikis16", default="logit",
                   help="çıkışı 16-bit tutulan katmanlar (virgülle). Son Gemm 8-bit iken PC emülasyonu doğru, kart yanlış "
                        "sonuç veriyor; boş verilirse tüm ağ --bit değerindedir")
    d.add_argument("--dogruluk-duzeyi", type=int, default=1)
    d.add_argument("--c7x-surumu", default="", help="yamalı C7x yazılımı sürümü, ör. 11_00_08_00; boş: SDK'nınki")
    d.add_argument("--model-dizini", default=str(TAKIM / "model"),
                   help="ogrenci.onnx'in dizini; artifact <dizin>/ogrenci-tidl ve <dizin>/ogrenci-tidl.tar")
    a = p.parse_args()
    {"kalibrasyon": komut_kalibrasyon, "derle": komut_derle}[a.komut](a)


if __name__ == "__main__":
    main()
