#!/usr/bin/env python3
"""ONNX modelini AM67A C7x/MMA için TIDL ile derler (x86_64 Ubuntu 22.04, Python 3.10; ör. RunPod).

Önce ortam: `source training/runpod_kurulum.sh` (ya da kurulumdan sonra `source /workspace/tidl_ortam.sh`).

    python3 training/tidl_derle.py --model model/sismonet.onnx --artifacts model/artifacts \
        --kalibrasyon /workspace/kalibrasyon.npy --bit 8

Adımlar:
 1. TIDLCompilationProvider ile oturum açılır; kalibrasyon girdileri tam `calibration_frames` kez çalıştırılır.
 2. Ayrı bir süreçte (TIDL derleme ve çıkarımı aynı süreçte çalışmaz) x86 öykünmesiyle TIDL çıkarımı
    yapılır, CPU çıktısıyla karşılaştırılır; alt graf sayısı ve C7x'e aktarılan düğümler raporlanır.
 3. Kartta gereken dosyalar artifacts klasörünün üst düzeyinde kalır; tempDir/ isteğe bağlı silinir
    (runtimes_visualization.svg docs/ için ayrıca kopyalanır).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))


def kalibrasyon_girdileri(yol: str | None, adet: int, secim: str = "tepe") -> np.ndarray:
    """Kalibrasyon kareleri. secim="tepe": havuzun en yüksek genlikli `adet` penceresi.

    18.12.2026 ölçümü (600 geliştirme penceresi, kartın gerçek C7x'i, 16 bit): tüm genlik aralığına yayılmış
    karelerle kalibre edilen model büyük genlikli pencerelerde CPU'dan belirgin ayrışıyordu (olasılık farkı %99'luk
    değeri 0.77, S F1 0.865 / CPU 0.901). En yüksek genlikli karelerle kalibre edilince fark 0.03'e indi, P ve S F1
    CPU ile aynı çıktı. Aktivasyon aralığı büyük girdiler için dar kalıyordu; 16 bitte geniş aralık küçük
    değerlerin hassasiyetini ölçülebilir biçimde bozmadı (gürültü alarmı 0/230, P F1 değişmedi).
    """
    if yol:
        veri = np.load(yol).astype(np.float32)
        if veri.ndim == 3:            # (N, 3000, 3) mg -> ön işleme
            from kuzgun_sismo import onislem
            veri = np.stack([onislem.model_girdisi(x) for x in veri])
        veri = veri.reshape(-1, 1, 3, 1, 3000)
        if len(veri) > adet:
            tepe = np.abs(veri).reshape(len(veri), -1).max(axis=1)
            sira = np.argsort(tepe)
            if secim == "tepe":
                veri = veri[sira[-adet:]]
            else:                     # "katmanli": küçükten büyüğe tüm genlik aralığı (karisim.genlige_gore_sec)
                veri = veri[sira[np.unique(np.round(np.linspace(0, len(sira) - 1, adet)).astype(int))]]
        return veri
    # Kalibrasyon dosyası yoksa sentetik pencereler (yalnızca derleme denemesi için)
    sys.path.insert(0, str(KOK / "training"))
    from sentez import sentetik_pencere
    from kuzgun_sismo import onislem
    rng = np.random.default_rng(1)
    return np.stack([onislem.model_girdisi(sentetik_pencere(rng, deprem=(i % 3 != 0))[0]) for i in range(adet)])


def derle(args) -> None:
    import onnxruntime as ort

    tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools or not Path(tidl_tools).is_dir():
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil; önce `source /workspace/tidl_ortam.sh`")
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise SystemExit(f"TIDLCompilationProvider yok; sağlayıcılar: {ort.get_available_providers()}")

    artifacts = Path(args.artifacts).resolve()
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    girdiler = kalibrasyon_girdileri(args.kalibrasyon, args.kare, args.secim)
    kare = len(girdiler)

    secenekler = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": str(artifacts),
        "tensor_bits": args.bit,
        "debug_level": args.debug,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": kare,
        "advanced_options:calibration_iterations": args.iterasyon,
        "advanced_options:quantization_scale_type": args.olcek_turu,
        "advanced_options:add_data_convert_ops": 3,      # float<->int dönüşümü de C7x'te
        "advanced_options:temp_buffer_dir": args.gecici,
    }
    if args.deny:
        secenekler["deny_list:layer_type"] = args.deny
    Path(args.gecici).mkdir(parents=True, exist_ok=True)
    print("Derleme seçenekleri:", json.dumps(secenekler, indent=2))

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = ort.InferenceSession(args.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenekler, {}], sess_options=so)
    ad = oturum.get_inputs()[0].name
    for i in range(kare):             # tam calibration_frames kez
        oturum.run(None, {ad: girdiler[i]})
    del oturum
    (artifacts / "derleme_secenekleri.json").write_text(json.dumps(secenekler, indent=2), encoding="utf-8")
    np.save(artifacts.parent / "_dogrulama_girdileri.npy", girdiler[: min(kare, 16)])
    print(f"Derleme bitti: {artifacts}")


def dogrula(args) -> dict:
    """Ayrı süreçte çalışır: TIDL (x86 öykünme) ve CPU çıktılarını karşılaştırır."""
    import onnx
    import onnxruntime as ort

    artifacts = Path(args.artifacts).resolve()
    girdi_yolu = artifacts.parent / "_dogrulama_girdileri.npy"
    girdiler = np.load(girdi_yolu)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    tidl = ort.InferenceSession(args.model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": str(artifacts), "debug_level": 0,
                                                   "advanced_options:temp_buffer_dir": args.gecici}, {}],
                                sess_options=so)
    cpu = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    ad = cpu.get_inputs()[0].name
    farklar, olasilik_farklari = [], []
    for x in girdiler:
        a = tidl.run(None, {ad: x})[0]
        b = cpu.run(None, {ad: x})[0]
        farklar.append(float(np.abs(a - b).max()))
        ea, eb = np.exp(a - a.max(1, keepdims=True)), np.exp(b - b.max(1, keepdims=True))
        olasilik_farklari.append(float(np.abs(ea / ea.sum(1, keepdims=True) - eb / eb.sum(1, keepdims=True)).max()))
    girdi_yolu.unlink()

    dugum_sayisi = len(onnx.load(args.model).graph.node)
    izinli = artifacts / "allowedNode.txt"
    izinli_satir = [s.strip() for s in izinli.read_text().splitlines() if s.strip()] if izinli.is_file() else []
    altgraflar = sorted(p.name for p in artifacts.glob("*_tidl_net.bin"))
    rapor = {
        "onnx_dugum": dugum_sayisi,
        "allowedNode_satir": len(izinli_satir),
        "allowedNode_ilk_satir": izinli_satir[0] if izinli_satir else None,
        "altgraf_dosyalari": altgraflar,
        "altgraf_sayisi": len(altgraflar),
        "tidl_cpu_logit_farki_maks": max(farklar),
        "tidl_cpu_olasilik_farki_maks": max(olasilik_farklari),
        "bit": args.bit,
    }
    svg = artifacts / "tempDir" / "runtimes_visualization.svg"
    if svg.is_file():
        hedef = KOK / "docs" / "tidl_runtimes.svg"
        shutil.copy(svg, hedef)
        rapor["runtimes_svg"] = str(hedef)
    (artifacts / "derleme_raporu.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rapor, indent=2, ensure_ascii=False))
    if args.temizle:
        shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    return rapor


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--kalibrasyon", help="(N,1,3,1,3000) model girdisi ya da (N,3000,3) mg ivme .npy; N > --kare "
                    "ise tepe genliğe göre katmanlı seçilir (en büyük genlik dahil)")
    ap.add_argument("--kare", type=int, default=50, help="calibration_frames")
    ap.add_argument("--secim", choices=("tepe", "katmanli"), default="tepe",
                    help="havuz --kare'den büyükse: en yüksek genlikliler (tepe) ya da genliğe göre katmanlı")
    ap.add_argument("--iterasyon", type=int, default=5, help="calibration_iterations")
    ap.add_argument("--bit", type=int, default=8, choices=(8, 16))
    ap.add_argument("--olcek-turu", type=int, default=0, choices=(0, 1, 4),
                    help="0: 2'nin kuvveti olmayan, 1: 2'nin kuvveti, 4: asimetrik kanal başına")
    ap.add_argument("--deny", default="", help="CPU'da bırakılacak operatör türleri (ör. 'Add')")
    ap.add_argument("--debug", type=int, default=1)
    ap.add_argument("--gecici", default="/tmp/kuzgun_tidl")
    ap.add_argument("--temizle", action="store_true", help="doğrulamadan sonra tempDir/ klasörünü sil")
    ap.add_argument("--yalniz-dogrula", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.yalniz_dogrula:
        rapor = dogrula(args)
        return 0 if rapor["altgraf_sayisi"] >= 1 else 1

    derle(args)
    # Derleme ve çıkarım aynı süreçte yapılamaz (TI bilinen sorun TIDL-3845): doğrulama yeni süreçte
    komut = [sys.executable, __file__, "--yalniz-dogrula", *sys.argv[1:]]
    return subprocess.call(komut)


if __name__ == "__main__":
    sys.exit(main())
