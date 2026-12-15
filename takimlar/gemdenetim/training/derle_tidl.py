"""ONNX modelini TI edgeai-tidl-tools ile AM67A (T3-GEM-O1) hızlandırıcısı için derler.

x86 Ubuntu 22.04 / Python 3.10'da (Windows'ta WSL2) çalışır; kartta derleme yapılamaz.
Araç sürümü kartın SDK'sıyla aynı olmalıdır: t3-gem-o1-edgeai 11.0 → edgeai-tidl-tools 11_00_08_00
(gerekirse 11_00_06_00). Kurulum (bir kez):
    git clone -b 11_00_08_00 https://github.com/TexasInstruments/edgeai-tidl-tools.git
    cd edgeai-tidl-tools && export SOC=am67a && source ./setup.sh
    export TIDL_TOOLS_PATH=$(pwd)/tidl_tools  LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH

Derleme, kalibrasyon görüntüleriyle INT8 aralıklarını belirler. Kalibrasyon yalnızca EĞİTİM
görüntüleriyle yapılır (test setine dokunulmaz); --sentetik-oran kadarına yapay kusur eklenir ki
kusurlu görüntülerdeki büyük farklar INT8 aralığında doymasın.

Örnekler:
    python3 training/derle_tidl.py --ad int8 --kalibrasyon veri/egitim
    python3 training/derle_tidl.py --ad karma16 --kalibrasyon veri/egitim --karma16-son-dugum 3
    python3 training/derle_tidl.py --ad int8 --kalibrasyon veri/egitim --dogrula test-seti   # PC'de TIDL emülasyonu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import goruntu_oku, hazirla, tensore_cevir  # noqa: E402
from sentetik import sentetik_kusur  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def kalibrasyon_girdileri(klasor: Path, sayi: int, sentetik_oran: float, tohum: int) -> list[np.ndarray]:
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde kalibrasyon görüntüsü yok")
    rng = np.random.default_rng(tohum)
    secilen = rng.choice(len(yollar), size=min(sayi, len(yollar)), replace=False)
    girdiler = []
    for i, indeks in enumerate(secilen):
        rgb = hazirla(goruntu_oku(yollar[indeks]))
        if i < int(round(sentetik_oran * len(secilen))):
            rgb = sentetik_kusur(rgb, rng)
        girdiler.append(tensore_cevir(rgb))
    return girdiler


def son_dugum_ciktilari(onnx_yolu: Path, n: int) -> list[str]:
    import onnx
    dugumler = onnx.load(str(onnx_yolu)).graph.node  # ONNX düğümleri topolojik sıradadır
    return [cikti for d in dugumler[-n:] for cikti in d.output]


def hizlandirici_raporu(onnx_yolu: Path, artifacts: Path) -> dict:
    """Kaç düğümün TIDL'e (C7x/MMA) gittiğini, hangilerinin CPU'da kaldığını çıkarır."""
    import onnx
    dugumler = onnx.load(str(onnx_yolu)).graph.node
    tum = [d.name or d.output[0] for d in dugumler]
    izinli_yolu = artifacts / "allowedNode.txt"
    rapor = {"onnx_dugum": len(tum), "alt_grafik_dosyalari": sorted(p.name for p in artifacts.glob("*tidl_net*"))}
    if izinli_yolu.is_file():
        satirlar = [s.strip() for s in izinli_yolu.read_text(errors="replace").splitlines() if s.strip()]
        izinli = {s for s in satirlar if not s.isdigit()}
        cpu_dugumleri = [ad for ad, d in zip(tum, dugumler) if ad not in izinli and d.output[0] not in izinli]
        rapor.update(tidl_dugum=len(tum) - len(cpu_dugumleri), cpu_dugum=len(cpu_dugumleri),
                     cpu_dugumleri=cpu_dugumleri)
    else:
        rapor["not"] = "allowedNode.txt bulunamadı; derleme günlüğünden kontrol edin"
    return rapor


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", type=Path, default=TAKIM_DIZINI / "model" / "gemdenetim_s.onnx")
    p.add_argument("--ad", default="int8", help="model/artifacts/<ad> klasörüne yazılır")
    p.add_argument("--kalibrasyon", type=Path, required=True, help="kalibrasyon görüntüleri (eğitim seti)")
    p.add_argument("--kare", type=int, default=20, help="advanced_options:calibration_frames")
    p.add_argument("--iterasyon", type=int, default=50, help="advanced_options:calibration_iterations")
    p.add_argument("--bit", type=int, choices=(8, 16), default=8, help="tensor_bits")
    p.add_argument("--karma16-son-dugum", type=int, default=0,
                   help="son N düğümün çıktılarını 16-bit yap (output_feature_16bit_names_list)")
    p.add_argument("--sentetik-oran", type=float, default=0.25)
    p.add_argument("--deny-list", default="", help="CPU'da kalacak operatör türleri, ör. 'Mul,Conv'")
    p.add_argument("--veri-donusumu", type=int, default=3, help="advanced_options:add_data_convert_ops [Doğrula]")
    p.add_argument("--debug", type=int, default=0)
    p.add_argument("--dogrula", type=Path, help="derlemeden sonra bu test setinde TIDL emülasyonuyla AUROC ölç")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar or not Path(araclar).is_dir():
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil (edgeai-tidl-tools setup.sh, docstring'e bakın)")
    import onnxruntime as ort
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise SystemExit(f"Bu onnxruntime TI sürümü değil (sağlayıcılar: {ort.get_available_providers()})")

    artifacts = a.onnx.parent / "artifacts" / a.ad
    shutil.rmtree(artifacts, ignore_errors=True)  # TIDL boş klasör ister
    artifacts.mkdir(parents=True)

    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(artifacts),
        "tensor_bits": a.bit,
        "accuracy_level": 1,
        "debug_level": a.debug,
        "advanced_options:calibration_frames": a.kare,
        "advanced_options:calibration_iterations": a.iterasyon,
        "advanced_options:add_data_convert_ops": a.veri_donusumu,
    }
    if a.deny_list:
        secenekler["deny_list"] = a.deny_list
    if a.karma16_son_dugum:
        adlar = son_dugum_ciktilari(a.onnx, a.karma16_son_dugum)
        secenekler["advanced_options:output_feature_16bit_names_list"] = ",".join(adlar)
        print(f"16-bit çıktılar: {adlar}")

    oturum_secenekleri = ort.SessionOptions()
    oturum_secenekleri.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    girdiler = kalibrasyon_girdileri(a.kalibrasyon, a.kare, a.sentetik_oran, a.tohum)
    print(f"Derleniyor: {a.onnx.name} → {artifacts} ({len(girdiler)} kalibrasyon karesi, {a.bit}-bit)")
    t0 = time.time()
    oturum = ort.InferenceSession(str(a.onnx), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenekler, {}], sess_options=oturum_secenekleri)
    giris = oturum.get_inputs()[0].name
    for girdi in girdiler:  # kalibrasyon: derleyici her karede aktivasyon aralıklarını toplar
        oturum.run(None, {giris: girdi})
    del oturum  # artifacts oturum kapanınca yazılır
    sure = time.time() - t0

    rapor = hizlandirici_raporu(a.onnx, artifacts)
    rapor.update({"ad": a.ad, "tensor_bits": a.bit, "karma16_son_dugum": a.karma16_son_dugum,
                  "kalibrasyon_kare": len(girdiler), "sentetik_oran": a.sentetik_oran,
                  "derleme_sn": round(sure, 1), "secenekler": {k: v for k, v in secenekler.items()
                                                               if k != "tidl_tools_path"}})
    (artifacts.parent / f"{a.ad}_hizlandirici_raporu.json").write_text(
        json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    boyut = sum(f.stat().st_size for f in artifacts.rglob("*") if f.is_file()) / 2**20
    print(f"Tamam ({sure:.0f} sn, {boyut:.1f} MB). TIDL düğüm: {rapor.get('tidl_dugum', '?')}/{rapor['onnx_dugum']}; "
          f"CPU'da kalan: {rapor.get('cpu_dugumleri', '?')}")

    if a.dogrula:  # PC'de TIDL emülasyonu: INT8 doğruluk kaybını karta gitmeden ölç
        from degerlendir import degerlendir, metrikleri_hesapla, test_setini_oku
        from model import GemDenetim
        ornekler = test_setini_oku(a.dogrula)
        for mod in ("cpu", "tidl"):
            model = GemDenetim(a.onnx.parent, mod=mod, artifacts=artifacts)
            sonuc = metrikleri_hesapla(model, degerlendir(model, ornekler, isinma=1))
            print(f"  {mod:4s} ({model.saglayici}): AUROC {sonuc['metrik_degeri']:.4f} · F1 {sonuc['ek_metrikler']['f1']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
