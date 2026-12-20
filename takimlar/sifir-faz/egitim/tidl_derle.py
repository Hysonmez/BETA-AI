"""ONNX modelini TI edgeai-tidl-tools ile int8 TIDL'e derler, katman raporunu ve nicemleme kaybını yazar.

Gereken: kartın SDK sürümüyle (11.0) AYNI sürüm edgeai-tidl-tools kurulu bir x86 Linux (veya Docker),
TIDL_TOOLS_PATH ortam değişkeni ve o araçlarla gelen onnxruntime (TIDLCompilationProvider içeren).

    export TIDL_TOOLS_PATH=/yol/edgeai-tidl-tools/tidl_tools
    python egitim/tidl_derle.py --model model --test-seti test-seti

Çıktılar: model/tidl/ (karta kopyalanır), model/katman_raporu.md, model/nicemleme_raporu.json
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(K, "..", "src"))
from metrik import rapor  # noqa: E402
from onisleme import vurustan_ozellik  # noqa: E402
from veri import oku  # noqa: E402


def derle(model, art, kalib, tools, iterasyon):
    if os.path.isdir(art):
        shutil.rmtree(art)
    os.makedirs(art)
    secenek = {
        "tidl_tools_path": tools,
        "artifacts_folder": art,
        "tensor_bits": 8,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(kalib),
        "advanced_options:calibration_iterations": iterasyon,
    }
    s = ort.InferenceSession(model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                             provider_options=[secenek, {}], sess_options=ort.SessionOptions())
    ad = s.get_inputs()[0].name
    for x in kalib:   # derleme, kalibrasyon örnekleri çalıştırılırken yapılır
        s.run(None, {ad: x[None].astype(np.float32)})
    print("derlendi:", art)


def katman_raporu(model, art, cikti):
    import onnx
    dugumler = [(n.name or n.output[0], n.op_type) for n in onnx.load(model).graph.node]
    izinli = set()
    yol = os.path.join(art, "allowedNode.txt")
    if os.path.exists(yol):
        with open(yol) as f:
            satir = [s.strip() for s in f if s.strip()]
        izinli = set(satir[1:] if satir and satir[0].isdigit() else satir)
    md = ["| # | Katman | Tür | Nerede |", "|---|---|---|---|"]
    for i, (ad, tur) in enumerate(dugumler, 1):
        yer = "Hızlandırıcı (TIDL)" if (ad in izinli or not os.path.exists(yol)) else "CPU (ARM)"
        md.append(f"| {i} | `{ad}` | {tur} | {yer} |")
    hepsi = all(ad in izinli for ad, _ in dugumler)
    not_ = ("Tüm katmanlar TIDL'de." if hepsi else
            "allowedNode.txt bulunamadı; derleme günlüğünden doğrulayın." if not os.path.exists(yol) else
            "Bazı katmanlar CPU'ya düştü.")
    with open(cikti, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + f"\n\n{not_}\nÖn işleme (vuruş algılama, log-mel, standardizasyon) ve softmax CPU'dadır.\n")
    print("\n".join(md) + "\n" + not_)


def test_metrikleri(model, art, test_seti, mu, sd):
    with open(os.path.join(test_seti, "etiketler.csv"), encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    F, y = [], []
    for r in satirlar:
        lm, _ = vurustan_ozellik(oku(os.path.join(test_seti, r["dosya"])))
        if lm is not None:
            F.append(((lm - mu) / sd)[None, None].astype(np.float32))
            y.append(int(r["etiket"]))
    out = {}
    for ad, prov, opt in (("float_cpu", ["CPUExecutionProvider"], [{}]),
                          ("int8_tidl", ["TIDLExecutionProvider", "CPUExecutionProvider"],
                           [{"artifacts_folder": art, "debug_level": 0}, {}])):
        try:
            s = ort.InferenceSession(model, providers=prov, provider_options=opt)
            g = s.get_inputs()[0].name
            out[ad] = rapor(y, [int(s.run(None, {g: x})[0].argmax()) for x in F])
        except Exception as e:  # emülasyon yoksa
            out[ad] = {"hata": str(e)}
    if "makro_f1" in out.get("float_cpu", {}) and "makro_f1" in out.get("int8_tidl", {}):
        out["nicemleme_kaybi_makro_f1"] = round(out["float_cpu"]["makro_f1"] - out["int8_tidl"]["makro_f1"], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(K, "..", "model"))
    ap.add_argument("--test-seti", default=os.path.join(K, "..", "test-seti"))
    ap.add_argument("--tidl-tools", default=os.environ.get("TIDL_TOOLS_PATH"))
    ap.add_argument("--iterasyon", type=int, default=5)
    a = ap.parse_args()
    if not a.tidl_tools:
        sys.exit("TIDL_TOOLS_PATH tanımlı değil (edgeai-tidl-tools, SDK 11.0 ile aynı sürüm).")
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        sys.exit("Bu onnxruntime TIDLCompilationProvider içermiyor; edgeai-tidl-tools ile gelen sürümü kurun.")
    onnx_yol = os.path.join(a.model, "tapcnn.onnx")
    art = os.path.join(a.model, "tidl")
    derle(onnx_yol, art, np.load(os.path.join(a.model, "kalibrasyon.npy")), a.tidl_tools, a.iterasyon)
    katman_raporu(onnx_yol, art, os.path.join(a.model, "katman_raporu.md"))
    with open(os.path.join(a.model, "normalizasyon.json"), encoding="utf-8") as f:
        n = json.load(f)
    if os.path.exists(os.path.join(a.test_seti, "etiketler.csv")):
        r = test_metrikleri(onnx_yol, art, a.test_seti, n["ortalama"], n["std"])
        with open(os.path.join(a.model, "nicemleme_raporu.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)
        print(json.dumps({k: (v.get("makro_f1", v) if isinstance(v, dict) else v) for k, v in r.items()},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
