#!/usr/bin/env python3
"""README "Sonuçlar" tablosunu test setinde yeniden hesaplar (yalnız PC). Modeller yeniden eğitilmez.

  (a) Perch v2 öğretmen, TensorFlow CPU     training/ogretmen/degerlendir_perch.py (eğitim venv'i)
  (b) öğrenci ONNX float, onnxruntime CPU   src/degerlendir.py --saglayici cpu   (eğitim venv'i)
  (c) öğrenci TIDL 8-bit, PC emülasyonu     src/degerlendir.py --saglayici tidl  (Docker gagahertz-tidl)

Çıktı: <veri>/sonuclar/<zaman>/{perch,cpu,tidl_emu}/sonuc.json + ozet.md; tablo ekrana da basılır.
Test seti değiştiyse (ör. test_seti_yap.py yaz sonrası) README'deki tablo ve sayılar elle güncellenir.

Örnek (takım dizininden):
  ~/.cache/gagahertz/venv-egitim/bin/python training/sonuclari_hesapla.py
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

TAKIM = Path(__file__).resolve().parents[1]
GORUNTU = "gagahertz-tidl:11_00_06_00"


def calistir(komut, **kw):
    print("$ " + " ".join(map(str, komut)), file=sys.stderr)
    subprocess.run(list(map(str, komut)), check=True, stdout=subprocess.DEVNULL, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cikti", help="varsayılan <veri>/sonuclar/<zaman>")
    p.add_argument("--atla", default="", help="virgüllü: perch,cpu,tidl_emu")
    a = p.parse_args()
    veri = Path(os.environ.get("GAGAHERTZ_VERI") or Path.home() / ".cache/gagahertz/veri")
    cikti = Path(a.cikti) if a.cikti else veri / "sonuclar" / time.strftime("%Y%m%d-%H%M%S")
    cikti.mkdir(parents=True, exist_ok=True)
    atla = set(filter(None, a.atla.split(",")))
    py = sys.executable
    test = TAKIM / "test-seti"

    if "perch" not in atla:
        calistir([py, TAKIM / "training/ogretmen/degerlendir_perch.py", "--test-seti", test,
                  "--cikti", cikti / "perch"], stderr=subprocess.DEVNULL)
    if "cpu" not in atla:
        calistir([py, TAKIM / "src/degerlendir.py", "--test-seti", test, "--cikti", cikti / "cpu",
                  "--saglayici", "cpu"])
    if "tidl_emu" not in atla:
        artifact = TAKIM / "model/ogrenci-tidl"
        if not artifact.is_dir():                     # kurulum.sh'ın yaptığı gibi arşivden aç
            artifact.mkdir()
            with tarfile.open(TAKIM / "model/ogrenci-tidl.tar") as t:
                t.extractall(artifact)
        calistir(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{TAKIM}:/is",
                  "-v", f"{cikti}:/cikti", GORUNTU, "python3", "src/degerlendir.py", "--test-seti", "test-seti",
                  "--cikti", "/cikti/tidl_emu", "--saglayici", "tidl"], stderr=subprocess.DEVNULL)

    with open(test / "etiketler.csv", encoding="utf-8") as f:
        etiket = list(csv.DictReader(f))
    satirlar = [("perch", "(a) Perch v2, TensorFlow (öğretmen)", "PC CPU, 4 iş parçacığı"),
                ("cpu", "(b) Öğrenci, ONNX float", "PC CPU (onnxruntime)"),
                ("tidl_emu", "(c) Öğrenci, TIDL 8-bit", "PC'de TIDL emülasyonu")]
    tablo = [f"Test seti: {len(etiket)} klip, {len({r['sinif'] for r in etiket})} sınıf.", "",
             "| Model | Çalıştığı yer | Makro ROC AUC | Top-1 | Makro F1 | Gecikme/pencere (PC) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    ozet = {}
    virgul = lambda x, n=3: f"{x:.{n}f}".replace(".", ",")
    for ad, model, yer in satirlar:
        yol = cikti / ad / "sonuc.json"
        if not yol.exists():
            continue
        s = json.loads(yol.read_text(encoding="utf-8"))
        ozet[ad] = s
        ek = s["ek_metrikler"]
        if ad == "tidl_emu":
            gecikme = "— (emülasyon)"
        elif ad == "cpu":
            gecikme = (f"{virgul(s['gecikme_ort_ms'], 1)} ms (log-mel {virgul(ek['on_isleme_cpu_ort_ms'], 1)} "
                       f"+ CNN {virgul(ek['cikarim_ort_ms'], 1)})")
        else:
            gecikme = f"{s['gecikme_ort_ms']:.0f} ms"
        tablo.append(f"| {model} | {yer} | {virgul(s['metrik_degeri'])} | {virgul(ek['top1_dogruluk'])} | "
                     f"{virgul(ek['makro_f1'])} | {gecikme} |")
    if "cpu" in ozet and "tidl_emu" in ozet:
        with open(cikti / "cpu" / "tahminler.csv", encoding="utf-8") as f:
            x = {r["dosya"]: r["tahmin"] for r in csv.DictReader(f)}
        with open(cikti / "tidl_emu" / "tahminler.csv", encoding="utf-8") as f:
            y = {r["dosya"]: r["tahmin"] for r in csv.DictReader(f)}
        uyum = sum(x[k] == y[k] for k in x) / len(x)
        fark = ozet["tidl_emu"]["metrik_degeri"] - ozet["cpu"]["metrik_degeri"]
        tablo += ["", f"8-bit etkisi: AUC {fark:+.3f}, top-1 tahmin uyumu %{100 * uyum:.0f}.".replace(".", ",", 1)]
    metin = "\n".join(tablo) + "\n"
    (cikti / "ozet.md").write_text(metin, encoding="utf-8")
    print(metin)
    print(f"Ayrıntı: {cikti}", file=sys.stderr)


if __name__ == "__main__":
    main()
