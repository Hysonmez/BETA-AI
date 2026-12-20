"""calistir/*/ozet.json (olcum/calistir.py çıktısı) → kart_kosulari.csv (koşu başına tek satır).

Yeniden üretme (takım klasöründen):  python3 docs/kanit/uret/ozet_topla.py docs/kanit
"""
import csv, json, sys
from pathlib import Path

kok = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
alan = ["kosu", "kart", "baslangic", "model_turu", "durum", "internetsiz", "tidl", "ornek_sayisi", "islenen_oran",
        "goruntu_AUROC_ort", "goruntu_AUROC_havuz", "piksel_AUROC", "AUPRO_0.3",
        "goruntu_AUROC_pcb1", "goruntu_AUROC_pcb2", "goruntu_AUROC_pcb3", "goruntu_AUROC_pcb4",
        "gecikme_ort_ms", "gecikme_p95_ms", "fps", "kurulum_sn", "calistirma_sn", "edgeai", "onnxruntime", "paket"]
satirlar = []
for d in sorted((kok / "calistir").iterdir()):
    o = json.loads((d / "ozet.json").read_text())
    t = o["takimlar"][0]; s = t["sonuc"]; e = s["ek_metrikler"]
    tur = json.loads((d / "sonuc.json").read_text()).get("model_turu", "")
    satirlar.append({
        "kosu": d.name, "kart": o["ortam"]["makine"], "baslangic": t["baslangic"], "model_turu": tur,
        "durum": t["durum"], "internetsiz": o["ortam"]["internetsiz"], "tidl": e["tidl"],
        "ornek_sayisi": s["ornek_sayisi"], "islenen_oran": e["islenen_oran"],
        "goruntu_AUROC_ort": s["metrik_degeri"], "goruntu_AUROC_havuz": e["goruntu_AUROC_havuz"],
        "piksel_AUROC": e["piksel_AUROC"], "AUPRO_0.3": e["AUPRO_0.3"],
        **{f"goruntu_AUROC_pcb{i}": e[f"goruntu_AUROC_pcb{i}"] for i in range(1, 5)},
        "gecikme_ort_ms": s["gecikme_ort_ms"], "gecikme_p95_ms": s["gecikme_p95_ms"], "fps": s["fps"],
        "kurulum_sn": t["kurulum_sn"], "calistirma_sn": t["calistirma_sn"],
        "edgeai": o["ortam"]["edgeai_paketleri"]["t3-gem-o1-edgeai"],
        "onnxruntime": o["ortam"]["edgeai_paketleri"]["t3-onnxruntime"],
        "paket": (d / "paket.txt").read_text().strip() if (d / "paket.txt").exists() else ""})
with open(kok / "kart_kosulari.csv", "w", newline="") as f:
    w = csv.DictWriter(f, alan); w.writeheader(); w.writerows(satirlar)
print(f"{len(satirlar)} koşu → {kok / 'kart_kosulari.csv'}")
